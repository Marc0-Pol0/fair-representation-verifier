"""MILP-based verification utilities for encoder and classifier verification."""

from typing import List, Tuple, Dict, Optional

import numpy as np
import torch.nn as nn
import gurobipy as gp
from gurobipy import GRB

from .formula_parsing import Formula, Cmp, And, Or, True_, False_, AExpr, Var, Float, Add, Sub, Abs, NormP


class MILPEncoder:
    def __init__(self, model: gp.Model) -> None:
        self.model = model
        self.var_counter = 0

    def fresh_var_name(self, prefix: str = "v") -> str:
        name = f"{prefix}_{self.var_counter}"
        self.var_counter += 1
        return name

    def encode_linear_layer(
        self, input_vars: List[gp.Var], weight: np.ndarray, bias: np.ndarray, name_prefix: str = "linear"
    ) -> List[gp.Var]:
        out_dim = weight.shape[0]
        output_vars: List[gp.Var] = []

        for i in range(out_dim):
            out_var = self.model.addVar(lb=-GRB.INFINITY, ub=GRB.INFINITY, name=f"{name_prefix}_out_{i}")

            expr = gp.LinExpr()
            for j, in_var in enumerate(input_vars):
                expr.add(in_var, float(weight[i, j]))
            expr.add(float(bias[i]))

            self.model.addConstr(out_var == expr, name=f"{name_prefix}_eq_{i}")
            output_vars.append(out_var)

        return output_vars

    def encode_relu_layer(self, input_vars: List[gp.Var], name_prefix: str = "relu") -> List[gp.Var]:
        output_vars: List[gp.Var] = []

        for i, in_var in enumerate(input_vars):
            out_var = self.model.addVar(lb=0, name=f"{name_prefix}_out_{i}")
            delta = self.model.addVar(vtype=GRB.BINARY, name=f"{name_prefix}_delta_{i}")

            # standard big-M encoding for ReLU: out = max(0, in)
            # delta=1 when input is positive, delta=0 when input is negative
            M = 1e6
            self.model.addConstr(out_var >= in_var)
            self.model.addConstr(out_var <= in_var + M * (1 - delta))
            self.model.addConstr(out_var <= M * delta)
            self.model.addConstr(in_var <= M * delta)
            self.model.addConstr(in_var >= -M * (1 - delta))

            output_vars.append(out_var)

        return output_vars

    def encode_relu6_layer(self, input_vars: List[gp.Var], name_prefix: str = "relu6") -> List[gp.Var]:
        # First apply ReLU to get max(0, x)
        relu_output = self.encode_relu_layer(input_vars, f"{name_prefix}_relu")

        # Then cap at 6 to get min(max(0, x), 6)
        output_vars: List[gp.Var] = []
        for i, relu_var in enumerate(relu_output):
            out_var = self.model.addVar(lb=0, ub=6, name=f"{name_prefix}_out_{i}")
            delta = self.model.addVar(vtype=GRB.BINARY, name=f"{name_prefix}_delta_{i}")

            M = 1000
            self.model.addConstr(out_var <= relu_var)
            self.model.addConstr(out_var <= 6)
            self.model.addConstr(out_var >= relu_var - M * (1 - delta))
            self.model.addConstr(out_var >= 6 - M * delta)

            output_vars.append(out_var)

        return output_vars

    def encode_network(self, network: nn.Sequential, input_vars: List[gp.Var]) -> List[gp.Var]:
        current_vars = input_vars
        layer_idx = 0

        for module in network:
            if isinstance(module, nn.Flatten):
                continue
            elif isinstance(module, nn.Linear):
                weight = module.weight.detach().cpu().numpy()
                bias = module.bias.detach().cpu().numpy()
                current_vars = self.encode_linear_layer(current_vars, weight, bias, f"layer{layer_idx}")
                layer_idx += 1
            elif isinstance(module, nn.ReLU):
                current_vars = self.encode_relu_layer(current_vars, f"relu{layer_idx}")
                layer_idx += 1
            elif isinstance(module, nn.ReLU6):
                current_vars = self.encode_relu6_layer(current_vars, f"relu6{layer_idx}")
                layer_idx += 1
            else:
                raise NotImplementedError(f"Layer type {type(module)} not supported")

        return current_vars

    def _parse_slice(self, var_name: str) -> Tuple[str, Optional[Tuple[int, Optional[int]]]]:
        """Parse names like 'x[0]', 'x[0:5]', 'x[:5]', 'x[5:]'."""
        if '[' not in var_name:
            return var_name, None

        base = var_name[:var_name.index('[')]
        slice_part = var_name[var_name.index('['):]

        if ':' in slice_part:
            slice_part = slice_part.strip('[]')
            parts = slice_part.split(':')
            start = int(parts[0]) if parts[0] else 0
            end = int(parts[1]) if parts[1] else None
            return base, (start, end)
        else:
            idx = int(slice_part.strip('[]'))
            return base, (idx, idx + 1)

    def encode_arithmetic_expr(self, expr: AExpr, var_map: Dict[str, gp.Var]) -> gp.LinExpr:
        """Encode arithmetic expressions: Float, Var (single index), Add, Sub, Abs, NormP."""
        if isinstance(expr, Float):
            return gp.LinExpr(expr.value)

        elif isinstance(expr, Var):
            base, slice_info = self._parse_slice(expr.name)

            if slice_info is None:
                if expr.name not in var_map:
                    raise ValueError(f"Variable {expr.name} not found in var_map")
                return gp.LinExpr(var_map[expr.name])
            
            start, end = slice_info
            if end == start + 1:
                var_name = f"{base}[{start}]"
                if var_name not in var_map:
                    raise ValueError(f"Variable {var_name} not found in var_map")
                return gp.LinExpr(var_map[var_name])
            else:
                raise ValueError(f"Multi-element slice {expr.name} only allowed in norm context")

        elif isinstance(expr, Add):
            left = self.encode_arithmetic_expr(expr.left, var_map)
            right = self.encode_arithmetic_expr(expr.right, var_map)
            return left + right

        elif isinstance(expr, Sub):
            left = self.encode_arithmetic_expr(expr.left, var_map)
            right = self.encode_arithmetic_expr(expr.right, var_map)
            return left - right

        elif isinstance(expr, Abs):
            if isinstance(expr.inner, Sub):
                try:
                    inner = self.encode_arithmetic_expr(expr.inner, var_map)
                    abs_var = self.model.addVar(lb=0, name=self.fresh_var_name("abs"))
                    self.model.addConstr(abs_var >= inner)
                    self.model.addConstr(abs_var >= -inner)
                    return gp.LinExpr(abs_var)
                except ValueError:
                    # Likely a multi-element slice difference: interpret as ||x[s:e] - x_orig[s:e]||_inf.
                    return self._encode_linf_norm(expr.inner, var_map)
            else:
                inner = self.encode_arithmetic_expr(expr.inner, var_map)
                abs_var = self.model.addVar(lb=0, name=self.fresh_var_name("abs"))
                self.model.addConstr(abs_var >= inner)
                self.model.addConstr(abs_var >= -inner)
                return gp.LinExpr(abs_var)

        elif isinstance(expr, NormP):
            # Only L-infinity norms are supported
            return self._encode_linf_norm(expr.inner, var_map)

        else:
            raise NotImplementedError(f"Unsupported arithmetic node type: {type(expr)}")

    def _encode_linf_norm(self, expr: AExpr, var_map: Dict[str, gp.Var]) -> gp.LinExpr:
        """
        Encode ||a - b||_inf = max_i |a[i] - b[i]| by introducing a variable
        that is >= all element-wise absolute differences.
        """
        if not isinstance(expr, Sub):
            raise ValueError("L-inf norm expects subtraction expression")

        if not isinstance(expr.left, Var) or not isinstance(expr.right, Var):
            raise ValueError("L-inf norm expects subtraction of two variables")

        left_base, left_slice = self._parse_slice(expr.left.name)
        right_base, right_slice = self._parse_slice(expr.right.name)

        if left_slice is None or right_slice is None:
            raise ValueError("L-inf norm expects sliced variables")

        start, end = left_slice
        max_var = self.model.addVar(lb=0, name=self.fresh_var_name("linf"))

        # Slices need an explicit end (x[0:5], not x[5:]), as in all spec formulas
        for i in range(start, end):
            left_var_name = f"{left_base}[{i}]"
            right_var_name = f"{right_base}[{i}]"

            left_val = var_map.get(left_var_name)
            if left_val is None:
                raise ValueError(f"Variable {left_var_name} not found")

            right_val = var_map.get(right_var_name)
            if right_val is None:
                raise ValueError(f"Variable {right_var_name} not found")

            self.model.addConstr(max_var >= left_val - right_val)
            self.model.addConstr(max_var >= right_val - left_val)

        return gp.LinExpr(max_var)

    def encode_formula(self, formula: Formula, var_map: Dict[str, gp.Var]) -> None:
        """Encode a formula into MILP constraints (And/Or/Cmp, True/False)."""
        if isinstance(formula, True_):
            return

        elif isinstance(formula, False_):
            self.model.addConstr(0 == 1, name="false_constraint")
            return

        elif isinstance(formula, And):
            self.encode_formula(formula.left, var_map)
            self.encode_formula(formula.right, var_map)
            return

        elif isinstance(formula, Cmp):
            if isinstance(formula.left, Var) and isinstance(formula.right, Var):
                left_base, left_slice = self._parse_slice(formula.left.name)
                right_base, right_slice = self._parse_slice(formula.right.name)

                if left_slice and right_slice and formula.op == "=":
                    start, end = left_slice
                    for i in range(start, end):
                        left_var_name = f"{left_base}[{i}]"
                        right_var_name = f"{right_base}[{i}]"

                        left_val = var_map.get(left_var_name)
                        right_val = var_map.get(right_var_name)

                        if left_val is None:
                            raise ValueError(f"Variable {left_var_name} not found")
                        if right_val is None:
                            raise ValueError(f"Variable {right_var_name} not found")
                        self.model.addConstr(left_val == right_val)
                    return

            left_expr = self.encode_arithmetic_expr(formula.left, var_map)
            right_expr = self.encode_arithmetic_expr(formula.right, var_map)

            EPS = 1e-6  # tolerance used to encode strict inequalities
            if formula.op == "<=":
                self.model.addConstr(left_expr <= right_expr)
            elif formula.op == ">=":
                self.model.addConstr(left_expr >= right_expr)
            elif formula.op == "=":
                self.model.addConstr(left_expr == right_expr)
            elif formula.op == "<":
                self.model.addConstr(left_expr <= right_expr - EPS)
            elif formula.op == ">":
                self.model.addConstr(left_expr >= right_expr + EPS)
            else:
                raise ValueError(f"Unknown comparison operator: {formula.op}")
            return

        elif isinstance(formula, Or):
            # Encode OR using indicator constraints: at least one branch must be active
            # Each disjunct gets a binary variable; if it's 1, that branch's constraints hold
            disjuncts = self._collect_disjuncts(formula)
            indicators: List[gp.Var] = []

            for disjunct in disjuncts:
                delta = self.model.addVar(vtype=GRB.BINARY, name=f"or_ind_{self.fresh_var_name()}")
                indicators.append(delta)
                self._encode_conditional_formula(disjunct, delta, var_map)

            self.model.addConstr(gp.quicksum(indicators) >= 1, name="or_constraint")
            return

        else:
            raise NotImplementedError(f"Unsupported formula node type: {type(formula)}")

    def _collect_disjuncts(self, formula: Formula) -> List[Formula]:
        """Flatten nested Or into a simple list of disjuncts."""
        if isinstance(formula, Or):
            left_disjuncts = self._collect_disjuncts(formula.left)
            right_disjuncts = self._collect_disjuncts(formula.right)
            return left_disjuncts + right_disjuncts
        else:
            return [formula]

    def _encode_conditional_formula(self, formula: Formula, indicator: gp.Var, var_map: Dict[str, gp.Var]) -> None:
        if isinstance(formula, And):
            self._encode_conditional_formula(formula.left, indicator, var_map)
            self._encode_conditional_formula(formula.right, indicator, var_map)

        elif isinstance(formula, Cmp):
            if isinstance(formula.left, Var) and isinstance(formula.right, Var):
                left_base, left_slice = self._parse_slice(formula.left.name)
                right_base, right_slice = self._parse_slice(formula.right.name)

                if left_slice and right_slice and formula.op == "=":
                    start, end = left_slice
                    # Slices need an explicit end here too
                    for i in range(start, end):
                        left_var_name = f"{left_base}[{i}]"
                        right_var_name = f"{right_base}[{i}]"

                        left_val = var_map.get(left_var_name)
                        right_val = var_map.get(right_var_name)

                        if left_val is None:
                            raise ValueError(f"Variable {left_var_name} not found")
                        if right_val is None:
                            raise ValueError(f"Variable {right_var_name} not found")
                        self.model.addGenConstrIndicator(indicator, True, left_val == right_val)
                    return

            left_expr = self.encode_arithmetic_expr(formula.left, var_map)
            right_expr = self.encode_arithmetic_expr(formula.right, var_map)

            EPS = 1e-6  # tolerance used to encode strict inequalities
            if formula.op == "<=":
                self.model.addGenConstrIndicator(indicator, True, left_expr <= right_expr)
            elif formula.op == ">=":
                self.model.addGenConstrIndicator(indicator, True, left_expr >= right_expr)
            elif formula.op == "=":
                self.model.addGenConstrIndicator(indicator, True, left_expr == right_expr)
            elif formula.op == "<":
                self.model.addGenConstrIndicator(indicator, True, left_expr <= right_expr - EPS)
            elif formula.op == ">":
                self.model.addGenConstrIndicator(indicator, True, left_expr >= right_expr + EPS)
            else:
                raise ValueError(f"Unknown comparison operator: {formula.op}")

        else:
            raise NotImplementedError(f"Unsupported formula node type in conditional encoding: {type(formula)}")


def compute_latent_bounds(
    network: nn.Sequential,
    input_dim: int,
    formula: Formula,
    continuous_features: List[int],
    categorical_features: List[List[int]],
    input_orig: np.ndarray,
    latent_dim: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute tight bounds on each latent dimension using MILP."""
    lower_bounds = np.zeros(latent_dim)
    upper_bounds = np.zeros(latent_dim)

    env = gp.Env()
    env.setParam("OutputFlag", 0)
    env.setParam("FeasibilityTol", 1e-6)
    env.setParam("Threads", 0)

    with gp.Model("latent_bounds", env=env) as base_model:
        encoder_milp = MILPEncoder(base_model)

        input_vars: List[gp.Var] = []
        var_map: Dict[str, gp.Var] = {}

        for i in range(input_dim):
            var = base_model.addVar(lb=-GRB.INFINITY, ub=GRB.INFINITY, name=f"x[{i}]")
            input_vars.append(var)
            var_map[f"x[{i}]"] = var
            var_map[f"x_orig[{i}]"] = input_orig[i]

        # Enforce one-hot encoding for categorical features
        for group in categorical_features:
            group_sum = gp.LinExpr()
            for idx in group:
                base_model.addConstr(input_vars[idx] >= 0)
                base_model.addConstr(input_vars[idx] <= 1)
                group_sum.add(input_vars[idx])
            base_model.addConstr(group_sum == 1, name=f"onehot_{group[0]}")

        encoder_milp.encode_formula(formula, var_map)
        output_vars = encoder_milp.encode_network(network, input_vars)

        # Compute tight bounds for each latent dimension via optimization
        for dim_idx in range(latent_dim):
            # Minimize
            base_model.setObjective(output_vars[dim_idx], GRB.MINIMIZE)
            base_model.optimize()
            if base_model.Status == GRB.OPTIMAL:
                lower_bounds[dim_idx] = output_vars[dim_idx].X
            else:
                lower_bounds[dim_idx] = -1e6

            # Maximize
            base_model.setObjective(output_vars[dim_idx], GRB.MAXIMIZE)
            base_model.optimize()
            if base_model.Status == GRB.OPTIMAL:
                upper_bounds[dim_idx] = output_vars[dim_idx].X
            else:
                upper_bounds[dim_idx] = 1e6

    return lower_bounds, upper_bounds


def check_box_containment(
    box_lower: np.ndarray,
    box_upper: np.ndarray,
    target_lower: np.ndarray,
    target_upper: np.ndarray,
    tolerance: float = 1e-6,
) -> bool:
    """Check if [box_lower, box_upper] contains [target_lower, target_upper]."""
    lower_ok = np.all(box_lower <= target_lower + tolerance)
    upper_ok = np.all(box_upper >= target_upper - tolerance)
    return bool(lower_ok and upper_ok)
