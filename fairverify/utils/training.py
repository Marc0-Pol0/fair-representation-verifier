"""Helper functions for Task 4"""

from collections.abc import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .formula_parsing import Formula, Cmp, And, Or, NormP, Var, Float, Sub


DEVICE = "cpu"


def _parse_slice(var_name: str) -> tuple[str, tuple[int, int | None] | None]:
    """Parse 'x[0:5]' or 'x[3]' -> ('x', (0,5)) / ('x', (3,4)); 'x' -> ('x', None)."""
    if "[" not in var_name:
        return var_name, None

    base = var_name[:var_name.index("[")]
    slice_part = var_name[var_name.index("["):]
    if ":" in slice_part:
        slice_part = slice_part.strip("[]")
        start_str, end_str = slice_part.split(":")
        start = int(start_str) if start_str else 0
        end = int(end_str) if end_str else None
        return base, (start, end)
    else:
        idx = int(slice_part.strip("[]"))
        return base, (idx, idx + 1)


def _collect_disjuncts(formula: Formula) -> list[Formula]:
    """Flatten nested ORs into a list of disjunct formulas."""
    if isinstance(formula, Or):
        return _collect_disjuncts(formula.left) + _collect_disjuncts(formula.right)
    return [formula]


def _handle_norm_le_const(norm_side: NormP, const_side: Float, eps: np.ndarray) -> None:
    """
    Handle constraints of the form ||.||_inf <= c where:
        - norm_side is a NormP instance,
        - const_side is a Float on the right-hand side,
        - and the norm is specifically L-infinity.
    Update eps in-place based on the parsed constraint.
    """
    # Only consider L-infinity norms
    p = getattr(norm_side, "p", np.inf)
    if p not in (np.inf, "inf"):
        return

    inner = norm_side.inner
    if not isinstance(inner, Sub):
        return
    if not (isinstance(inner.left, Var) and isinstance(inner.right, Var)):
        return

    left_base, left_slice = _parse_slice(inner.left.name)
    right_base, right_slice = _parse_slice(inner.right.name)

    # Identify which side is x and which is x_orig
    if left_base == "x" and right_base == "x_orig":
        x_slice = left_slice
        x_orig_slice = right_slice
    elif right_base == "x" and left_base == "x_orig":
        x_slice = right_slice
        x_orig_slice = left_slice
    else:
        # Only handle x[...] and x_orig[...] pairs
        return

    # Require explicit, aligned slices
    if x_slice is None or x_orig_slice is None:
        return
    if x_slice != x_orig_slice:
        return

    start, end = x_slice
    if end is None:
        return

    radius = float(const_side.value)
    if radius < 0:
        return

    # Update eps for this slice
    eps[start:end] = np.maximum(eps[start:end], radius)


def _collect_norm_constraints(formula: Formula, eps: np.ndarray) -> None:
    """
    Recursively collect L-infinity norm constraints of the form
        ||x[a:b] - x_orig[a:b]||_inf <= c
    and update eps[i] = max(eps[i], c) for i in [a, b).

    For Or, we conservatively take the maximum over all branches.
    """
    if isinstance(formula, And):
        _collect_norm_constraints(formula.left, eps)
        _collect_norm_constraints(formula.right, eps)
        return

    if isinstance(formula, Or):
        # For disjunctions, take per-feature max over each branch
        disjuncts = _collect_disjuncts(formula)
        if not disjuncts:
            return
        branch_eps: list[np.ndarray] = []
        for d in disjuncts:
            tmp = np.zeros_like(eps)
            _collect_norm_constraints(d, tmp)
            branch_eps.append(tmp)
        if branch_eps:
            stacked = np.stack(branch_eps, axis=0)
            branch_max = stacked.max(axis=0)
            eps[:] = np.maximum(eps, branch_max)
        return

    if isinstance(formula, Cmp):
        op = formula.op

        # Case 1: ||.|| on the left, constant on the right, norm <= c or norm < c
        if isinstance(formula.left, NormP) and isinstance(formula.right, Float) and op in ("<", "<="):
            _handle_norm_le_const(formula.left, formula.right, eps)

        # Case 2: constant on the left, ||.|| on the right, c >= norm or c > norm
        if isinstance(formula.left, Float) and isinstance(formula.right, NormP) and op in (">", ">="):
            _handle_norm_le_const(formula.right, formula.left, eps)


def extract_epsilons_from_formula(formula: Formula, input_dim: int) -> torch.Tensor:
    """
    Extract per-feature L-infinity radii from the DL2 formula and
    return eps of shape (input_dim,), eps[i] >= 0, as a torch.Tensor on DEVICE.
    """
    eps_np = np.zeros(input_dim, dtype=np.float32)
    _collect_norm_constraints(formula, eps_np)
    eps_t = torch.from_numpy(eps_np).to(DEVICE)
    return eps_t


def _project_to_feasible(
    x_adv: torch.Tensor, x_orig: torch.Tensor, eps: torch.Tensor, categorical_features: list[list[int]]
) -> torch.Tensor:
    """
    Project x_adv back into the allowed perturbation region:
    - per-feature L∞ ball around x_orig with radius eps
    - categorical one-hot groups fixed to x_orig.
    """
    # Ensure eps is on the same device and broadcastable
    eps = eps.to(x_adv.device)
    if eps.dim() == 1:
        eps_b = eps.unsqueeze(0)  # (1, D)
    else:
        eps_b = eps

    # Broadcast to batch
    while eps_b.dim() < x_adv.dim():
        eps_b = eps_b.unsqueeze(0)

    lower = x_orig - eps_b
    upper = x_orig + eps_b
    x_clamped = torch.clamp(x_adv, min=lower, max=upper)

    # Enforce categoricals to remain unchanged (one-hot preserved)
    if categorical_features:
        for group in categorical_features:
            idx = torch.tensor(group, dtype=torch.long, device=x_adv.device)
            x_clamped[:, idx] = x_orig[:, idx]

    return x_clamped


def pgd_attack(
    x: torch.Tensor,
    y: torch.Tensor,
    forward_logits: Callable[[torch.Tensor], torch.Tensor],
    eps: torch.Tensor,
    categorical_features: list[list[int]],
    steps: int,
    step_size: float,
) -> torch.Tensor:
    """
    Standard untargeted PGD adversary maximizing cross-entropy loss
    within the L∞-ball defined by eps and keeping categoricals fixed.

    Args:
        x: Input batch, shape (B, D).
        y: Integer labels, shape (B,).
        forward_logits: Callable mapping inputs to logits.
        eps: Per-feature radii, shape (D,) or broadcastable to x.
        categorical_features: List of one-hot groups (lists of indices).
        steps: Number of PGD iterations.
        step_size: Step size for each PGD update.
    """
    x_orig = x.detach()
    x_adv = x_orig.clone().detach()

    # Ensure eps lives on the correct device
    eps = eps.to(x_adv.device)

    # small random start inside ball
    if eps.max() > 0:
        noise = torch.empty_like(x_adv).uniform_(-1.0, 1.0)
        x_adv = x_adv + noise * eps

    x_adv = _project_to_feasible(x_adv, x_orig, eps, categorical_features)
    x_adv.requires_grad_(True)

    for _ in range(steps):
        if x_adv.grad is not None:
            x_adv.grad.zero_()

        logits = forward_logits(x_adv)
        loss = F.cross_entropy(logits, y)
        loss.backward()

        with torch.no_grad():
            grad = x_adv.grad
            assert grad is not None, "x_adv.grad should not be None after backward()"
            grad_sign = grad.sign()

            x_adv = x_adv + step_size * grad_sign
            x_adv = _project_to_feasible(x_adv, x_orig, eps, categorical_features)

        x_adv.requires_grad_(True)

    return x_adv.detach()


def evaluate_clean(encoder: nn.Module, classifier: nn.Module, loader: DataLoader) -> float:
    """Evaluate clean accuracy of classifier(encoder(x)) on loader."""
    encoder.eval()
    classifier.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)
            z = encoder(x)
            logits = classifier(z)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / max(total, 1)


def evaluate_adv(
    encoder: nn.Module,
    classifier: nn.Module,
    loader: DataLoader,
    eps: torch.Tensor,
    categorical_features: list[list[int]],
    pgd_steps: int,
    step_size: float,
) -> float:
    """Evaluate adversarial accuracy using PGD on input space."""
    encoder.eval()
    classifier.eval()
    correct = 0
    total = 0

    def forward_logits(x_batch: torch.Tensor) -> torch.Tensor:
        z_batch = encoder(x_batch)
        return classifier(z_batch)

    for x, y in loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)

        with torch.enable_grad():
            x_adv = pgd_attack(x, y, forward_logits, eps, categorical_features, pgd_steps, step_size)

        with torch.no_grad():
            logits = forward_logits(x_adv)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    return correct / max(total, 1)
