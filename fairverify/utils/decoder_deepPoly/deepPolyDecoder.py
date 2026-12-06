import logging
import torch
import torch.nn as nn
from typing import Tuple

def verify_box_with_deeppoly(classifier: nn.Module, input_lb: torch.Tensor, input_ub: torch.Tensor, center_label: int, device=None) -> bool:
    """
    Main DeepPoly verification entry point.
    Uses tight backsubstitution to get bounds - same idea as in the lectures but
    we keep the affine form all the way back to inputs for better precision.
    """
    device = device or input_lb.device
    input_lb = input_lb.to(device).float().detach().reshape(-1)
    input_ub = input_ub.to(device).float().detach().reshape(-1)

    # Extract layers from the classifier and construct our own list of these
    layers = []
    for layer in classifier:
        if isinstance(layer, nn.Flatten):
            continue
        elif isinstance(layer, nn.Linear):
            layers.append(('linear', layer.weight.data.clone(), 
                          layer.bias.data.clone() if layer.bias is not None else torch.zeros(layer.weight.shape[0], device=device)))
        elif isinstance(layer, nn.ReLU):
            layers.append(('relu',))
        elif isinstance(layer, nn.ReLU6):
            layers.append(('relu6',))
        else:
            raise NotImplementedError(f"Layer type {type(layer)} not supported")
    
    # Get tight bounds using backsubstitution
    tight_bounds = _compute_tight_preact_bounds(layers, input_lb, input_ub, device)
    
    # Figure out output dimension
    out_dim = 2
    for layer_info in reversed(layers):
        if layer_info[0] == 'linear':
            out_dim = layer_info[1].shape[0]
            break
    
    # Check each competing class
    for k in range(out_dim):
        if k == center_label:
            continue
        
        # Compute lower bound of output[center_label] - output[k]
        lb = _compute_backsub_bound(layers, input_lb, input_ub, center_label, k, 
                                  tight_bounds, {}, {}, device)
        # If smaller than 0, than we cannot guarantee that output[center_label] > output[k]
        # which is required to return True ("verified")
        if lb.item() <= 0:
            return False
    
    return True

def _compute_tight_preact_bounds(layers, input_lb, input_ub, device):
    """
    Compute tighter pre-activation bounds by keeping affine forms w.r.t. input.
    Instead of computing bounds layer by layer, we track y = A @ input + b and
    only evaluate concrete bounds when needed. Same idea as backsubstitution in lectures.
    """
    pre_act_bounds = {-1: (input_lb.clone(), input_ub.clone())}
    input_dim = input_lb.numel()
    x_l, x_u = input_lb.clone(), input_ub.clone()
    
    # Affine form: y = A @ input + b (tracks relationship back to input)
    A_l = torch.eye(input_dim, device=device)
    b_l = torch.zeros(input_dim, device=device)
    A_u = torch.eye(input_dim, device=device)
    b_u = torch.zeros(input_dim, device=device)
    
    for i, layer_info in enumerate(layers):
        if layer_info[0] == 'linear':
            W, b = layer_info[1].to(device), layer_info[2].to(device)
            
            # Compose with linear layer: y_new = W @ (A @ input + b_old) + b
            A_l_new = W @ A_l
            b_l_new = W @ b_l + b
            A_u_new = W @ A_u
            b_u_new = W @ b_u + b
            
            A_l, b_l = A_l_new, b_l_new
            A_u, b_u = A_u_new, b_u_new
            
            # Concrete bounds from affine form (same trick as in lectures)
            x_l = (A_l.clamp(min=0) @ input_lb + A_l.clamp(max=0) @ input_ub) + b_l
            x_u = (A_u.clamp(min=0) @ input_ub + A_u.clamp(max=0) @ input_lb) + b_u
            
        elif layer_info[0] in ('relu', 'relu6'):
            # Store pre-activation bounds (tight from backsubstitution)
            pre_act_bounds[i] = (x_l.clone(), x_u.clone())
            
            n = x_l.numel()
            A_l_new = torch.zeros(n, input_dim, device=device)
            b_l_new = torch.zeros(n, device=device)
            A_u_new = torch.zeros(n, input_dim, device=device)
            b_u_new = torch.zeros(n, device=device)
            
            for j in range(n):
                l_j = x_l[j].item()
                u_j = x_u[j].item()
                is_relu6 = (layer_info[0] == 'relu6')
                u_effective = min(u_j, 6.0) if is_relu6 else u_j
                
                if u_j <= 0:
                    pass  # Dead: y = 0
                elif l_j >= 0:
                    if is_relu6 and l_j >= 6:
                        b_l_new[j] = 6.0  # Saturated at 6
                        b_u_new[j] = 6.0
                    elif is_relu6 and u_j > 6:
                        # Crosses 6: lower y >= x, upper line from (l,l) to (u,6)
                        A_l_new[j] = A_l[j]
                        b_l_new[j] = b_l[j]
                        slope = (6.0 - l_j) / (u_j - l_j)
                        A_u_new[j] = slope * A_u[j]
                        b_u_new[j] = slope * b_u[j] + l_j * (1.0 - slope)
                    else:
                        # Identity: y = x
                        A_l_new[j] = A_l[j]
                        b_l_new[j] = b_l[j]
                        A_u_new[j] = A_u[j]
                        b_u_new[j] = b_u[j]
                else:
                    # Ambiguous (l < 0 < u): minimal area heuristic for lower, triangle for upper
                    lam = u_effective / (u_effective - l_j)
                    if u_effective >= abs(l_j):
                        A_l_new[j] = A_l[j]  # y >= x
                        b_l_new[j] = b_l[j]
                    # else y >= 0 (already zeros)
                    A_u_new[j] = lam * A_u[j]
                    b_u_new[j] = lam * b_u[j] - lam * l_j
            
            A_l, b_l = A_l_new, b_l_new
            A_u, b_u = A_u_new, b_u_new
            
            # Post-activation bounds
            x_l = (A_l.clamp(min=0) @ input_lb + A_l.clamp(max=0) @ input_ub) + b_l
            x_u = (A_u.clamp(min=0) @ input_ub + A_u.clamp(max=0) @ input_lb) + b_u
            
            if is_relu6:
                x_l = x_l.clamp(min=0, max=6)
                x_u = x_u.clamp(min=0, max=6)
            else:
                x_l = x_l.clamp(min=0)
                x_u = x_u.clamp(min=0)
    
    return pre_act_bounds


def _compute_backsub_bound(layers, input_lb, input_ub, c, k, pre_act_bounds, alpha_dict, amb_indices_dict, device):
    """
    Compute lower bound of output[c] - output[k] (desired - other) via backward propagation.
    Starts from the output and works back to input, applying ReLU relaxations along the way.
    """
    # Find output dimension
    x_size = input_lb.numel()
    for layer_info in layers:
        if layer_info[0] == 'linear':
            x_size = layer_info[1].shape[0]
    
    # Start with objective: output[c] - output[k]
    W_lb = torch.zeros(x_size, device=device)
    W_lb[c] = 1.0
    W_lb[k] = -1.0
    b_lb = torch.zeros(1, device=device)
    
    # Backpropagate through layers
    for i in range(len(layers) - 1, -1, -1):
        layer_info = layers[i]
        
        if layer_info[0] == 'linear':
            # Nothing relaxed, precise transformer, just go back by one
            W, b = layer_info[1], layer_info[2]
            b_lb = b_lb + W_lb @ b
            W_lb = W_lb @ W
            
        elif layer_info[0] in ('relu', 'relu6'):
            if i not in pre_act_bounds:
                continue
                
            pre_l, pre_u = pre_act_bounds[i]
            n = pre_l.numel()
            
            W_lb_new = torch.zeros(n, device=device)
            b_lb_add = torch.zeros(1, device=device)
            
            for j in range(n):
                l_j, u_j = pre_l[j], pre_u[j]
                w_j = W_lb[j]
                
                if u_j <= 0:
                    pass  # Dead: y = 0
                elif l_j >= 0:
                    if layer_info[0] == 'relu6' and l_j >= 6:
                        b_lb_add = b_lb_add + w_j * 6.0
                    elif layer_info[0] == 'relu6' and u_j > 6:
                        if w_j >= 0:
                            W_lb_new[j] = w_j
                        else:
                            # points (u,6) (l,l)
                            slope = (6 - l_j) / (u_j - l_j)
                            W_lb_new[j] = w_j * slope
                            b_lb_add = b_lb_add + w_j * (l_j - slope * l_j)
                    else:
                        W_lb_new[j] = w_j
                else:
                    # Ambiguous: positive coeff uses lower bound, negative uses upper
                    # points (l, 0) and (u, u) or (u, 6)
                    lam = u_j / (u_j - l_j)
                    if w_j >= 0:
                        # For now this if branch is not used, as alpha_dict works even when empty, 
                        # can be refined with other values to make it more robust
                        if i in alpha_dict and i in amb_indices_dict:
                            amb_idx = amb_indices_dict[i]
                            mask = (amb_idx == j)
                            if mask.any():
                                pos = mask.nonzero(as_tuple=True)[0][0]
                                alpha = alpha_dict[i][pos]
                            else:
                                alpha = 1.0 if u_j >= abs(l_j) else 0.0
                        else: # Note: this branch is always taken
                            alpha = 1.0 if u_j >= abs(l_j) else 0.0
                        W_lb_new[j] = w_j * alpha
                    else:
                        W_lb_new[j] = w_j * lam
                        b_lb_add = b_lb_add + w_j * (-lam * l_j)
            
            W_lb = W_lb_new
            b_lb = b_lb + b_lb_add
    
    # Final evaluation at input bounds
    lb = (W_lb.clamp(min=0) * input_lb + W_lb.clamp(max=0) * input_ub).sum() + b_lb
    
    return lb
