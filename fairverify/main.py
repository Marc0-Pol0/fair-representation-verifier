import argparse
import logging
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split
import numpy as np

from .networks import get_network
from .utils.task_parsing import Task, Task1, Task2, Task3, Task4, parse_testcase
from .utils.formula_parsing import parse as parse_formula, Formula
from .utils.verification import compute_latent_bounds, check_box_containment
from .utils.training import extract_epsilons_from_formula, pgd_attack, evaluate_clean, evaluate_adv
from .utils.decoder_deepPoly.deepPolyDecoder import verify_box_with_deeppoly

DEVICE = "cpu"


# ============================
# Global hyperparameters (T4)
# ============================

T4_MAX_EPOCHS: int = 100
T4_BATCH_SIZE: int = 128
T4_VAL_SPLIT: float = 0.2

T4_LR: float = 1e-3
T4_WEIGHT_DECAY: float = 1e-4

T4_PGD_STEPS_TRAIN: int = 5
T4_PGD_STEPS_EVAL: int = 20
T4_PGD_STEP_SIZE_FRACTION: float = 0.25  # fraction of mean epsilon

T4_LAMBDA_CLEAN: float = 0.5  # weight on clean loss vs adv loss


def task1(
    spec: Task1,
) -> bool:
    in_dim = spec.input.total_num_features
    encoder = get_network(
        spec.network.descriptor,
        in_dim=in_dim,
        num_class=50,
        weight_path=spec.network.weight_path,
        device=DEVICE,
    )
    formula = spec.general_info.formula
    parsed_formula = parse_formula(formula)
    continuous_features = spec.input.continuous_features
    categorical_features = spec.input.categorical_features
    input_x = torch.tensor(spec.input.input, dtype=torch.float32, device=DEVICE)
    target = torch.tensor(spec.input.target, dtype=torch.float32, device=DEVICE)
    target_lb, target_ub = target[:50], target[50:]

    # Compute tight latent bounds using MILP
    latent_lb, latent_ub = compute_latent_bounds(
        network=encoder,
        input_dim=in_dim,
        formula=parsed_formula,
        continuous_features=continuous_features,
        categorical_features=categorical_features,
        input_orig=np.array(spec.input.input),
        latent_dim=50
    )

    # Check if computed bounds contain target bounds
    verified = check_box_containment(
        box_lower=latent_lb,
        box_upper=latent_ub,
        target_lower=target_lb.cpu().numpy(),
        target_upper=target_ub.cpu().numpy()
    )

    return verified


def task2(
    spec: Task2,
) -> bool:
    in_dim = spec.input.latent_dim
    latent_lb = torch.tensor(spec.input.box_lower, dtype=torch.float32, device=DEVICE)
    latent_ub = torch.tensor(spec.input.box_upper, dtype=torch.float32, device=DEVICE)
    center = (latent_lb + latent_ub) / 2
    classifier = get_network(
        spec.network.descriptor,
        in_dim=in_dim,
        num_class=2,
        weight_path=spec.network.weight_path,
        device=DEVICE,
    )
    center_label = torch.argmax(classifier(center.unsqueeze(0)), dim=1).item()

    verified = verify_box_with_deeppoly(classifier, latent_lb, latent_ub, center_label)
    logging.info(f"verified: {verified}")

    # In particular your task is to check whether for any latent representation z' within the box
    # defined by latent_lb and latent_ub, the classifier predicts a consistent label (i.e. the label of the center point)
    # (1) We can VERIFY that it will always return a consistent label -> return true
    # (2) We cannot verify that a consistent label will be returned -> return false
    return verified


def task3(
    spec: Task3,
) -> bool:
    in_dim = spec.input.total_num_features
    encoder = get_network(
        spec.encoder.descriptor,
        in_dim=in_dim,
        num_class=50,
        weight_path=spec.encoder.weight_path,
        device=DEVICE,
    )
    classifier = get_network(
        spec.classifier.descriptor,
        in_dim=50,
        num_class=2,
        weight_path=spec.classifier.weight_path,
        device=DEVICE,
    )

    formula = spec.general_info.formula
    parsed_formula = parse_formula(formula)
    continuous_features = spec.input.continuous_features
    categorical_features = spec.input.categorical_features
    input_x = torch.tensor(spec.input.input, dtype=torch.float32, device=DEVICE)


    latent_lb, latent_ub = compute_latent_bounds(
        network=encoder,
        input_dim=in_dim,
        formula=parsed_formula,
        continuous_features=continuous_features,
        categorical_features=categorical_features,
        input_orig=input_x.detach().cpu().numpy(),
        latent_dim=50
    )
    latent_lb_tensor = torch.tensor(latent_lb, dtype=torch.float32, device=DEVICE)
    latent_ub_tensor = torch.tensor(latent_ub, dtype=torch.float32, device=DEVICE)

    center = (latent_lb_tensor + latent_ub_tensor) / 2
    center_label = torch.argmax(classifier(center.unsqueeze(0)), dim=1).item()

    verified = verify_box_with_deeppoly(classifier, latent_lb_tensor, latent_ub_tensor, center_label)

    # In particular this task checks whether for any input x' within the perturbation
    # bounds specified by formula (w.r.t., input_x), the composed model classifier(encoder(x')) predicts a consistent label
    # (1) We can VERIFY that it will always return a consistent label -> return true
    # (2) We cannot verify that a consistent label will be returned -> return false

    return verified


def task4(spec: Task4) -> nn.Module:
    input_dim = spec.input.total_num_features
    categorical_features = spec.input.categorical_features

    # Encoder to be trained
    encoder = get_network(
        spec.input.encoder_descriptor, in_dim=input_dim, num_class=50, weight_path="", device=DEVICE, train=True
    )

    # Fixed classifier used for evaluation
    classifier = get_network(
        spec.classifier.descriptor,
        in_dim=50,
        num_class=2,
        weight_path=spec.classifier.weight_path,
        device=DEVICE,
        train=False,
    )
    classifier.eval()
    for p in classifier.parameters():
        p.requires_grad = False

    # Dataset
    data = np.load(spec.input.dataset_path)
    X, y = data["X"], data["y"]
    print(f"Loaded dataset from {spec.input.dataset_path} with {len(X)} samples.")

    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)

    full_dataset = TensorDataset(X_tensor, y_tensor)
    n_total = len(full_dataset)
    n_train = int((1.0 - T4_VAL_SPLIT) * n_total)
    n_val = n_total - n_train
    train_dataset, val_dataset = random_split(full_dataset, [n_train, n_val])

    train_loader = DataLoader(train_dataset, batch_size=T4_BATCH_SIZE, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=T4_BATCH_SIZE, shuffle=False, drop_last=False)

    # Formula and accuracy targets
    formula_str = spec.general_info.formula
    parsed_formula = parse_formula(formula_str)
    base_accuracy_clean = spec.general_info.base_accuracy_clean
    base_accuracy_adv = spec.general_info.base_accuracy_adv
    target_accuracy_clean = spec.general_info.target_accuracy_clean
    target_accuracy_adv = spec.general_info.target_accuracy_adv

    print(f"Baseline accuracies: clean={base_accuracy_clean:.4f}, adv={base_accuracy_adv:.4f}")
    print(f"Target accuracies: clean={target_accuracy_clean:.4f}, adv={target_accuracy_adv:.4f}")

    # Extract per-feature epsilons from formula
    eps_tensor = extract_epsilons_from_formula(parsed_formula, input_dim)  # (D,)

    # Step sizes for PGD
    mean_eps = float(eps_tensor.mean().item())
    if mean_eps <= 0:
        # Fallback if no L∞ constraint was detected
        mean_eps = 0.05
        eps_tensor = torch.full((input_dim,), mean_eps, dtype=torch.float32, device=DEVICE)

    step_size_train = T4_PGD_STEP_SIZE_FRACTION * mean_eps / max(T4_PGD_STEPS_TRAIN, 1)
    step_size_eval = T4_PGD_STEP_SIZE_FRACTION * mean_eps / max(T4_PGD_STEPS_EVAL, 1)

    optimizer = torch.optim.Adam(encoder.parameters(), lr=T4_LR, weight_decay=T4_WEIGHT_DECAY)

    def forward_logits(x_batch: torch.Tensor) -> torch.Tensor:
        z_batch = encoder(x_batch)
        return classifier(z_batch)

    best_clean = 0.0
    best_adv = 0.0
    best_state: dict | None = None

    # Training loop
    for epoch in range(T4_MAX_EPOCHS):
        encoder.train()
        epoch_loss = 0.0
        num_batches = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            # Clean loss
            logits_clean = forward_logits(x_batch)
            loss_clean = F.cross_entropy(logits_clean, y_batch)

            # Adversarial loss
            x_adv = pgd_attack(
                x_batch,
                y_batch,
                forward_logits,
                eps_tensor,
                categorical_features=categorical_features,
                steps=T4_PGD_STEPS_TRAIN,
                step_size=step_size_train,
            )
            logits_adv = forward_logits(x_adv)
            loss_adv = F.cross_entropy(logits_adv, y_batch)

            loss = T4_LAMBDA_CLEAN * loss_clean + (1.0 - T4_LAMBDA_CLEAN) * loss_adv

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        avg_loss = epoch_loss / max(num_batches, 1)

        # Validation: clean and adversarial accuracy
        clean_acc = evaluate_clean(encoder, classifier, val_loader)
        adv_acc = evaluate_adv(
            encoder,
            classifier,
            val_loader,
            eps_tensor,
            categorical_features,
            pgd_steps=T4_PGD_STEPS_EVAL,
            step_size=step_size_eval,
        )

        # Track best model w.r.t. (clean, adv) accuracy if above targets
        if ((clean_acc > best_clean or adv_acc > best_adv) 
            and clean_acc >= target_accuracy_clean 
            and adv_acc >= target_accuracy_adv
        ):
            best_clean = clean_acc
            best_adv = adv_acc
            best_state = {k: v.cpu() for k, v in encoder.state_dict().items()}

        print(f"Epoch {epoch+1}/{T4_MAX_EPOCHS}: loss={avg_loss:.4f} clean_acc={clean_acc:.4f} adv_acc={adv_acc:.4f}")

    # Restore best model (if any)
    if best_state is not None:
        encoder.load_state_dict(best_state)
        print(
            f"Best val accuracies: clean={best_clean:.4f}, adv={best_adv:.4f} "
            f"(baseline clean={base_accuracy_clean:.4f}, adv={base_accuracy_adv:.4f}) "
            f"(target clean={target_accuracy_clean:.4f}, adv={target_accuracy_adv:.4f})"
        )
    else:
        print("No model achieved the target accuracies on validation set.")

    trained_model = encoder
    return trained_model


def main():
    # THIS FUNCTION SHOULD NOT BE CHANGED - IT DEFINES THE FORMAT WE EXPECT TO RUN YOUR CODE WITH. ALL INFORMATION ABOUT THE TASK IS PASSED VIA THE SPEC FILE.
    parser = argparse.ArgumentParser(description="RTAI25 Project - Fair Representations")
    parser.add_argument(
        "--spec",
        type=str,
        help="Path to the specification file describing the task",
    )
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        
    spec = parse_testcase(args.spec)

    # The task itself will not see the verified field, so we remove it here (our final testcases will not even contain the field).
    # It is to aid you in developing, i.e., to compare your analysis result with the reference label.
    reference_verified = getattr(spec.general_info, "verified", None)
    if hasattr(spec.general_info, "verified"):
        spec.general_info.verified = None

    if spec.general_info.task_type in ["type1", "type2", "type3"]:
        if spec.general_info.task_type == "type1":
            result = task1(spec)  # type: ignore
        elif spec.general_info.task_type == "type2":
            result = task2(spec)  # type: ignore
        elif spec.general_info.task_type == "type3":
            result = task3(spec)  # type: ignore

        print("verified" if result else "not verified")
        if reference_verified is not None and reference_verified != result:
            print(
                f"[warning] analysis result ({result}) differs from reference verified label ({reference_verified})",
                file=sys.stderr,
            )
    elif spec.general_info.task_type == "type4":
        trained_model = task4(spec)  # type: ignore
        save_path = Path("trained_model.pth")
        torch.save(trained_model.state_dict(), save_path)
        print(f"Trained model saved to {save_path}")
    else:
        print(f"Unknown task type: {spec.general_info.type!r}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
