from fairverify.main import task1, task2, task3, task4
from fairverify.utils.task_parsing import parse_testcase
from pathlib import Path

import pytest
import tomli

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from fairverify.networks import get_network
from fairverify.utils.formula_parsing import parse as parse_formula
from fairverify.utils.training import extract_epsilons_from_formula, evaluate_clean, evaluate_adv

DEVICE = "cpu"


# Repository root (this file lives in tests/)
TEST_DIR = Path(__file__).parent.parent

# Path to the test_cases directory
TEST_CASES_DIR = TEST_DIR / "test_cases"

# Find all .toml files in the test_cases directory
# We handle the case where the directory might not exist or is empty
if TEST_CASES_DIR.is_dir():
    TEST_CASE_FILES = list(TEST_CASES_DIR.rglob("*.toml"))
else:
    TEST_CASE_FILES = []

print(f"Discovered {len(TEST_CASE_FILES)} test case(s) in {TEST_CASES_DIR}/")

def _build_test_id(path: Path) -> str:
    try:
        with open(path, "rb") as f:
            data = tomli.load(f)
        task_type = data.get("general_info", {}).get("task_type")
    except Exception:
        task_type = None

    if task_type:
        return f"{task_type}:{path.name}"
    return path.name


@pytest.mark.parametrize(
    "test_case_path",
    TEST_CASE_FILES,
    ids=[_build_test_id(p) for p in TEST_CASE_FILES],
)
def test_runner(test_case_path):
    """
    This test function is parametrized over all .toml files in the
    test_cases directory. It parses each test case, runs the
    corresponding task, and compares the result with the expected 'verified'
    status from the TOML file.
    """
    # Load the TOML file to get the expected result
    with open(test_case_path, "rb") as f:
        data = tomli.load(f)
    expected_result = data.get("general_info", {}).get("verified", None)

    # Parse the test case spec using the provided utility
    spec = parse_testcase(str(test_case_path))

    # Check that the 'verified' key exists
    if spec.general_info.task_type in ["type1", "type2", "type3"]:
        assert expected_result is not None, f"'verified' key not found in {test_case_path.name}"

    # Select the appropriate task function based on the task type
    if spec.general_info.task_type == "type1":
        result = task1(spec)
    elif spec.general_info.task_type == "type2":
        result = task2(spec)
    elif spec.general_info.task_type == "type3":
        result = task3(spec)
    elif spec.general_info.task_type == "type4":
        # For task 4 we train an encoder and then verify that the resulting encoder + fixed classifier 
        # achieve at least the target clean and adversarial accuracies. 
        # Adversarial accuracy is evaluated using PGD with 200 projection steps.

        # 1) Train encoder with the Task 4 implementation
        encoder = task4(spec)
        encoder.to(DEVICE)
        encoder.eval()

        # 2) Load fixed classifier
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

        # 3) Load dataset
        data = np.load(spec.input.dataset_path)
        X, y = data["X"], data["y"]
        X_tensor = torch.tensor(X, dtype=torch.float32, device=DEVICE)
        y_tensor = torch.tensor(y, dtype=torch.long, device=DEVICE)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=128, shuffle=False)

        # 4) Extract per-feature L∞ radii from the formula
        parsed_formula = parse_formula(spec.general_info.formula)
        input_dim = spec.input.total_num_features
        eps = extract_epsilons_from_formula(parsed_formula, input_dim)

        # If no constraint found, fall back to small epsilon
        if float(eps.max().item()) <= 0.0:
            eps[:] = 0.05

        categorical_features = spec.input.categorical_features

        # 5) PGD attack (200 projections/steps)
        PGD_STEPS = 200
        mean_eps = float(eps.mean().item())
        if mean_eps <= 0:
            mean_eps = 0.05
        step_size = mean_eps / PGD_STEPS

        # 6) Evaluate clean and adversarial accuracies
        clean_acc = evaluate_clean(encoder, classifier, loader)
        adv_acc = evaluate_adv(
            encoder,
            classifier,
            loader,
            eps,
            categorical_features,
            pgd_steps=PGD_STEPS,
            step_size=step_size,
        )

        base_clean = spec.general_info.base_accuracy_clean
        base_adv = spec.general_info.base_accuracy_adv
        target_clean = spec.general_info.target_accuracy_clean
        target_adv = spec.general_info.target_accuracy_adv


        assert clean_acc >= base_clean, (
            f"Task4 clean accuracy {clean_acc:.4f} below baseline {base_clean:.4f} in {test_case_path.name}"
        )
        assert adv_acc >= base_adv, (
            f"Task4 adversarial accuracy {adv_acc:.4f} below baseline {base_adv:.4f} in {test_case_path.name}"
        )
        assert clean_acc >= target_clean, (
            f"Task4 clean accuracy {clean_acc:.4f} below target {target_clean:.4f} in {test_case_path.name}"
        )
        assert adv_acc >= target_adv, (
            f"Task4 adversarial accuracy {adv_acc:.4f} below target {target_adv:.4f} in {test_case_path.name}"
        )

        # We do not use 'result' / 'expected_result' for task4 in this test
        return

    else:
        pytest.fail(f"Unknown task type: {spec.general_info.task_type!r} in {test_case_path.name}")

    # Assert that the result from the task function matches the expected result
    assert result == expected_result, f"Test case {test_case_path.name} failed. Expected {expected_result}, got {result}."
