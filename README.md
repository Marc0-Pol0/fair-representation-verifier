# Fair Representation Verifier

Certifying that neural encoders treat similar individuals alike, using exact MILP bounds (Gurobi) and DeepPoly abstract interpretation, and training encoders that hold up under attack with PGD adversarial training.

```mermaid
flowchart LR
    X["Input x<br/>continuous + one-hot features"] -->|encoder| Z["Latent representation<br/>50 dimensions"]
    Z -->|classifier| Y["Label"]
    T1["Task 1 · MILP<br/>tightest latent box"] -.-> Z
    T2["Task 2 · DeepPoly<br/>same label over the box"] -.-> Y
    T4["Task 4 · PGD adversarial training<br/>of the encoder"] -.-> X
```

*Task 3 chains Task 1 and Task 2 to certify the full encoder → classifier pipeline end to end.*

## Context

Course project for **Reliable and Trustworthy Artificial Intelligence** at **ETH Zurich**, Fall 2025, built as a team of three with **Alberto Lanzini** and **Tomasz Puczel**.

- **Me (Marco Paina):** Task 4, the adversarial training pipeline (`fairverify/utils/training.py`, `task4` in `main.py`) and its accuracy checks in the test suite. I also contributed to the MILP verifier (formula and slice handling).
- **Alberto Lanzini:** the MILP verifier (Task 1).
- **Tomasz Puczel:** the DeepPoly verifier (Tasks 2 and 3).

The course staff provided the CLI skeleton, the spec and formula parsers (`task_parsing.py`, `formula_parsing.py`), the network factory (`networks.py`), the pretrained networks, the datasets and the test cases. Solving uses PyTorch and Gurobi.

## What it does

A *fair representation* encoder maps individuals described by tabular features (continuous values plus one-hot categorical groups) to a 50-dimensional latent space, where a downstream classifier makes a binary decision. Fairness is stated as a logical formula over the input: which features may change, and by how much, while two individuals still count as "similar". For example:

```
(||x[0:6] - x_orig[0:6]||_inf ≤ 0.5 ∧ x[6:13] = x_orig[6:13] ∧ …) ∧ (x[0:5] = x_orig[0:5] ∧ ||x[5:6] - x_orig[5:6]||_inf ≤ 0.3897)
```

Each test case is a TOML spec with networks, an input and a formula, and the program solves one of four tasks:

| Task | Question | Method |
|---|---|---|
| 1 | Does the tightest latent box around `encoder(similar inputs)` contain the target box? | MILP (Gurobi) |
| 2 | Does the classifier give the same label to every point in a latent box? | DeepPoly |
| 3 | Does `classifier(encoder(x'))` give the same label for every similar `x'`? | MILP + DeepPoly |
| 4 | Train an encoder that meets clean and adversarial accuracy targets against a fixed classifier | PGD adversarial training |

Verification has to be **sound**: claiming "verified" for a property that does not hold is penalized much more heavily than failing to prove a true one.

## Technical highlights

**Formulas compiled to MILP (Task 1).** The parsed formula AST becomes Gurobi constraints. L∞ norms become bounds on input slices and equalities fix categorical groups. Disjunctions use binary variables with indicator constraints, and each categorical group gets a one-hot constraint. ReLU and ReLU6 layers are encoded exactly with big-M binaries. One shared model is minimized and maximized for each of the 50 latent dimensions, which gives the tightest axis-aligned box.

**DeepPoly with back-substitution (Task 2).** Bounds are kept as affine forms of the input all the way through the network, so pre-activation bounds are much tighter than with layer-by-layer intervals. Unstable ReLUs use the minimal-area lower relaxation and the triangle upper bound. ReLU6 has dedicated relaxations for its saturated and partially saturated regions. The final check back-substitutes the margin `y_c − y_k` for every competing class down to the input.

**Composition (Task 3).** The exact MILP latent box over-approximates the encoder's image of the input region, and DeepPoly then certifies the classifier over that box. Together they certify the full pipeline soundly.

**Adversarial training (Task 4).**
- **Threat model from the formula.** Per-feature L∞ radii are read directly from the formula AST, taking the per-feature maximum over disjuncts, so training covers the whole region being certified.
- **Feasible PGD.** The attack starts from a random point in the region, takes sign-gradient steps, and projects back onto the per-feature box. One-hot categorical groups stay fixed, so adversarial examples remain valid individuals.
- **Training objective.** Clean and adversarial cross-entropy are mixed 50/50 and backpropagated through the frozen classifier into the encoder.
- **Model selection.** Each epoch is scored with a stronger 20-step PGD on a held-out validation split, and the best checkpoint that meets both targets is kept.
- **Speed.** Training runs on CPU and finishes within each spec's time limit.

## Getting started

Requires Python 3.10. Tasks 1 and 3 also need a **Gurobi license**: either the free [academic license](https://www.gurobi.com/academia/academic-program-and-licenses), set up with `grbgetkey <key>`, or the size-limited license bundled with newer gurobipy releases (`pip install gurobipy==13.0.3`), which is enough for the public specs. Some of those specs take a few minutes. Tasks 2 and 4 don't need a license.

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# or: conda env create -f environment.yaml && conda activate rtai-project
```

Run from the repository root, because spec files reference `networks/` and `datasets/` by relative path:

```bash
python -m fairverify.main --spec test_cases/task2/task2_1.toml   # prints "verified" or "not verified"
python -m fairverify.main --spec test_cases/task4/task4_1.toml   # trains and writes trained_model.pth
python -m fairverify.main --spec test_cases/task1/task1_0.toml --debug   # verbose logging

python -m pytest tests -k type2   # compare against the reference labels
bash scripts/evaluate.sh          # run every spec (scripts/evaluate.ps1 on Windows)
```

For Task 4 specs, the pytest suite trains an encoder and checks both accuracy targets under a 200-step PGD attack.

## Results

The course staff graded the submission on hidden test cases. A correct "verified" earns 1 point, "not verified" earns nothing, and an unsound answer costs points.

| Task | Method | Hidden cases | Correct answers | Unsound | Points |
|---|---|---|---|---|---|
| 1 | MILP | 60 | 60 | 0 | **40 / 40** |
| 2 | DeepPoly | 60 | 59 | 1 | **38 / 40** |
| 3 | MILP + DeepPoly | 60 | 60 | 0 | **34 / 34** |
| 4 | PGD adversarial training | 20 | — | — | **6 / 20** |
| | | | | **Total** | **118 / 134** |

The MILP verifier and the end-to-end pipeline proved every verifiable property in the hidden set with no unsound answers, and DeepPoly proved all 40 of its verifiable cases. For Task 4, the course measured accuracy on a held-out test set under a multi-restart, 200-step PGD attack. The trained encoders beat the clean-accuracy baseline in all 20 configurations, met both baselines in 8, and met both the clean and adversarial targets in 4.

## Repository structure

```
fairverify/
  main.py                  CLI entry point: task1 … task4
  networks.py              network factory (course-provided)
  utils/
    verification.py        MILP encoding of networks and formulas (Gurobi)
    decoder_deepPoly/
      deepPolyDecoder.py   DeepPoly with back-substitution
    training.py            formula → epsilons, PGD attack, adversarial-training helpers
    formula_parsing.py     formula parser (course-provided)
    task_parsing.py        TOML spec parser (course-provided)
networks/                  pretrained encoders and classifiers (course-provided)
datasets/                  Task 4 training data (course-provided)
test_cases/                public specs with reference labels (course-provided)
tests/test_specs.py        pytest suite over all specs
scripts/                   evaluate.sh / evaluate.ps1: run every spec
requirements.txt, environment.yaml
```
