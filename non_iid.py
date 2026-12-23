"""Non-IID experiment

1. Join the patients of all real hospitals.
2. Put 25% of them aside as ONE test set, the same for every model.
3. Divide the rest between 4 artificial hospitals. We decide how different they are:

    iid        - random and equal parts, hospitals are similar
    quantity   - different sizes (50%, 25%, 15%, 10%), the same share of sick patients
    alpha=...  - different shares of sick patients, a smaller alpha = bigger differences
    natural    - the real hospitals

4. Compare local, central and federated learning.

Patients are mixed here, so everything runs in one container and federated learning
is a simple loop. It uses the same functions (federated.py) as the real server.

Run: docker compose --profile noniid up --build
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from federated import (
    ROUNDS, NeuralNetwork, average_weights, calculate_statistics, merge_forests, merge_statistics,
    predict_logistic_regression, predict_neural_network, scale_data, train_forest,
    train_logistic_regression,
)
from metrics import calculate_metrics
from models import MODEL_NAMES, create_model
from prepare_data import DATA_FOLDER, read_data, split_data

RESULTS_FILE = Path(__file__).parent / "results" / "noniid.json"

SCENARIOS = ["iid", "quantity", "alpha=10", "alpha=1", "alpha=0.5", "alpha=0.1", "natural"]
REPEATS = 5                               # random divisions in every scenario
HOSPITAL_COUNT = 4
HOSPITAL_SIZES = [0.50, 0.25, 0.15, 0.10]  # scenario "quantity"

# Smallest allowed hospital. Without it a hospital could have no healthy patients at all.
MIN_PATIENTS = 20
MIN_HEALTHY = 3
MIN_SICK = 3
MAX_ATTEMPTS=10000

# In a small hospital a feature may have no values. The imputer skips it, which is fine.
warnings.filterwarnings("ignore", message="Skipping features without any observed values")


# ---------- dividing patients between artificial hospitals ----------
# Every function returns 4 arrays with row numbers of patients, one array per hospital.


def divide_group(rows, shares):
    """Divide one group of patients, for example shares [0.5, 0.25, 0.15, 0.1]."""
    cut_places = (np.cumsum(shares)[:-1] * len(rows)).astype(int)
    return np.split(rows, cut_places)


def split_iid(y, random):
    """Mix all patients and cut them into 4 equal parts."""
    return np.array_split(random.permutation(len(y)), HOSPITAL_COUNT)


def split_quantity(y, random):
    """Hospitals have different sizes, but the same share of sick patients."""
    healthy = random.permutation(np.flatnonzero(y == 0))
    sick = random.permutation(np.flatnonzero(y == 1))
    healthy_parts = divide_group(healthy, HOSPITAL_SIZES)
    sick_parts = divide_group(sick, HOSPITAL_SIZES)
    return [np.concatenate(parts) for parts in zip(healthy_parts, sick_parts)]


def split_dirichlet(y, random, alpha):
    """Hospitals have different shares of sick patients.

    The Dirichlet distribution draws 4 shares that give 100% together, separately
    for healthy and for sick patients. Alpha 10 gives similar shares, with alpha 0.1
    almost the whole group goes to one hospital.
    """
    for i in range(MAX_ATTEMPTS):
            healthy = random.permutation(np.flatnonzero(y == 0))
            healthy_parts = divide_group(healthy, random.dirichlet([alpha] * HOSPITAL_COUNT))

            sick = random.permutation(np.flatnonzero(y == 1))
            sick_parts = divide_group(sick, random.dirichlet([alpha] * HOSPITAL_COUNT))

            # If any hospital is too small, draw everything again.
            correct = all(
                len(h) >= MIN_HEALTHY and len(s) >= MIN_SICK and len(h) + len(s) >= MIN_PATIENTS
                for h, s in zip(healthy_parts, sick_parts)
            )
            if correct:
                return [np.concatenate(parts) for parts in zip(healthy_parts, sick_parts)]
    raise ValueError(f"No correct division for alpha={alpha} after {MAX_ATTEMPTS}")


def split_natural(real_hospitals):
    """Every patient goes back to the real hospital."""
    return [np.flatnonzero(real_hospitals == name) for name in np.unique(real_hospitals)]


def split_patients(scenario, y, real_hospitals, seed):
    """Divide patients according to the name of the scenario."""
    random = np.random.default_rng(seed)
    if scenario == "iid":
        return split_iid(y, random)
    if scenario == "quantity":
        return split_quantity(y, random)
    if scenario == "natural":
        return split_natural(real_hospitals)
    alpha = float(scenario.replace("alpha=", ""))
    return split_dirichlet(y, random, alpha)


# ---------- three ways of learning ----------
# "train_accuracy" is the accuracy on the patients used for training. When it is
# much higher than the accuracy on the test, the model is overfitted.


def train_and_test(model_name, X_train, y_train, X_test, y_test):
    """Train one ordinary model (used for local and central learning)."""
    model = create_model(model_name)
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = calculate_metrics(y_test, y_prob >= 0.5, y_prob)
    metrics["train_accuracy"] = float(model.score(X_train, y_train))
    return metrics


def run_local(model_name, hospitals, X_test, y_test):
    """Every hospital trains its own model. The result is the average of 4 hospitals."""
    results = [train_and_test(model_name, X, y, X_test, y_test) for X, y in hospitals]
    names = ["accuracy", "auc", "f1", "precision", "sensitivity", "train_accuracy"]
    return {name: float(np.mean([result[name] for result in results])) for name in names}


def run_federated(model_name, hospitals, X_test, y_test):
    """Federated learning in a loop. Returns metrics of the common model."""
    X_all = pd.concat([X for X, y in hospitals])  # only to calculate train_accuracy
    y_all = pd.concat([y for X, y in hospitals])

    if model_name == "random forest":
        forest = merge_forests([train_forest(X, y) for X, y in hospitals])
        test_prob = forest.predict_proba(X_test)[:, 1]
        train_prob = forest.predict_proba(X_all)[:, 1]
    else:
        # Common scaling of the data (before round 1).
        scaling = merge_statistics([calculate_statistics(X, y) for X, y in hospitals])
        scaled = [(scale_data(X, scaling), y.to_numpy()) for X, y in hospitals]
        patient_counts = [len(y) for X, y in hospitals]
        networks = [NeuralNetwork() for _ in hospitals]
        weights = None

        for _ in range(ROUNDS):
            updates = []
            for (X, y), network in zip(scaled, networks):
                if model_name == "logistic regression":
                    updates.append(train_logistic_regression(
                        weights, X, y, scaling["class_weights"], scaling["patients"]))
                else:
                    updates.append(network.train(weights, X, y))
            weights = average_weights(updates, patient_counts)

        if model_name == "logistic regression":
            predict = predict_logistic_regression
        else:
            predict = predict_neural_network
        test_prob = predict(weights, scale_data(X_test, scaling))
        train_prob = predict(weights, scale_data(X_all, scaling))

    metrics = calculate_metrics(y_test, test_prob >= 0.5, test_prob)
    metrics["train_accuracy"] = float(np.mean((train_prob >= 0.5) == y_all))
    return metrics


# ---------- the whole experiment ----------


def join_all_patients():
    """Join the patients of all real hospitals. Also returns the hospital of every patient."""
    X_parts, y_parts, hospital_names = [], [], []
    for folder in sorted(DATA_FOLDER.iterdir()):
        X, y = read_data(folder.name)
        X_parts.append(X)
        y_parts.append(y)
        hospital_names += [folder.name] * len(y)
    X = pd.concat(X_parts, ignore_index=True)
    y = pd.concat(y_parts, ignore_index=True)
    return X, y, np.array(hospital_names)


def main():
    X, y, hospital_names = join_all_patients()
    X_train, X_test, y_train, y_test = split_data(X, y)
    real_hospitals = hospital_names[X_train.index]
    print(f"{len(y_train)} training patients, {len(y_test)} test patients")

    # The central model sees all patients, so it does not depend on the division.
    central = {}
    for model_name in MODEL_NAMES:
        central[model_name] = train_and_test(model_name, X_train, y_train, X_test, y_test)
        print(f"central, {model_name}: accuracy {central[model_name]['accuracy']:.3f}")

    results = {"central": central, "scenarios": {}}
    for scenario in SCENARIOS:
        results["scenarios"][scenario] = []
        repeats = 1 if scenario == "natural" else REPEATS  # the real division is only one

        for seed in range(repeats):
            parts = split_patients(scenario, y_train.to_numpy(), real_hospitals, seed)
            hospitals = [(X_train.iloc[rows], y_train.iloc[rows]) for rows in parts]
            run = {
                "seed": seed,
                "hospitals": [{"patients": len(y), "sick": float(y.mean())} for X, y in hospitals],
                "models": {},
            }

            sizes = ", ".join(f"{h['patients']} ({h['sick']:.0%} sick)" for h in run["hospitals"])
            print(f"\n{scenario}, seed {seed}: {sizes}")
            for model_name in MODEL_NAMES:
                local = run_local(model_name, hospitals, X_test, y_test)
                federated = run_federated(model_name, hospitals, X_test, y_test)
                run["models"][model_name] = {"local": local, "federated": federated}
                print(f"  {model_name}: accuracy local {local['accuracy']:.3f}, "
                      f"federated {federated['accuracy']:.3f}")
            results["scenarios"][scenario].append(run)

    RESULTS_FILE.parent.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nResults saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
