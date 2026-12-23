"""Central learning: patients of all hospitals are joined and train one common model.

Run: docker compose --profile baseline up --build
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from metrics import calculate_metrics, print_metrics
from models import MODEL_NAMES, create_model
from prepare_data import DATA_FOLDER, read_data, split_data

RESULTS_FILE = Path(__file__).parent / "results" / "central.json"


def assign_folds(X_train, y_train):
    """Return the fold number (0-4) of every training patient of one hospital.

    The settings are the same as in train_local.py, so every patient
    is in the same fold as in local learning.
    """
    fold_numbers = np.zeros(len(y_train), dtype=int)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for number, (_, validation_rows) in enumerate(folds.split(X_train, y_train)):
        fold_numbers[validation_rows] = number
    return fold_numbers


def join_hospitals(hospitals):
    """Split every hospital into training and test patients, then join the training parts.

    Returns:
        X_train, y_train - training patients of all hospitals together
        info  - table with the hospital and the fold of every training patient
        tests - test patients, separately for every hospital: {hospital: (X_test, y_test)}
    """
    X_parts, y_parts, info_parts = [], [], []
    tests = {}

    for hospital in hospitals:
        X, y = read_data(hospital)
        X_train, X_test, y_train, y_test = split_data(X, y)

        X_parts.append(X_train)
        y_parts.append(y_train)
        info_parts.append(pd.DataFrame({"hospital": hospital, "fold": assign_folds(X_train, y_train)}))
        tests[hospital] = (X_test, y_test)

    # ignore_index=True numbers the joined patients again from 0.
    X_train = pd.concat(X_parts, ignore_index=True)
    y_train = pd.concat(y_parts, ignore_index=True)
    info = pd.concat(info_parts, ignore_index=True)
    return X_train, y_train, info, tests


def test_model(model, X_test, y_test):
    """Calculate metrics of a trained model on the given patients."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]  # column 1 = probability of "sick"
    return calculate_metrics(y_test, y_pred, y_prob)


def cross_validate_central(model_name, X_train, y_train, info):
    """5-fold cross-validation on the joined training patients.

    In every step one fold of ALL hospitals is used for validation
    and the other four folds are used for training.

    Returns metrics for all patients together and for every hospital separately.
    AUC is calculated in every fold of every hospital and then averaged, the same
    as in federated learning.
    """
    y_pred = np.zeros(len(y_train), dtype=int)
    y_prob = np.zeros(len(y_train))
    hospitals = info["hospital"].unique()
    fold_aucs = {hospital: [] for hospital in hospitals}
    fold_sizes = {hospital: [] for hospital in hospitals}

    for fold in range(5):
        validation = info["fold"] == fold  # True for patients of this fold
        training = ~validation             # True for all other patients

        model = create_model(model_name)
        model.fit(X_train[training], y_train[training])
        y_pred[validation] = model.predict(X_train[validation])
        y_prob[validation] = model.predict_proba(X_train[validation])[:, 1]

        for hospital in hospitals:
            rows = validation & (info["hospital"] == hospital)
            fold_aucs[hospital].append(roc_auc_score(y_train[rows], y_prob[rows]))
            fold_sizes[hospital].append(int(rows.sum()))

    results = {"all": calculate_metrics(y_train, y_pred, y_prob)}
    results["all"]["auc"] = float(np.average(
        np.concatenate(list(fold_aucs.values())), weights=np.concatenate(list(fold_sizes.values()))))
    for hospital in hospitals:
        rows = info["hospital"] == hospital
        results[hospital] = calculate_metrics(y_train[rows], y_pred[rows], y_prob[rows])
        results[hospital]["auc"] = float(np.average(fold_aucs[hospital], weights=fold_sizes[hospital]))
    return results


def main():
    hospitals = sorted(folder.name for folder in DATA_FOLDER.iterdir())
    X_train, y_train, info, tests = join_hospitals(hospitals)

    # All test patients together, in addition to the separate test of every hospital.
    X_test_all = pd.concat([X_test for X_test, _ in tests.values()])
    y_test_all = pd.concat([y_test for _, y_test in tests.values()])
    tests["all"] = (X_test_all, y_test_all)

    print(f"{len(y_train)} training patients, {len(y_test_all)} test patients")
    results = {}

    for model_name in MODEL_NAMES:
        print(f"\n{model_name}")
        cv = cross_validate_central(model_name, X_train, y_train, info)
        print_metrics("  5-fold, all hospitals", cv["all"])

        # The final model learns from all training patients.
        model = create_model(model_name)
        model.fit(X_train, y_train)

        test = {}
        for name, (X_test, y_test) in tests.items():
            test[name] = test_model(model, X_test, y_test)
            print_metrics(f"  test, {name}", test[name])

        results[model_name] = {"cv": cv, "test": test}

    RESULTS_FILE.parent.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nResults saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
