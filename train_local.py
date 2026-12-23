"""Local learning: every hospital trains the models only on its own patients.

The loop goes through every hospital folder found in data/. In Docker each
container sees only one folder, so it trains models of one hospital.

Run: docker compose --profile baseline up --build
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from metrics import calculate_metrics, print_metrics
from models import MODEL_NAMES, create_model
from prepare_data import DATA_FOLDER, read_data, split_data

RESULTS_FOLDER = Path(__file__).parent / "results"


def test_model(model_name, X_train, y_train, X_test, y_test):
    """Train on the training patients and calculate metrics on the test patients."""
    model = create_model(model_name)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]  # column 1 = probability of "sick"
    return calculate_metrics(y_test, y_pred, y_prob)


def cross_validate(model_name, X_train, y_train):
    """5-fold cross-validation on the training patients (the test set is not used).

    Every patient is predicted once, by a model that has not seen this patient.
    The metrics are calculated from all these predictions together. Only AUC is
    calculated in every fold and then averaged, the same as in federated learning.
    """
    y_true, y_pred, y_prob = [], [], []
    fold_aucs, fold_sizes = [], []
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for train_rows, validation_rows in folds.split(X_train, y_train):
        model = create_model(model_name)
        model.fit(X_train.iloc[train_rows], y_train.iloc[train_rows])

        X_validation = X_train.iloc[validation_rows]
        y_validation = y_train.iloc[validation_rows]
        prob = model.predict_proba(X_validation)[:, 1]
        y_true.extend(y_validation)
        y_pred.extend(model.predict(X_validation))
        y_prob.extend(prob)
        fold_aucs.append(roc_auc_score(y_validation, prob))
        fold_sizes.append(len(validation_rows))

    result = calculate_metrics(y_true, y_pred, y_prob)
    result["auc"] = float(np.average(fold_aucs, weights=fold_sizes))
    return result


def main():
    hospitals = sorted(folder.name for folder in DATA_FOLDER.iterdir())
    RESULTS_FOLDER.mkdir(exist_ok=True)

    for hospital in hospitals:
        X, y = read_data(hospital)
        X = X.dropna(axis=1, how="all")  # remove columns without any value
        X_train, X_test, y_train, y_test = split_data(X, y)
        results = {}

        print(f"\n{hospital}: {len(y_train)} training patients, {len(y_test)} test patients")
        for model_name in MODEL_NAMES:
            cv = cross_validate(model_name, X_train, y_train)
            test = test_model(model_name, X_train, y_train, X_test, y_test)
            print_metrics(f"  {model_name} (5-fold)", cv)
            print_metrics(f"  {model_name} (test)", test)
            results[model_name] = {"cv": cv, "test": test}

        # Every hospital has its own file, for example results/local_hospital-a.json
        results_file = RESULTS_FOLDER / f"local_{hospital}.json"
        results_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Results saved to {results_file}")


if __name__ == "__main__":
    main()
