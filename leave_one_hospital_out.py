"""Leave one hospital out (LOHO), central version.


The federated version of this experiment is started with run_loho.ps1.

Run: docker compose --profile loho up --build
"""

import json
from pathlib import Path

import pandas as pd

from metrics import print_metrics
from models import MODEL_NAMES, create_model
from prepare_data import DATA_FOLDER, read_data, split_data
from train_central import test_model

RESULTS_FILE = Path(__file__).parent / "results" / "loho.json"


def join_training_patients(hospitals):
    """Join the training patients (75%) of the given hospitals.

    We do not use all their patients, because in federated learning hospitals
    also train on 75%. This way both versions learn from the same people.
    """
    X_parts, y_parts = [], []
    for hospital in hospitals:
        X, y = read_data(hospital)
        X_train, X_test, y_train, y_test = split_data(X, y)
        X_parts.append(X_train)
        y_parts.append(y_train)
    return pd.concat(X_parts, ignore_index=True), pd.concat(y_parts, ignore_index=True)


def main():
    hospitals = sorted(folder.name for folder in DATA_FOLDER.iterdir())
    results = {}

    for held_out in hospitals:
        training_hospitals = [hospital for hospital in hospitals if hospital != held_out]
        X_train, y_train = join_training_patients(training_hospitals)
        X_test, y_test = read_data(held_out)  # ALL patients of the held-out hospital
        results[held_out] = {}

        print(f"\nheld-out {held_out}: {len(y_train)} training patients, {len(y_test)} test patients")
        for model_name in MODEL_NAMES:
            model = create_model(model_name)
            if model_name=="random forest":
                model[-1].set_params(n_estimators=100 * len(training_hospitals))#set numbers of hospitals 300
            
            model.fit(X_train, y_train)
            results[held_out][model_name] = test_model(model, X_test, y_test)
            print_metrics(f"  {model_name}", results[held_out][model_name])

    RESULTS_FILE.parent.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nResults saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
