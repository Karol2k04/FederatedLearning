"""Read the raw UCI Heart Disease files and prepare them for training."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_FOLDER = Path(__file__).parent / "data"

# Column name -> position of the value in a patient record (counted from 0).
FEATURES = {
    "age": 2,
    "sex": 3,
    "cp": 8,         # chest pain type
    "trestbps": 9,   # resting blood pressure
    "chol": 11,      # cholesterol
    "fbs": 15,       # fasting blood sugar > 120 mg/dl
    "restecg": 18,   # resting ECG result
    "thalach": 31,   # maximum heart rate
    "exang": 37,     # angina caused by exercise
    "oldpeak": 39,   # ST depression
    "slope": 40,     # slope of the ST segment
    "ca": 43,        # number of major vessels
    "thal": 50,      # thallium test result
}
DIAGNOSIS = 57       # 0 = healthy, 1-4 = sick
RECORD_LENGTH = 75   # numbers in one correct patient record

reported = set()     # hospitals whose report was already printed


def read_patients(file_path):
    """Return a list of patients (75 numbers each) and the number of rejected records.

    One patient takes several lines in the file and ends with the word "name".
    Damaged records (known problem of cleveland.data) are skipped and counted.
    """
    text = file_path.read_text(errors="replace")
    patients = []
    rejected = {"wrong number of values": 0, "value is not a number": 0,
                "unfinished record at the end of the file": 0}
    record = []
    for value in text.split():
        if value != "name":
            record.append(value)
            continue

        # The word "name" means that the record of this patient is finished.
        if len(record) != RECORD_LENGTH:
            rejected["wrong number of values"] += 1
        else:
            try:
                patients.append([float(number) for number in record])
            except ValueError:
                rejected["value is not a number"] += 1
        record = []
    if record:
        rejected["unfinished record at the end of the file"] += 1
    return patients, rejected


def print_report(hospital, used, rejected):
    """Print how many records were rejected and why (once for every hospital)."""
    if hospital in reported:
        return
    reported.add(hospital)
    reasons = ", ".join(f"{reason}: {count}" for reason, count in rejected.items() if count)
    print(f"[data] {hospital}: {used} patients used, {sum(rejected.values())} records rejected"
          + (f" ({reasons})" if reasons else ""), flush=True)


def read_data(hospital):
    """Read one hospital and return X (features) and y (0 = healthy, 1 = sick).

    Example: X, y = read_data("hospital-a")
    """
    patients = []
    rejected = {}
    for file_path in sorted((DATA_FOLDER / hospital).glob("*.data")):
        file_patients, file_rejected = read_patients(file_path)
        patients += file_patients
        for reason, count in file_rejected.items():
            rejected[reason] = rejected.get(reason, 0) + count
    if not patients:
        raise FileNotFoundError(f"No patients found in {DATA_FOLDER / hospital}")
    print_report(hospital, len(patients), rejected)

    table = pd.DataFrame(patients)
    X = table[list(FEATURES.values())]
    X.columns = list(FEATURES.keys())

    # Missing values: -9 in every column, and also 0 for cholesterol.
    X = X.replace(-9, np.nan)
    X["chol"] = X["chol"].replace(0, np.nan)

    y = (table[DIAGNOSIS] > 0).astype(int)
    return X, y


def split_data(X, y):
    """Split patients into 75% training and 25% test.

    random_state=42 gives the same test patients every time, so all methods
    (local, central, federated) are compared on the same people.
    """
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)


if __name__ == "__main__":
    for folder in sorted(DATA_FOLDER.iterdir()):
        X, y = read_data(folder.name)
        X_train, X_test, y_train, y_test = split_data(X, y)
        print(f"{folder.name}: {len(y)} patients, healthy {(y == 0).sum()}, sick {(y == 1).sum()}, "
              f"train {len(y_train)}, test {len(y_test)}")
