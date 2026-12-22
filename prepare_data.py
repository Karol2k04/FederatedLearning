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


def read_patients(file_path):
    """Return a list of patients, each one as a list of 75 numbers.

    One patient takes several lines in the file and ends with the word "name".
    Damaged records (known problem of cleveland.data) are skipped.
    """
    text = file_path.read_text(errors="replace")
    patients = []
    record = []
    for value in text.split():
        if value != "name":
            record.append(value)
            continue

        # The word "name" means that the record of this patient is finished.
        if len(record) == RECORD_LENGTH:
            try:
                patients.append([float(number) for number in record])
            except ValueError:
                pass  # damaged record: it contains something that is not a number
        record = []
    return patients


def read_data(hospital):
    """Read one hospital and return X (features) and y (0 = healthy, 1 = sick).

    Example: X, y = read_data("hospital-a")
    """
    patients = []
    for file_path in sorted((DATA_FOLDER / hospital).glob("*.data")):
        patients += read_patients(file_path)
    if not patients:
        raise FileNotFoundError(f"No patients found in {DATA_FOLDER / hospital}")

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
