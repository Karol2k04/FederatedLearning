"""Create one CSV file with patients for every hospital, to upload in the platform.

The patients are the same as in the experiments, because read_data() is used.

Run: python create_csv.py
"""

from pathlib import Path

from prepare_data import DATA_FOLDER, read_data

# Not in data/, because the experiments treat every folder there as a hospital.
CSV_FOLDER = Path(__file__).parent / "platform" / "csv"


def main():
    CSV_FOLDER.mkdir(exist_ok=True)
    for folder in sorted(DATA_FOLDER.iterdir()):
        X, y = read_data(folder.name)
        X["num"] = y  # diagnosis: 0 = healthy, 1 = sick
        csv_file = CSV_FOLDER / f"{folder.name}.csv"
        X.to_csv(csv_file, index=False)  # a missing value is an empty cell
        print(f"{csv_file.name}: {len(y)} patients, healthy {(y == 0).sum()}, sick {(y == 1).sum()}")


if __name__ == "__main__":
    main()
