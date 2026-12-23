"""Hospital in federated learning: trains on its own patients and never sends them out.

The hospital asks the server for a task, does it, sends the answer and asks again.
It sends only: sums of features, a trained model (or its weights) and metrics.
"""

import json
import os
import time
import urllib.error
import urllib.request

import numpy as np
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

from federated import (
    NeuralNetwork, calculate_statistics, forest_to_text, predict_logistic_regression,
    predict_neural_network, scale_data, text_to_forest, train_forest, train_logistic_regression,
)
from metrics import calculate_metrics, print_metrics
from prepare_data import read_data, split_data

SERVER_URL = "http://fl-server:8000"   # container name of the server
WAIT_SECONDS = 0.1                     # pause before asking the server again

# Settings from docker-compose.yaml
CLIENT_ID = os.environ["CLIENT_ID"]        # for example "hospital-a"
HOLDOUT = os.environ.get("HOLDOUT", "")    # hospital that does not train, only tests
FOLD = os.environ.get("FOLD", "")          # 0-4 = 5-fold cross-validation, empty = normal run


# ---------- communication with the server ----------


def send(path, message=None):
    """Send a message to the server and return its answer.

    Without a message it is a GET request (a question), with a message - POST.
    """
    data = None if message is None else json.dumps(message).encode("utf-8")
    request = urllib.request.Request(SERVER_URL + path, data, {"Content-Type": "application/json"})

    # The server may still be starting, so try for about 60 seconds.
    for _ in range(60):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            # The server works, but it rejected the message. Trying again will not help.
            raise RuntimeError(f"{path}: {error.read().decode()}")
        except OSError:
            time.sleep(1)
    raise RuntimeError(f"No connection with {SERVER_URL}")


# ---------- patients ----------


def choose_patients():
    """Return training patients and evaluation patients of this hospital.

    normal run        - 75% training, 25% test
    FOLD              - one fold of the training patients is used for evaluation
    held-out hospital - no training, evaluation on ALL patients
    """
    X, y = read_data(CLIENT_ID)
    if CLIENT_ID == HOLDOUT:
        return None, None, X, y

    X_train, X_test, y_train, y_test = split_data(X, y)
    if FOLD == "":
        return X_train, y_train, X_test, y_test

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_rows, validation_rows = list(folds.split(X_train, y_train))[int(FOLD)]
    return (X_train.iloc[train_rows], y_train.iloc[train_rows],
            X_train.iloc[validation_rows], y_train.iloc[validation_rows])


# ---------- tasks from the server ----------


def train(task, X_train, y_train, network):
    """Train the model on own patients and return the answer for the server."""
    if task["model_type"] == "rf":
        return {"model": forest_to_text(train_forest(X_train, y_train))}

    # Common weights from the server. In round 1 there are none yet.
    weights = None if task["weights"] is None else np.array(task["weights"])
    X = scale_data(X_train, task["preprocessing"])
    y = y_train.to_numpy()

    if task["model_type"] == "logreg":
        class_weights = task["preprocessing"]["class_weights"]
        patients = task["preprocessing"]["patients"]
        weights = train_logistic_regression(weights, X, y, class_weights, patients)
    else:
        weights = network.train(weights, X, y)
    return {"weights": weights.tolist()}


def evaluate(task, X_eval, y_eval):
    """Test the common model on own patients and return the metrics."""
    if task["model_type"] == "rf":
        y_prob = text_to_forest(task["model"]).predict_proba(X_eval)[:, 1]
    else:
        weights = np.array(task["weights"])
        X = scale_data(X_eval, task["preprocessing"])
        if task["model_type"] == "logreg":
            y_prob = predict_logistic_regression(weights, X)
        else:
            y_prob = predict_neural_network(weights, X)

    y_pred = (y_prob >= 0.5).astype(int)
    metrics = calculate_metrics(y_eval, y_pred, y_prob)
    # The loss is infinite for a probability of exactly 0 or 1, so we stay a bit away from them.
    metrics["loss"] = float(log_loss(y_eval, np.clip(y_prob, 1e-7, 1 - 1e-7), labels=[0, 1]))
    metrics["num_samples"] = len(y_eval)
    return metrics


def main():
    X_train, y_train, X_eval, y_eval = choose_patients()
    num_train = 0 if X_train is None else len(X_train)
    network = NeuralNetwork()  # used only when the server chooses "mlp"
    metrics = None

    send("/fl/register", {"client_id": CLIENT_ID, "num_train": num_train})

    while True:
        task = send(f"/fl/task?client_id={CLIENT_ID}")

        if task["phase"] == "wait":
            time.sleep(WAIT_SECONDS)

        elif task["phase"] == "stats":
            statistics = calculate_statistics(X_train, y_train)
            send("/fl/stats", {"client_id": CLIENT_ID, "stats": statistics})

        elif task["phase"] == "train":
            answer = train(task, X_train, y_train, network)
            send("/fl/update", {"client_id": CLIENT_ID, "round": task["round"],
                                "num_samples": num_train, **answer})

        elif task["phase"] == "evaluate":
            metrics = evaluate(task, X_eval, y_eval)
            send("/fl/metrics", {"client_id": CLIENT_ID, "round": task["round"], **metrics})

        elif task["phase"] == "finished":
            print_metrics(f"{CLIENT_ID}, {len(y_eval)} patients", metrics)
            break


if __name__ == "__main__":
    main()
