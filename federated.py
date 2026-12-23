"""Calculations of federated learning: no Docker

What happens in one experiment:

    random forest (1 round)
        hospital: train_forest()
        server:   merge_forests()

    logistic regression and neural network (100 rounds)
        before round 1:
            hospital: calculate_statistics()
            server:   merge_statistics()
            hospital: scale_data()
        every round:
            hospital: train_logistic_regression() or NeuralNetwork.train()
            server:   average_weights()
"""

import base64
import copy
import pickle
import zlib

import numpy as np

from models import create_model

ROUNDS = 100          # how many times the server averages the weights
LOCAL_EPOCHS = 10     # training steps in a hospital during one round
LEARNING_RATE = 0.5   # size of one training step (logistic regression only)
HIDDEN_NEURONS = 16   # the same as in models.py




def calculate_statistics(X, y):
    """HOSPITAL: calculate sums for every feature. No single patient is sent."""
    return {
        "features": list(X.columns),
        "count": X.count().tolist(),          
        "sum": X.sum().tolist(),
        "sum_of_squares": (X ** 2).sum().tolist(),
        "healthy": int((y == 0).sum()),
        "sick": int((y == 1).sum()),
    }


def merge_statistics(statistics):
    """SERVER: calculate the common mean and standard deviation of every feature."""
    features = np.array(statistics[0]["features"])
    count = np.sum([s["count"] for s in statistics], axis=0)
    total = np.sum([s["sum"] for s in statistics], axis=0)
    total_of_squares = np.sum([s["sum_of_squares"] for s in statistics], axis=0)

    # Skip features that have no value in any training hospital.
    known = count > 0
    features, count = features[known], count[known]
    total, total_of_squares = total[known], total_of_squares[known]

    mean = total / count
    variance = total_of_squares / count - mean ** 2
    std = np.sqrt(np.maximum(variance, 0))
    std[std == 0] = 1  # a constant feature: avoid division by zero

    # The smaller class gets a bigger weight (like class_weight="balanced" in sklearn).
    healthy = sum(s["healthy"] for s in statistics)
    sick = sum(s["sick"] for s in statistics)
    patients = healthy + sick

    return {
        "features": features.tolist(),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "patients": patients,  
        "class_weights": [patients / (2 * healthy), patients / (2 * sick)],
    }


def scale_data(X, scaling):
    """HOSPITAL: fill missing values with the common mean and scale the features."""
    values = X[scaling["features"]].to_numpy(dtype=float)
    mean = np.array(scaling["mean"])
    std = np.array(scaling["std"])
    values = np.where(np.isnan(values), mean, values)
    return (values - mean) / std


# ---------- FedAvg ----------


def average_weights(weights_list, patient_counts):
    """SERVER: average the weights. A hospital with more patients counts more."""
    return np.average(weights_list, axis=0, weights=patient_counts)


# ---------- logistic regression ----------
# Weights are one list of numbers: one per feature and the bias at the end.
# Own implementation, because sklearn cannot do exactly 10 steps from given weights.


def sigmoid(z):
    """Change any number into a probability between 0 and 1."""
    return 1 / (1 + np.exp(-z))


def predict_logistic_regression(weights, X):
    """Return the probability of being sick for every patient."""
    return sigmoid(X @ weights[:-1] + weights[-1])


def train_logistic_regression(weights, X, y, class_weights, patients):
    """HOSPITAL: improve the common weights on own patients and return them.

    In round 1 there are no common weights yet (None), so we start from zeros.
    patients = number of training patients in all hospitals together.
    """
    if weights is None:
        weights = np.zeros(X.shape[1] + 1)
    patient_weights = np.array(class_weights)[y]

    for _ in range(LOCAL_EPOCHS):
        error = patient_weights * (predict_logistic_regression(weights, X) - y)
        gradient = np.append(X.T @ error / len(y), error.mean())
        # L2 penalty, the same as C=1 in sklearn. The bias (last number) has no penalty.
        gradient[:-1] += weights[:-1] / patients
        weights = weights - LEARNING_RATE * gradient
    return weights


# ---------- neural network ----------
# The network has 4 arrays: two with weights and two with biases. They are joined
# into one list of numbers, so the server averages them like logistic regression.


def split_network_weights(weights, feature_count):
    """Change one list of numbers back into the 4 arrays of the network."""
    shapes = [(feature_count, HIDDEN_NEURONS), (HIDDEN_NEURONS, 1), (HIDDEN_NEURONS,), (1,)]
    arrays = []
    start = 0
    for shape in shapes:
        end = start + int(np.prod(shape))
        arrays.append(np.array(weights[start:end]).reshape(shape))
        start = end
    return arrays


def predict_neural_network(weights, X):
    """Return the probability of being sick for every patient."""
    weights_1, weights_2, bias_1, bias_2 = split_network_weights(weights, X.shape[1])
    hidden = np.maximum(X @ weights_1 + bias_1, 0)  # ReLU
    return sigmoid(hidden @ weights_2 + bias_2).ravel()


class NeuralNetwork:
    """HOSPITAL: neural network trained on own patients.

    It is a class, not a function, because the optimizer (Adam) remembers
    its state between rounds. This state stays in the hospital.
    """

    def __init__(self):
        self.network = create_model("neural network")[-1]  # [-1] = without imputer and scaler

    def train(self, weights, X, y):
        """Improve the common weights on own patients and return them.

        In round 1 there are no common weights yet (None). Every hospital then
        starts from the same random weights, because random_state is the same.
        """
        if weights is not None:
            arrays = self.network.coefs_ + self.network.intercepts_
            for old, new in zip(arrays, split_network_weights(weights, X.shape[1])):
                old[:] = new  # replace the numbers inside: Adam uses the same arrays

        for _ in range(LOCAL_EPOCHS):
            self.network.partial_fit(X, y, classes=[0, 1])

        arrays = self.network.coefs_ + self.network.intercepts_
        return np.concatenate([array.ravel() for array in arrays])


# ---------- random forest ----------


def train_forest(X, y):
    """HOSPITAL: train a forest of 100 trees on own patients.

    The forest in sklearn can work with missing values.
    """
    forest = create_model("random forest")[-1]  # [-1] = the forest itself
    forest.set_params(n_estimators=100)         # 4 hospitals x 100 = 400 trees after merging
    return forest.fit(X, y)


def merge_forests(forests):
    """SERVER: put the trees of all hospitals into one big forest (4 x 100 = 400 trees)."""
    merged = copy.deepcopy(forests[0])
    merged.estimators_ = []
    for forest in forests:
        merged.estimators_ += forest.estimators_
    merged.n_estimators = len(merged.estimators_)
    return merged


def forest_to_text(forest):
    """Change a forest into text, so it can be sent as JSON."""
    return base64.b64encode(zlib.compress(pickle.dumps(forest))).decode("ascii")


def text_to_forest(text):
    """Change the text back into a forest.

    Use it only with trusted hospitals: pickle can run any code while loading.
    """
    return pickle.loads(zlib.decompress(base64.b64decode(text)))
