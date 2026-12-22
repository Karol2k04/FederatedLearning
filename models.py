"""The three models used in every experiment."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAMES = ["random forest", "logistic regression", "neural network"]


def create_model(name):
    """Return a new, untrained model.

    Missing values are filled with the median of the training data.
    Logistic regression and the neural network also need scaled features.
    """
    if name == "random forest":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(class_weight="balanced", random_state=42),
        )
    if name == "logistic regression":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        )
    if name == "neural network":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(16,), alpha=0.01, max_iter=2000, random_state=42),
        )
    raise ValueError(f"Unknown model: {name}")
