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
    - the random forest works with missing values itself and has 400 trees (4 x 100),
    - for the other models features are scaled first, then missing values get the mean,
    - the neural network always trains for 1000 epochs (100 rounds x 10).
    """
    if name == "random forest":
        return make_pipeline(
            RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=42),
        )
    if name == "logistic regression":
        return make_pipeline(
            StandardScaler(),
            SimpleImputer(strategy="mean"),
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        )
    if name == "neural network":
        return make_pipeline(
            StandardScaler(),
            SimpleImputer(strategy="mean"),
            MLPClassifier(hidden_layer_sizes=(16,), alpha=0.01, max_iter=1000,
                          n_iter_no_change=1000, random_state=42),
        )
    raise ValueError(f"Unknown model: {name}")
