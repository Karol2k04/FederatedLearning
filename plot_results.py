import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS_FOLDER = Path(__file__).parent / "results"
PLOTS_FOLDER = RESULTS_FOLDER / "plots"

HOSPITALS = ["hospital-a", "hospital-b", "hospital-c", "hospital-d"]
MODELS = ["random forest", "logistic regression", "neural network"]
FL_MODELS = {"random forest": "rf", "logistic regression": "logreg", "neural network": "mlp"}
METRICS = {"accuracy": "Accuracy", "auc": "ROC AUC", "f1": "F1", "sensitivity": "Sensitivity"}

MODEL_COLORS = {"random forest": "#2a78d6", "logistic regression": "#eb6834", "neural network": "#1baf7a"}
METHOD_COLORS = {"local": "#e34948", "centralized": "#6250d6", "federated learning": "#eda100"}
HOSPITAL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
TEXT = "#0b0b0b"
GRAY_TEXT = "#52514e"
GRID = "#e4e3df"
BACKGROUND = "#fcfcfb"




def read_json(path):
    if not path.exists():
        raise SystemExit(f"Missing file {path}. Run this experiment first (see docker-compose.yaml).")
    return json.loads(path.read_text(encoding="utf-8"))


def read_fl_rounds(model, holdout=None, fold=None):
    """Return metrics of all rounds from the newest finished federated experiment."""
    newest = None
    for folder in sorted((RESULTS_FOLDER / "fl").glob("*")):  # names start with the date
        if not (folder / "model_final.json").exists():
            continue  # this experiment was interrupted
        config = read_json(folder / "config.json")
        if (config["model"], config["holdout"], config["fold"]) == (FL_MODELS[model], holdout, fold):
            newest = folder
    if newest is None:
        raise SystemExit(f"No federated results for: {model}, holdout={holdout}, fold={fold}")
    return read_json(newest / "metrics.json")


def join_metrics(metrics_list):
    """Calculate one result for several groups of patients.

    Accuracy, F1 and sensitivity come from the summed confusion matrices. AUC is
    an average, where groups with more patients count more. The exact AUC would need
    predictions for single patients, and hospitals do not send them to the server.
    """
    tn, fp, fn, tp = [sum(m[name] for m in metrics_list) for name in ["tn", "fp", "fn", "tp"]]
    known = [m for m in metrics_list if m["auc"] is not None]
    patients = [m["tn"] + m["fp"] + m["fn"] + m["tp"] for m in known]
    return {
        "accuracy": (tn + tp) / (tn + fp + fn + tp),
        "auc": np.average([m["auc"] for m in known], weights=patients),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "sensitivity": tp / (tp + fn),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def add_overall(results):
    """Add the group "overall" (patients of all hospitals together)."""
    results["overall"] = join_metrics([results[hospital] for hospital in HOSPITALS])
    return results


def read_local(model, part):
    """part: "test" or "cv" (cross-validation)."""
    results = {}
    for hospital in HOSPITALS:
        results[hospital] = read_json(RESULTS_FOLDER / f"local_{hospital}.json")[model][part]
    return add_overall(results)


def read_central(model, part):
    """part: "test" or "cv" (cross-validation)."""
    results = read_json(RESULTS_FOLDER / "central.json")[model][part]
    return add_overall({hospital: results[hospital] for hospital in HOSPITALS})


def read_federated_test(model):
    last_round = read_fl_rounds(model)[-1]
    return add_overall({m["client_id"]: m for m in last_round["per_client"]})


def read_federated_cv(model):
    """Join the results of 5 folds, separately for every hospital."""
    last_rounds = [read_fl_rounds(model, fold=fold)[-1] for fold in range(5)]
    results = {}
    for hospital in HOSPITALS:
        folds = [m for last in last_rounds for m in last["per_client"] if m["client_id"] == hospital]
        results[hospital] = join_metrics(folds)
    return add_overall(results)


# ---------- common parts of the charts ----------


def create_figure(rows, columns, size, share_y=True):
    """Create an empty figure divided into panels."""
    fig, axes = plt.subplots(rows, columns, figsize=size, sharey=share_y, squeeze=False)
    fig.patch.set_facecolor(BACKGROUND)
    for ax in axes.flat:
        ax.set_facecolor(BACKGROUND)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=GRAY_TEXT, labelsize=9)
    return fig, axes


def save_figure(fig, axes, file_name, title, note="", title_y=1.025, legend_y=0.995, note_y=-0.01):
    """Add the title, one legend for all panels and the note, then save the file."""
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, legend_y))
    fig.suptitle(title, fontsize=14, color=TEXT, y=title_y)
    fig.tight_layout()
    fig.text(0.5, note_y, note, ha="center", va="top", fontsize=9, color=GRAY_TEXT)

    PLOTS_FOLDER.mkdir(exist_ok=True)
    fig.savefig(PLOTS_FOLDER / file_name, dpi=150, bbox_inches="tight", facecolor=BACKGROUND)
    plt.close(fig)
    print(f"saved {PLOTS_FOLDER / file_name}")


def draw_bars(data, colors, group_labels, height, bar_width):
    """Draw a figure with bars: one row for every metric.

    data[column][bar][group] = metrics, for example
    data["local"]["random forest"]["hospital-a"] = {"accuracy": 0.84, ...}
    """
    fig, axes = create_figure(len(METRICS), len(data), (15, height))

    for row, (metric, metric_label) in enumerate(METRICS.items()):
        for column, (column_name, bars) in enumerate(data.items()):
            ax = axes[row, column]
            for i, (bar_name, groups) in enumerate(bars.items()):
                values = [metrics[metric] for metrics in groups.values()]
                x = np.arange(len(values)) + (i - (len(bars) - 1) / 2) * bar_width
                ax.bar(x, values, bar_width, color=colors[bar_name], edgecolor=BACKGROUND,
                       linewidth=1.5, label=bar_name.capitalize())
                if "overall" in groups:  # write the number only above the most important bars
                    ax.text(x[-1], values[-1] + 0.015, f"{values[-1]:.2f}",
                            ha="center", va="bottom", fontsize=7, color=TEXT)

            ax.set_xticks(np.arange(len(group_labels)), group_labels)
            ax.set_ylim(0, 1.05)
            if "overall" in groups:
                ax.axvline(len(group_labels) - 1.5, color=GRID, linewidth=1)
            if row == 0:
                ax.set_title(column_name[0].upper() + column_name[1:], fontsize=12, color=TEXT, pad=10)
            if column == 0:
                ax.set_ylabel(metric_label, fontsize=11, color=TEXT)
    return fig, axes


GROUP_LABELS = ["A", "B", "C", "D", "overall\n(all\npatients)"]


# ---------- charts ----------


def plot_comparison():
    """Test results: 3 models x 3 ways of learning."""
    data = {
        "local (each hospital separately)": {model: read_local(model, "test") for model in MODELS},
        "centralized (pooled data)": {model: read_central(model, "test") for model in MODELS},
        "federated learning": {model: read_federated_test(model) for model in MODELS},
    }
    fig, axes = draw_bars(data, MODEL_COLORS, GROUP_LABELS, height=15, bar_width=0.26)
    save_figure(
        fig, axes, "comparison.png", "Test set results: 3 models x 3 training methods",
        "Overall = all test patients of the 4 hospitals as one set (accuracy, F1 and sensitivity from the summed "
        "confusion matrices). Overall AUC = mean of hospital AUCs weighted by number of patients.\n"
        "The AUC of hospital A is unreliable - its test set contains only 2 healthy patients.",
    )


def plot_kfold():
    """5-fold cross-validation: local, central and federated learning."""
    data = {}
    for model in MODELS:
        data[model] = {
            "local": read_local(model, "cv"),
            "centralized": read_central(model, "cv"),
            "federated learning": read_federated_cv(model),
        }
    fig, axes = draw_bars(data, METHOD_COLORS, GROUP_LABELS, height=15, bar_width=0.26)
    save_figure(
        fig, axes, "kfold.png", "5-fold cross-validation: local vs centralized vs federated learning",
        "Same folds in all methods: in each fold the same patients are used for validation and training. "
        "Every training patient is evaluated once, by a model that has not seen them.\n"
        "Hospital = its patients from all 5 folds. Overall = all patients (accuracy, F1 and sensitivity from the "
        "summed confusion matrices; AUC = mean of hospital AUCs weighted by number of patients).",
    )


def plot_loho():
    """Leave one hospital out: central and federated learning in an unseen hospital."""
    central = read_json(RESULTS_FOLDER / "loho.json")
    data = {}
    for model in MODELS:
        data[model] = {
            "centralized": {h: central[h][model] for h in HOSPITALS},
            "federated learning": {h: read_fl_rounds(model, holdout=h)[-1]["holdout"] for h in HOSPITALS},
        }

    labels = []
    for hospital in HOSPITALS:
        metrics = central[hospital][MODELS[0]]
        patients = metrics["tn"] + metrics["fp"] + metrics["fn"] + metrics["tp"]
        labels.append(f"{hospital[-1].upper()}\n({patients} patients)")

    fig, axes = draw_bars(data, METHOD_COLORS, labels, height=14, bar_width=0.36)
    for ax in axes[-1]:
        ax.set_xlabel("Held-out (test) hospital", fontsize=10, color=GRAY_TEXT)
    save_figure(
        fig, axes, "loho.png", "Leave-one-hospital-out: performance on a hospital unseen by the model",
        "Training: training parts (75%) of the other 3 hospitals - the same data in both methods. "
        "Test: all patients of the held-out hospital.\n"
        "Centralized = data of the 3 hospitals pooled in one place. Federated learning = the same 3 hospitals "
        "in a federation (random forest: merged trees; logistic regression and neural network: FedAvg).",
    )


def plot_fl_rounds():
    """Accuracy of the common model after every round (the forest has only one round)."""
    fig, axes = create_figure(1, 2, (14, 5))

    for ax, model in zip(axes[0], ["logistic regression", "neural network"]):
        history = read_fl_rounds(model)
        rounds = [result["round"] for result in history]

        for i, hospital in enumerate(HOSPITALS):
            accuracy = [result["per_client"][i]["accuracy"] for result in history]
            ax.plot(rounds, accuracy, color=HOSPITAL_COLORS[i], linewidth=1.2, alpha=0.9,
                    label=f"Hospital {hospital[-1].upper()} test set")
        overall = [result["global"]["accuracy"] for result in history]
        ax.plot(rounds, overall, color=TEXT, linewidth=2.5, label="All test sets combined")

        # Mark the best round: it shows if the next rounds helped or not.
        best = int(np.argmax(overall))
        ax.plot(rounds[best], overall[best], "o", color=TEXT, markersize=8,
                markeredgecolor=BACKGROUND, markeredgewidth=2)
        ax.annotate(f"max {overall[best]:.3f} (round {rounds[best]})", (rounds[best], overall[best]),
                    xytext=(8, 10), textcoords="offset points", fontsize=9, color=TEXT)
        ax.annotate(f"final {overall[-1]:.3f}", (rounds[-1], overall[-1]),
                    xytext=(-60, -16), textcoords="offset points", fontsize=9, color=TEXT)

        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_title(f"FedAvg - {model.capitalize()}", fontsize=12, color=TEXT, pad=10)
        ax.set_xlabel("Round", fontsize=10, color=TEXT)
        ax.set_xlim(1, rounds[-1])
        ax.set_ylim(0.4, 1.0)

    axes[0, 0].set_ylabel("Global model accuracy", fontsize=11, color=TEXT)
    save_figure(fig, axes, "fl_rounds.png", "Federated learning: accuracy after each round",
                title_y=1.08, legend_y=1.02)


# ---------- non-IID charts ----------

# Name in noniid.json -> label on the chart. The first five go from similar to different hospitals.
SCENARIOS = {
    "iid": "IID", "alpha=10": "α=10", "alpha=1": "α=1", "alpha=0.5": "α=0.5", "alpha=0.1": "α=0.1",
    "quantity": "different\nsizes", "natural": "natural\n(A-D)",
}


def read_noniid_values(noniid, scenario, model, method, metric):
    """Return the metric from every repeat (seed) of one scenario."""
    values = []
    for run in noniid["scenarios"][scenario]:
        if method == "centralized":
            metrics = noniid["central"][model]  # does not depend on the scenario
        elif method == "local":
            metrics = run["models"][model]["local"]
        else:
            metrics = run["models"][model]["federated"]

        if metric == "overfitting":
            values.append(metrics["train_accuracy"] - metrics["accuracy"])
        else:
            values.append(metrics[metric])
    return values


def draw_noniid(noniid, metrics, y_limits):
    """Draw one row for every metric. Points = mean, error bars = standard deviation."""
    fig, axes = create_figure(len(metrics), len(MODELS), (15, 4.6 * len(metrics)), share_y="row")
    x = np.arange(len(SCENARIOS))

    for row, (metric, metric_label) in enumerate(metrics.items()):
        for column, model in enumerate(MODELS):
            ax = axes[row, column]
            for i, (method, color) in enumerate(METHOD_COLORS.items()):
                values = [read_noniid_values(noniid, s, model, method, metric) for s in SCENARIOS]
                mean = np.array([np.mean(v) for v in values])
                std = np.array([np.std(v) for v in values])
                places = x + (i - 1) * 0.08  # a small shift, so the error bars do not overlap

                # The line joins only the first five scenarios: from similar to different hospitals.
                ax.plot(places[:5], mean[:5], color=color, linewidth=2, label=method.capitalize(),
                        linestyle="--" if method == "centralized" else "-")
                ax.errorbar(places, mean, yerr=std, fmt="o", color=color, markersize=6,
                            markeredgecolor=BACKGROUND, markeredgewidth=1.5, elinewidth=1.2, capsize=3)

            ax.axvline(4.5, color=GRID, linewidth=1)
            ax.set_xticks(x, SCENARIOS.values(), fontsize=8)
            ax.set_ylim(*y_limits)
            if row == 0:
                ax.set_title(model.capitalize(), fontsize=12, color=TEXT, pad=10)
            if column == 0:
                ax.set_ylabel(metric_label, fontsize=11, color=TEXT)
            if row == len(metrics) - 1:
                ax.set_xlabel("← similar hospitals          increasingly different hospitals →",
                              fontsize=9, color=GRAY_TEXT, loc="left")
    return fig, axes


def plot_noniid():
    """Results and overfitting when hospitals are more and more different."""
    noniid = read_json(RESULTS_FOLDER / "noniid.json")

    fig, axes = draw_noniid(noniid, {"accuracy": "Accuracy", "auc": "ROC AUC"}, (0.4, 1.0))
    save_figure(
        fig, axes, "noniid.png", "Non-IID: global test performance as hospitals become more different",
        "Global test set: 225 patients, the same in all scenarios. "
        "Points = mean over 5 random splits, error bars = standard deviation (natural: 1 split).\n"
        "Local = mean of the 4 hospital models. Centralized does not depend on the split (it sees all data), "
        "hence the flat line. α = Dirichlet parameter: the smaller it is, the more the class proportions differ.",
        title_y=1.03, legend_y=1.0, note_y=-0.02,
    )

    fig, axes = draw_noniid(noniid, {"overfitting": "train - test (accuracy)"}, (-0.1, 0.4))
    save_figure(
        fig, axes, "noniid_overfitting.png", "Overfitting: train - test accuracy gap",
        "Overfitting = accuracy on the model's training data minus accuracy on the global test set. "
        "The higher the value, the more the model memorized the data instead of generalizing.\n"
        "Local = mean of the 4 hospital models (each measured on its own training data). "
        "Random forests by nature fit the training data almost 100%.",
        title_y=1.05, legend_y=1.0, note_y=-0.02,
    )


if __name__ == "__main__":
    plot_comparison()
    plot_fl_rounds()
    plot_kfold()
    plot_loho()
    plot_noniid()
