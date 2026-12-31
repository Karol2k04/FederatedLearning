"""Federated learning server: joins the models of the hospitals into one common model.

The server has no access to patients and never connects to a hospital.
Hospitals ask it again and again: "do you have a task for me?" (GET /fl/task).

Phases of the experiment:

    waiting  -> all 4 hospitals must register
    stats    -> hospitals send sums, the server calculates the common scaling (not for rf)
    train    -> hospitals train and send their models, the server joins them
    evaluate -> hospitals test the common model on their own patients
                (then the next round starts again from "train")
    finished -> the end

The server goes to the next phase only when all hospitals have answered.
"""

import json
import os
from datetime import datetime
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException

from federated import (
    LEARNING_RATE, LOCAL_EPOCHS, ROUNDS,
    average_weights, forest_to_text, merge_forests, merge_statistics, text_to_forest,
)

HOSPITALS = ["hospital-a", "hospital-b", "hospital-c", "hospital-d"]

# Settings from docker-compose.yaml
FL_MODEL = os.environ.get("FL_MODEL", "rf")   # rf, logreg or mlp
HOLDOUT = os.environ.get("HOLDOUT", "")       # hospital that does not train, only tests
FOLD = os.environ.get("FOLD", "")             # 0-4 = 5-fold cross-validation, empty = normal run

# The forests are joined once. There are no weights to improve in the next rounds.
NUM_ROUNDS = 1 if FL_MODEL == "rf" else ROUNDS

# Hospitals that train (all without the held-out one).
TRAINERS = [hospital for hospital in HOSPITALS if hospital != HOLDOUT]


class State:
    """Everything the server remembers during the experiment."""

    def __init__(self):
        self.phase = "waiting"
        self.round = 0
        self.scaling = None       # common mean and standard deviation (logreg, mlp)
        self.weights = None       # common weights (logreg, mlp)
        self.forest = None        # common forest as text (rf)

        # Answers of the hospitals: {hospital: answer}
        self.registered = {}
        self.statistics = {}
        self.updates = {}
        self.metrics = {}

        self.history = []         # metrics of all finished rounds
        self.informed = set()     # hospitals that know about the end


state = State()
app = FastAPI()

# All endpoints are "async def", so the server handles one message at a time
# and two hospitals can never change the state at the same moment.


# ---------- endpoints ----------


@app.post("/fl/register")
async def register(message: dict):
    """A hospital reports that it is ready."""
    check_hospital(message["client_id"], HOSPITALS)
    check_phase("waiting")
    state.registered[message["client_id"]] = message["num_train"]
    log(f"registered {message['client_id']} ({message['num_train']} training patients)")

    if len(state.registered) == len(HOSPITALS):
        if FL_MODEL == "rf":
            start_round(1)
        else:
            state.phase = "stats"
    return {"ok": True}


@app.get("/fl/task")
async def task(client_id: str):
    """A hospital asks: do you have a task for me? "wait" = no, ask again soon."""
    check_hospital(client_id, state.registered)
    trains = client_id in TRAINERS

    if state.phase == "stats" and trains and client_id not in state.statistics:
        return {"phase": "stats"}
    if state.phase == "train" and trains and client_id not in state.updates:
        return model_task()
    if state.phase == "evaluate" and client_id not in state.metrics:
        return model_task()
    if state.phase == "finished":
        state.informed.add(client_id)
        if len(state.informed) == len(HOSPITALS):
            server.should_exit = True  # everybody knows about the end
        return {"phase": "finished"}
    return {"phase": "wait"}


@app.post("/fl/stats")
async def receive_statistics(message: dict):
    """A hospital sends the sums of its features."""
    check_hospital(message["client_id"], TRAINERS)
    check_phase("stats")
    state.statistics[message["client_id"]] = message["stats"]

    if len(state.statistics) == len(TRAINERS):
        state.scaling = merge_statistics([state.statistics[h] for h in TRAINERS])
        start_round(1)
    return {"ok": True}


@app.post("/fl/update")
async def receive_update(message: dict):
    """A hospital sends its trained model."""
    check_hospital(message["client_id"], TRAINERS)
    check_phase("train", message["round"])
    state.updates[message["client_id"]] = message

    if len(state.updates) == len(TRAINERS):
        join_models()
        state.phase = "evaluate"
    return {"ok": True}


@app.post("/fl/metrics")
async def receive_metrics(message: dict):
    """A hospital sends the results of the common model on its own patients."""
    check_hospital(message["client_id"], state.registered)
    check_phase("evaluate", message["round"])
    state.metrics[message["client_id"]] = message

    if len(state.metrics) == len(HOSPITALS):
        finish_round()
    return {"ok": True}


@app.get("/fl/status")
async def status():
    """Preview for a person: http://localhost:8000/fl/status"""
    return {
        "model": FL_MODEL,
        "phase": state.phase,
        "round": state.round,
        "num_rounds": NUM_ROUNDS,
        "clients": state.registered,
        "holdout": HOLDOUT or None,
        "last_metrics": state.history[-1] if state.history else None,
    }


# ---------- what the server does between the messages ----------


def start_round(number):
    """Forget the answers from the previous round and ask hospitals to train."""
    state.round = number
    state.updates = {}
    state.metrics = {}
    state.phase = "train"


def model_task():
    """Task "train" or "evaluate" together with the current common model."""
    return {
        "phase": state.phase,
        "round": state.round,
        "model_type": FL_MODEL,
        "preprocessing": state.scaling,
        "weights": state.weights,
        "model": state.forest,
    }


def join_models():
    """Make one common model from the models of the hospitals."""
    updates = [state.updates[hospital] for hospital in TRAINERS]

    if FL_MODEL == "rf":
        forests = [text_to_forest(update["model"]) for update in updates]
        state.forest = forest_to_text(merge_forests(forests))
    else:
        weights = [update["weights"] for update in updates]
        patients = [update["num_samples"] for update in updates]
        state.weights = average_weights(weights, patients).tolist()


def finish_round():
    """Save the metrics, then start the next round or finish the experiment."""
    trainers_metrics = [state.metrics[hospital] for hospital in TRAINERS]
    result = {
        "round": state.round,
        "global": calculate_global_metrics(trainers_metrics),
        "per_client": trainers_metrics,
    }
    if HOLDOUT:
        result["holdout"] = state.metrics[HOLDOUT]
    state.history.append(result)

    # Print only every tenth round, so the log stays short.
    if state.round == 1 or state.round % 10 == 0:
        text = f"round {state.round}/{NUM_ROUNDS}: {describe(result['global'])}"
        if HOLDOUT:
            text += f" || held-out {HOLDOUT}: {describe(result['holdout'])}"
        log(text)

    if state.round < NUM_ROUNDS:
        start_round(state.round + 1)
    else:
        save_json("metrics.json", state.history)
        save_json("model_final.json", {
            "round": state.round, "model_type": FL_MODEL,
            "preprocessing": state.scaling, "weights": state.weights, "model": state.forest,
        })
        log(f"finished, results saved in {RESULTS_FOLDER}")
        state.phase = "finished"


def calculate_global_metrics(metrics):
    """Join the metrics of the training hospitals into one result.

    F1, precision and sensitivity are calculated from the summed confusion matrix.
    Accuracy, loss and AUC are averages, where hospitals with more patients count
    more. For AUC such an average is only an approximation.
    """
    patients = sum(m["num_samples"] for m in metrics)
    tp = sum(m["tp"] for m in metrics)
    fp = sum(m["fp"] for m in metrics)
    fn = sum(m["fn"] for m in metrics)

    result = {
        "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "precision": tp / (tp + fp) if tp else 0.0,
        "sensitivity": tp / (tp + fn) if tp else 0.0,
    }
    for name in ["accuracy", "loss", "auc"]:
        if any(m[name] is None for m in metrics):
            result[name] = None  # AUC is unknown in one of the hospitals
        else:
            result[name] = sum(m[name] * m["num_samples"] for m in metrics) / patients
    return result


# ---------- help ----------


def check_hospital(client_id, allowed):
    """Reject a message from a hospital that should not send it."""
    if client_id not in allowed:
        raise HTTPException(409, f"{client_id} cannot send this message")


def check_phase(phase, round_number=None):
    """Reject a message that came in a wrong phase or round."""
    if state.phase != phase:
        raise HTTPException(409, f"the server is in phase {state.phase}, not {phase}")
    if round_number is not None and round_number != state.round:
        raise HTTPException(409, f"the current round is {state.round}, not {round_number}")


def check_settings():
    """Stop at the start when the settings make no sense."""
    if FL_MODEL not in ["rf", "logreg", "mlp"]:
        raise ValueError(f"FL_MODEL={FL_MODEL}, allowed: rf, logreg, mlp")
    if HOLDOUT and HOLDOUT not in HOSPITALS:
        raise ValueError(f"HOLDOUT={HOLDOUT}, allowed: {HOSPITALS}")
    if FOLD not in ["", "0", "1", "2", "3", "4"]:
        raise ValueError(f"FOLD={FOLD}, allowed: 0, 1, 2, 3, 4")
    if HOLDOUT and FOLD:
        raise ValueError("Use HOLDOUT or FOLD, not both")


def create_results_folder():
    """Every experiment has its own folder, so the results are never overwritten."""
    names = {
        "rf": "merged-rf",
        "logreg": f"fedavg-logreg_r{ROUNDS}_e{LOCAL_EPOCHS}_lr{LEARNING_RATE}",
        "mlp": f"fedavg-mlp_r{ROUNDS}_e{LOCAL_EPOCHS}",
    }
    name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_" + names[FL_MODEL]
    if HOLDOUT:
        name += f"_holdout-{HOLDOUT}"
    if FOLD:
        name += f"_fold{FOLD}of5"
    folder = Path(__file__).parent / "results" / "fl" / name
    folder.mkdir(parents=True)
    return folder


def save_json(file_name, data):
    (RESULTS_FOLDER / file_name).write_text(json.dumps(data, indent=2), encoding="utf-8")


def describe(metrics):
    auc = "-" if metrics["auc"] is None else f"{metrics['auc']:.3f}"
    return (f"accuracy {metrics['accuracy']:.3f} | AUC {auc} | F1 {metrics['f1']:.3f} | "
            f"sensitivity {metrics['sensitivity']:.3f}")


def log(text):
    print(f"[fl-server] {text}", flush=True)


if __name__ == "__main__":
    check_settings()
    RESULTS_FOLDER = create_results_folder()
    save_json("config.json", {
        "model": FL_MODEL, "num_rounds": NUM_ROUNDS,
        "holdout": HOLDOUT or None, "fold": int(FOLD) if FOLD else None,
    })
    log(f"model {FL_MODEL}, rounds: {NUM_ROUNDS}, waiting for {len(HOSPITALS)} hospitals")
    server = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=8000, log_level="warning"))
    server.run()
