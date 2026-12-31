"""Hospital node: keeps patient records local, serves its own UI and talks to the federation
server by polling (it only sends counts, statistics, model weights and test metrics)."""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import federated
from federated import (
    NeuralNetwork, calculate_statistics, predict_logistic_regression, predict_neural_network,
    scale_data, text_to_forest,
)
from fedlearn import ml
from fedlearn.login import add_login
from fl_hospital import evaluate, train
from prepare_data import split_data

CLIENT_ID = os.environ.get("CLIENT_ID", "hospital-a")
HOSPITAL_NAME = os.environ.get("HOSPITAL_NAME", CLIENT_ID)
SERVER_URL = os.environ.get("SERVER_URL", "http://admin:8000").rstrip("/")
PUBLIC_URL = os.environ.get("PUBLIC_URL", "")
DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
POLL_SECONDS = float(os.environ.get("POLL_SECONDS", "0.1"))
STATIC = Path(__file__).parent / "static"
CSV_PATH = DATA_DIR / "patients.csv"
META_PATH = DATA_DIR / "meta.json"
MODELS_DIR = DATA_DIR / "models"

lock = threading.RLock()
state: dict[str, Any] = {
    "connected": False, "last_sync": None, "activity": "Idle", "last_error": None,
    "current_experiment": None, "current_round": None,
}
activity_log: list[dict[str, Any]] = []
data: dict[str, Any] = {}          # df, X_train, X_test, y_train, y_test, meta
networks: dict[str, NeuralNetwork] = {}  # one for every experiment


def now() -> float:
    return time.time()


def note(text: str) -> None:
    activity_log.append({"ts": now(), "text": text})
    del activity_log[:-300]


# ------------------------------------------------------------------ local data
def load_local() -> None:
    with lock:
        data.clear()
        if not CSV_PATH.exists():
            return
        try:
            df = ml.read_csv_bytes(CSV_PATH.read_bytes())
        except ValueError as err:
            state["last_error"] = f"Stored file is invalid: {err}"
            return
        X, y = ml.clean(df)
        X_train, X_test, y_train, y_test = split_data(X, y)
        meta = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}
        data.update(df=df, X=X, y=y, X_train=X_train, X_test=X_test,
                    y_train=y_train, y_test=y_test, meta=meta)


def data_summary() -> dict[str, Any]:
    if not data:
        return {"has_data": False, "required_columns": ml.REQUIRED_COLUMNS}
    df, y = data["df"], data["y"]
    miss = ml.missing_summary(df)
    healthy = int((y == 0).sum())
    disease = int((y == 1).sum())
    n = len(y)
    preview = json.loads(df.head(5).to_json(orient="records"))
    full_empty = [c for c in ml.FEATURES if miss.get(c, 0) == n]
    return {
        "has_data": True,
        "filename": data["meta"].get("filename", "patients.csv"),
        "uploaded_at": data["meta"].get("uploaded_at"),
        "columns": len(ml.REQUIRED_COLUMNS),
        "columns_present": len(ml.REQUIRED_COLUMNS),
        "rows": n,
        "rejected_rows": df.attrs.get("rejected_rows", 0),
        "healthy": healthy,
        "disease": disease,
        "num_train": int(len(data["y_train"])),
        "num_test": int(len(data["y_test"])),
        "test_healthy": int((data["y_test"] == 0).sum()),
        "missing": miss,
        "missing_total": int(sum(miss.values())),
        "empty_columns": full_empty,
        "preview": preview,
        "required_columns": ml.REQUIRED_COLUMNS,
    }


# ----------------------------------------------------------------- HTTP client
def call(method: str, path: str, body: Optional[dict] = None, timeout: float = 30) -> Any:
    req = urllib.request.Request(SERVER_URL + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out = json.loads(resp.read() or b"null")
    except urllib.error.HTTPError as err:
        detail = err.read().decode(errors="replace")
        try:
            detail = json.loads(detail).get("detail", detail)
        except ValueError:
            pass
        state["connected"] = True
        state["last_sync"] = now()
        raise HTTPException(err.code, detail)
    state["connected"] = True
    state["last_sync"] = now()
    return out


def register() -> None:
    s = data_summary()
    call("POST", "/fl/register", {
        "client_id": CLIENT_ID, "name": HOSPITAL_NAME, "num_train": s.get("num_train", 0),
        "num_test": s.get("num_test", 0), "num_patients": s.get("rows", 0),
        "healthy": s.get("healthy", 0), "disease": s.get("disease", 0),
        "has_data": s["has_data"], "holdout": None, "ui_url": PUBLIC_URL or None,
    })


def progress(task: dict, status: str) -> None:
    state["activity"] = status
    try:
        call("POST", "/fl/progress", {"client_id": CLIENT_ID, "experiment_id": task["experiment_id"],
                                       "round": task["round"], "status": status})
    except Exception:
        pass


# ------------------------------------------------------------------- FL tasks
def do_stats(task: dict) -> None:
    progress(task, "Computing statistics")
    with lock:
        stats = calculate_statistics(data["X_train"], data["y_train"])
    call("POST", "/fl/stats", {"client_id": CLIENT_ID, "experiment_id": task["experiment_id"], "stats": stats})
    note(f"Round 0: sent feature statistics (counts and sums only)")


def do_train(task: dict) -> None:
    exp_id, rnd, mtype = task["experiment_id"], task["round"], task["model_type"]
    progress(task, "Training...")
    with lock:
        X, y = data["X_train"], data["y_train"]
    # Settings from the form replace the constants of federated.py (only in this container).
    federated.LOCAL_EPOCHS = task["local_epochs"]
    federated.LEARNING_RATE = task["learning_rate"]  # logistic regression
    if exp_id not in networks:  # used only by the MLP, remembers Adam between rounds
        networks[exp_id] = NeuralNetwork()
        if mtype == "mlp":
            network = networks[exp_id].network
            network.set_params(learning_rate_init=task["learning_rate"])
            if task["weights"] is not None:
                # This container was restarted during training. One step creates the arrays
                # of the network, then train() replaces their numbers with the common weights.
                network.partial_fit(scale_data(X, task["preprocessing"]), y, classes=[0, 1])
    answer = train(task, X, y, networks[exp_id])
    body = {"client_id": CLIENT_ID, "experiment_id": exp_id, "round": rnd, "num_samples": len(y), **answer}
    progress(task, "Uploading weights")
    call("POST", "/fl/update", body)
    note(f"Round {rnd}: trained {task['local_epochs'] if mtype != 'rf' else 100} "
         f"{'epochs' if mtype != 'rf' else 'trees'} on {len(y)} patients, sent model update")


def do_evaluate(task: dict) -> None:
    with lock:
        X, y = data["X_test"], data["y_test"]
    m = evaluate(task, X, y)
    call("POST", "/fl/metrics", {"client_id": CLIENT_ID, "experiment_id": task["experiment_id"],
                                  "round": task["round"], **m})
    note(f"Round {task['round']}: evaluated global model on {len(y)} test patients "
         f"(accuracy {m['accuracy']:.3f})")


def agent_loop() -> None:
    last_register = 0.0
    last_models = 0.0
    while True:
        try:
            if now() - last_register > 5:
                register()
                last_register = now()
            if now() - last_models > 5:
                sync_models()
                last_models = now()
            task = call("GET", f"/fl/task?client_id={CLIENT_ID}")
            phase = task.get("phase")
            state["current_experiment"] = task.get("experiment_id")
            state["current_round"] = task.get("round")
            if phase in ("stats", "train", "evaluate"):
                if not data:
                    raise RuntimeError("No local data")
                try:
                    {"stats": do_stats, "train": do_train, "evaluate": do_evaluate}[phase](task)
                except HTTPException:
                    raise
                except Exception as err:
                    state["last_error"] = str(err)
                    note(f"Error in round {task.get('round')}: {err}")
                    call("POST", "/fl/error", {"client_id": CLIENT_ID, "experiment_id": task["experiment_id"],
                                               "message": str(err)})
                    time.sleep(3)
                state["activity"] = "Waiting for other hospitals"
                continue
            if phase == "finished":
                networks.pop(task["experiment_id"], None)
                note(f"Experiment finished ({task.get('status')}) after round {task.get('round')}")
                state["current_experiment"] = None
            state["activity"] = "Waiting for other hospitals" if task.get("experiment_id") else "Idle"
        except (urllib.error.URLError, OSError, TimeoutError):
            state["connected"] = False
            state["activity"] = "Federation server unreachable"
            time.sleep(2)
        except Exception as err:
            state["last_error"] = str(err)
            time.sleep(1)
        time.sleep(POLL_SECONDS)


def sync_models() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    published = call("GET", "/fl/models")
    for m in published:
        path = MODELS_DIR / f"{m['experiment_id']}.json"
        if path.exists():
            old = json.loads(path.read_text())
            if old.get("published_at") == m["published_at"]:
                continue
        model = call("GET", f"/fl/models/{m['experiment_id']}", timeout=60)
        model["published_at"] = m["published_at"]
        model["received_at"] = now()
        model["model_label"] = m["model_label"]
        path.write_text(json.dumps(model))
        note(f"Received published model “{m['name']}” (round {m['round']})")


def local_models() -> list[dict[str, Any]]:
    if not MODELS_DIR.exists():
        return []
    out = []
    for p in MODELS_DIR.glob("*.json"):
        try:
            out.append(json.loads(p.read_text()))
        except ValueError:
            continue
    return sorted(out, key=lambda m: -m.get("received_at", 0))


# ------------------------------------------------------------------------- app
app = FastAPI(title=f"{HOSPITAL_NAME} hospital node")
add_login(app)


@app.on_event("startup")
def on_startup() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    load_local()
    threading.Thread(target=agent_loop, daemon=True).start()


@app.get("/api/info")
def api_info():
    return {"client_id": CLIENT_ID, "name": HOSPITAL_NAME, "server_url": SERVER_URL,
            "connected": state["connected"], "last_sync": state["last_sync"], "now": now(),
            "activity": state["activity"], "last_error": state["last_error"],
            "current_experiment": state["current_experiment"], "current_round": state["current_round"],
            "log": activity_log[-30:][::-1]}


@app.get("/api/data")
def api_data():
    with lock:
        return data_summary()


def check_not_busy() -> None:
    """Allow a change of the data only if the server confirms that no experiment is running."""
    try:
        invs = call("GET", f"/fl/invitations?client_id={CLIENT_ID}", timeout=5)
        busy = any(i["status"] in ("running", "paused") and CLIENT_ID in i["active"] for i in invs)
    except Exception:
        raise HTTPException(503, "The server does not answer, so it is not known if an experiment is running. "
                                 "The data cannot be changed until the connection is back")
    if busy:
        raise HTTPException(409, "Data cannot be changed while this hospital takes part in a running experiment")


@app.post("/api/data")
async def api_upload(request: Request):
    raw = await request.body()
    filename = request.headers.get("x-filename", "patients.csv")
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(413, "File too large (max 20 MB)")
    try:
        ml.read_csv_bytes(raw)
    except Exception as err:
        raise HTTPException(400, f"Invalid CSV: {err}")
    await run_in_threadpool(check_not_busy)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CSV_PATH.write_bytes(raw)
    META_PATH.write_text(json.dumps({"filename": filename, "uploaded_at": now()}))
    load_local()
    rejected = data["df"].attrs.get("rejected_rows", 0)
    note(f"Uploaded {filename} ({len(data['y'])} patients, {rejected} rows without a diagnosis rejected)")
    try:
        register()
    except Exception:
        pass
    return data_summary()


@app.delete("/api/data")
def api_delete():
    check_not_busy()
    for p in (CSV_PATH, META_PATH):
        if p.exists():
            p.unlink()
    load_local()
    note("Local data deleted")
    try:
        register()
    except Exception:
        pass
    return data_summary()


@app.get("/api/invitations")
def api_invitations():
    try:
        return call("GET", f"/fl/invitations?client_id={CLIENT_ID}", timeout=5)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(503, "Federation server unreachable")


class RespondIn(BaseModel):
    accept: bool


@app.post("/api/invitations/{exp_id}/respond")
def api_respond(exp_id: str, body: RespondIn):
    if body.accept and not data:
        raise HTTPException(409, "Upload local data before joining")
    out = call("POST", f"/fl/invitations/{exp_id}/respond", {"client_id": CLIENT_ID, "accept": body.accept})
    note(f"{'Accepted' if body.accept else 'Declined'} invitation {exp_id}")
    return out


@app.get("/api/models")
def api_models():
    return [{k: v for k, v in m.items() if k not in ("weights", "model", "preprocessing")}
            for m in local_models()]


def find_model(exp_id: str) -> dict[str, Any]:
    p = MODELS_DIR / f"{exp_id}.json"
    if not p.exists():
        raise HTTPException(404, "Model not found")
    return json.loads(p.read_text())


@app.get("/api/models/{exp_id}/evaluate")
def api_model_eval(exp_id: str):
    if not data:
        raise HTTPException(409, "No local data")
    m = find_model(exp_id)
    with lock:
        return evaluate(m, data["X_test"], data["y_test"])


def predict_patient(model: dict[str, Any], X: pd.DataFrame) -> float:
    """Probability of being sick for one patient."""
    if model["model_type"] == "rf":
        return float(text_to_forest(model["model"]).predict_proba(X)[0, 1])
    predict = predict_logistic_regression if model["model_type"] == "logreg" else predict_neural_network
    return float(predict(np.array(model["weights"]), scale_data(X, model["preprocessing"]))[0])


class PredictIn(BaseModel):
    features: dict[str, Optional[float]]


@app.post("/api/models/{exp_id}/predict")
def api_predict(exp_id: str, body: PredictIn):
    m = find_model(exp_id)
    patient = {name: body.features.get(name) for name in ml.FEATURES}
    X, _ = ml.clean(pd.DataFrame([{**patient, ml.LABEL: 0}]))  # the label is not used
    p = predict_patient(m, X)
    return {"probability": p, "prediction": int(p >= 0.5)}


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
