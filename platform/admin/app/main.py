"""Federation admin / FL server.

Hospitals never expose patient records: they poll this server (GET /fl/task) and send back
aggregated statistics, model weights and test metrics only.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from federated import (
    average_weights, forest_to_text, merge_forests, merge_statistics, text_to_forest,
)
from fedlearn import ml
from fedlearn.login import add_login
from fl_server import calculate_global_metrics

RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", "/results"))
STATE_FILE = RESULTS_DIR / "state.json"
OFFLINE_AFTER = float(os.environ.get("OFFLINE_AFTER_SECONDS", "10"))
STATIC = Path(__file__).parent / "static"

lock = threading.RLock()
hospitals: dict[str, dict[str, Any]] = {}
experiments: dict[str, dict[str, Any]] = {}
events: list[dict[str, Any]] = []

ACTIVE_PHASES = ("stats", "train", "evaluate")
LIVE_STATUSES = ("running", "paused")


# ------------------------------------------------------------------ helpers
def now() -> float:
    return time.time()


def log(text: str, exp_id: Optional[str] = None, actor: str = "system") -> None:
    events.append({"ts": now(), "experiment_id": exp_id, "text": text, "actor": actor})
    del events[:-2000]


def hname(cid: str) -> str:
    return hospitals.get(cid, {}).get("name", cid)


def save_state() -> None:
    try:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps({"hospitals": hospitals, "experiments": experiments, "events": events}))
        tmp.replace(STATE_FILE)
    except OSError as e:  # never break the federation because of disk problems
        print("state save failed:", e)


def load_state() -> None:
    if not STATE_FILE.exists():
        return
    try:
        data = json.loads(STATE_FILE.read_text())
    except (OSError, ValueError):
        return
    hospitals.update(data.get("hospitals", {}))
    events.extend(data.get("events", []))
    for e in data.get("experiments", {}).values():
        if e["status"] in LIVE_STATUSES:  # server state is in memory: a restart interrupts the run
            e["status"] = "stopped"
            e["phase"] = "finished"
            e["error"] = "Interrupted by server restart"
            e["finished_at"] = now()
        experiments[e["id"]] = e


def exp_dir(e: dict[str, Any]) -> Path:
    d = RESULTS_DIR / "fl" / e["dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_json(path: Path, obj: Any) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, indent=1))
    except OSError as err:
        print("write failed:", path, err)


def live_experiment_for(cid: str) -> Optional[dict[str, Any]]:
    for e in experiments.values():
        if e["status"] in LIVE_STATUSES and cid in e["active"]:
            return e
    return None


def current_model(e: dict[str, Any]) -> dict[str, Any]:
    """The same fields as in model_task() in fl_server.py."""
    return {"model_type": e["model_type"], "preprocessing": e["preprocessing"],
            "weights": e["global_weights"], "model": e["global_forest"]}


# ------------------------------------------------------------- state machine
def start_phase(e: dict[str, Any], phase: str, rnd: int) -> None:
    e["phase"] = phase
    e["round"] = rnd
    e["phase_started"] = now()
    e["phase_done"] = {}
    e["timed_out"] = []
    for cid in e["active"]:
        e["client_status"][cid] = "Waiting for task"


def begin_training(e: dict[str, Any]) -> None:
    e["status"] = "running"
    e["started_at"] = now()
    write_json(exp_dir(e) / "config.json", public_config(e))
    if e["model_type"] in ("logreg", "mlp"):
        start_phase(e, "stats", 0)
        log("Round 0 started · collecting feature statistics", e["id"])
    else:
        start_phase(e, "train", 1)
        log("Round 1 started · hospitals train local forests", e["id"])


def finish(e: dict[str, Any], status: str, reason: str) -> None:
    e["status"] = status
    e["phase"] = "finished"
    e["finished_at"] = now()
    for cid in e["active"]:
        e["client_status"][cid] = "Finished"
    if e["latest"]:  # the model of the last evaluated round, the same as in the experiments
        write_json(exp_dir(e) / "model_final.json", {"round": e["latest"]["round"], **e["latest"]["model"]})
    log(f"Experiment {status}: {reason}", e["id"])


def advance(e: dict[str, Any]) -> None:
    done = e["phase_done"]
    cids = sorted(done)  # always the same order of hospitals
    phase, rnd = e["phase"], e["round"]
    try:
        if phase == "stats":
            e["preprocessing"] = merge_statistics([done[c] for c in cids])
            write_json(exp_dir(e) / "preprocessing.json", e["preprocessing"])
            log(f"Round 0 aggregated · global mean/std from {len(cids)} hospitals", e["id"])
            start_phase(e, "train", 1)
            log("Round 1 started · global model v1 published", e["id"])
            return

        if phase == "train":
            if e["model_type"] == "rf":
                forests = [text_to_forest(done[c]["model"]) for c in cids]
                e["global_forest"] = forest_to_text(merge_forests(forests))
                log(f"Round {rnd} aggregated (forests merged: {len(cids)} × 100 trees)", e["id"])
            else:
                e["global_weights"] = average_weights([done[c]["weights"] for c in cids],
                                                      [done[c]["num_samples"] for c in cids]).tolist()
                write_json(exp_dir(e) / "rounds" / f"round_{rnd:03d}.json",
                           {"round": rnd, "weights": e["global_weights"], "clients": cids})
                log(f"Round {rnd} aggregated (FedAvg, {len(cids)} hospitals)", e["id"])
            start_phase(e, "evaluate", rnd)
            return

        if phase == "evaluate":
            per_client = [{"client_id": c, "name": hname(c), **done[c]} for c in cids]
            g = calculate_global_metrics(per_client)
            for name in ("tn", "fp", "fn", "tp", "num_samples"):  # sums, shown in the panel
                g[name] = sum(m[name] for m in per_client)
            e["history"].append({"round": rnd, "global": g, "per_client": per_client})
            write_json(exp_dir(e) / "metrics.json", e["history"])
            acc, auc = g["accuracy"], g["auc"]
            # Always the newest model. Choosing the best round would mean choosing on the test patients.
            e["latest"] = {"round": rnd, "accuracy": acc, "auc": auc, "loss": g["loss"],
                           "model": current_model(e)}
            if acc > e["best_accuracy"]:  # used only for early stopping
                e["best_accuracy"] = acc
                e["no_improve"] = 0
            else:
                e["no_improve"] += 1
            log(f"Round {rnd} evaluated · accuracy {acc:.3f}" + (f" · AUC {auc:.2f}" if auc is not None else ""), e["id"])
            if rnd >= e["num_rounds"]:
                finish(e, "finished", f"all {e['num_rounds']} rounds completed")
            elif e["patience"] and e["no_improve"] >= e["patience"]:
                finish(e, "finished", f"early stopping after {e['patience']} rounds without improvement")
            else:
                e["phase"] = "between"
                e["next_at"] = now() + e["round_delay"]
                for cid in e["active"]:
                    e["client_status"][cid] = "Idle"
                if e.get("step_once"):
                    e["step_once"] = False
                    e["status"] = "paused"
                    log(f"Paused after round {rnd}", e["id"])
            return
    except Exception as err:  # aggregation errors end the experiment visibly
        e["error"] = str(err)
        finish(e, "failed", str(err))


def tick() -> None:
    with lock:
        changed = False
        for e in experiments.values():
            if e["status"] == "inviting":
                answered = all(v != "pending" for v in e["invitations"].values())
                accepted = [c for c, v in e["invitations"].items() if v == "accepted"]
                if answered and e["auto_start"] and len(accepted) >= e["min_clients"] and not any_live():
                    e["active"] = accepted
                    log("All invitations answered · experiment started automatically", e["id"])
                    begin_training(e)
                    changed = True
                continue
            if e["status"] not in LIVE_STATUSES:
                continue
            if e["phase"] in ACTIVE_PHASES:
                waiting = [c for c in e["active"] if c not in e["phase_done"] and c not in e["timed_out"]]
                elapsed = now() - e["phase_started"]
                if not waiting:
                    advance(e); changed = True
                elif elapsed > e["round_timeout"] and len(e["phase_done"]) >= e["min_clients"]:
                    for c in waiting:
                        e["timed_out"].append(c)
                        e["client_status"][c] = "Timed out"
                    log(f"Round {e['round']} timeout · continuing without " + ", ".join(hname(c) for c in waiting), e["id"])
                    advance(e); changed = True
            elif e["phase"] == "between" and e["status"] == "running" and now() >= e.get("next_at", 0):
                start_phase(e, "train", e["round"] + 1)
                log(f"Round {e['round']} started · global model v{e['round']} published", e["id"])
                changed = True
        if changed:
            save_state()


def any_live() -> bool:
    return any(e["status"] in LIVE_STATUSES for e in experiments.values())


def ticker() -> None:
    while True:
        try:
            tick()
        except Exception as err:
            print("tick error:", err)
        time.sleep(0.1)


# --------------------------------------------------------------- serializers
def public_config(e: dict[str, Any]) -> dict[str, Any]:
    keys = ["id", "name", "model_type", "num_rounds", "local_epochs", "learning_rate", "patience",
            "min_clients", "round_timeout", "round_delay", "participants", "auto_start", "created_at"]
    return {k: e[k] for k in keys}


def summary(e: dict[str, Any], full: bool = False) -> dict[str, Any]:
    last = e["history"][-1]["global"] if e["history"] else None
    latest = e["latest"]
    s = {
        **public_config(e),
        "status": e["status"], "phase": e["phase"], "round": e["round"],
        "invitations": e["invitations"], "active": e["active"],
        "started_at": e.get("started_at"), "finished_at": e.get("finished_at"),
        "error": e.get("error"), "published": e.get("published", False),
        "published_at": e.get("published_at"),
        "last_metrics": last,
        "latest": {k: v for k, v in latest.items() if k != "model"} if latest else None,
        "model_label": ml.MODEL_TYPES[e["model_type"]],
    }
    if full:
        t = now()
        s["history"] = [{"round": h["round"], "global": h["global"],
                         "per_client": h["per_client"]} for h in e["history"]]
        s["phase_done"] = list(e["phase_done"].keys())
        s["timed_out"] = e["timed_out"]
        s["round_timeout_left"] = (max(0.0, e["round_timeout"] - (t - e["phase_started"]))
                                   if e["phase"] in ACTIVE_PHASES and e["status"] in LIVE_STATUSES else None)
        s["next_round_in"] = (max(0.0, e.get("next_at", 0) - t)
                              if e["phase"] == "between" and e["status"] == "running" else None)
        s["participants_detail"] = [{
            "client_id": c,
            "name": hname(c),
            "num_patients": hospitals.get(c, {}).get("num_patients", 0),
            "num_train": hospitals.get(c, {}).get("num_train", 0),
            "healthy": hospitals.get(c, {}).get("healthy", 0),
            "invitation": e["invitations"].get(c),
            "status": e["client_status"].get(c, "—"),
            "last_seen": hospitals.get(c, {}).get("last_seen"),
            "online": is_online(c),
        } for c in e["participants"]]
        s["events"] = [ev for ev in events if ev["experiment_id"] == e["id"]][-50:]
    return s


def is_online(cid: str) -> bool:
    return now() - hospitals.get(cid, {}).get("last_seen", 0) < OFFLINE_AFTER


def get_exp(exp_id: str) -> dict[str, Any]:
    e = experiments.get(exp_id)
    if not e:
        raise HTTPException(404, "Experiment not found")
    return e


# ------------------------------------------------------------------- app
app = FastAPI(title="Federation admin")
add_login(app, open_paths=("/fl/",))  # the hospitals use /fl/ without a password


@app.on_event("startup")
def on_startup() -> None:
    load_state()
    threading.Thread(target=ticker, daemon=True).start()


# ---- hospital-facing API (the FL contract) ----
class RegisterIn(BaseModel):
    client_id: str
    name: str = ""
    num_train: int = 0
    num_test: int = 0
    num_patients: int = 0
    healthy: int = 0
    disease: int = 0
    has_data: bool = False
    holdout: Optional[str] = None
    ui_url: Optional[str] = None


@app.post("/fl/register")
def fl_register(body: RegisterIn):
    with lock:
        new = body.client_id not in hospitals
        h = hospitals.setdefault(body.client_id, {"registered_at": now()})
        prev_has = h.get("has_data")
        h.update(body.model_dump())
        h["name"] = body.name or body.client_id
        h["last_seen"] = now()
        if new:
            log(f"{h['name']} joined the federation", actor=body.client_id)
        elif prev_has != body.has_data:
            log(f"{h['name']} {'uploaded local data' if body.has_data else 'deleted local data'} "
                f"({body.num_patients} patients)", actor=body.client_id)
        save_state() if new or prev_has != body.has_data else None
    return {"ok": True}


@app.get("/fl/task")
def fl_task(client_id: str):
    with lock:
        if client_id in hospitals:
            hospitals[client_id]["last_seen"] = now()
        e = live_experiment_for(client_id)
        if e is None:
            # tell a participant once that its experiment ended
            for x in experiments.values():
                if (x["status"] in ("finished", "stopped", "failed") and client_id in x["active"]
                        and client_id not in x.setdefault("notified", [])):
                    x["notified"].append(client_id)
                    return {"phase": "finished", "experiment_id": x["id"], "round": x["round"],
                            "status": x["status"]}
            return {"phase": "wait"}
        base = {"experiment_id": e["id"], "round": e["round"], "model_type": e["model_type"]}
        if e["phase"] not in ACTIVE_PHASES or client_id in e["phase_done"] or client_id in e["timed_out"]:
            return {"phase": "wait", **base}
        if e["phase"] == "stats":
            e["client_status"][client_id] = "Computing statistics"
            return {"phase": "stats", **base}
        if e["phase"] == "train":
            e["client_status"][client_id] = "Downloading model"
        else:
            e["client_status"][client_id] = "Evaluating"
        return {"phase": e["phase"], **base, "local_epochs": e["local_epochs"],
                "learning_rate": e["learning_rate"], **current_model(e)}


class ProgressIn(BaseModel):
    client_id: str
    experiment_id: str
    round: int
    status: str


@app.post("/fl/progress")
def fl_progress(body: ProgressIn):
    with lock:
        e = experiments.get(body.experiment_id)
        if e and e["round"] == body.round and body.client_id not in e["phase_done"]:
            e["client_status"][body.client_id] = body.status
    return {"ok": True}


def accept_submission(e: dict[str, Any], cid: str, phase: str, rnd: int) -> bool:
    return (e["status"] in LIVE_STATUSES and e["phase"] == phase and e["round"] == rnd
            and cid in e["active"] and cid not in e["phase_done"] and cid not in e["timed_out"])


class StatsIn(BaseModel):
    client_id: str
    experiment_id: str
    stats: dict[str, Any]


@app.post("/fl/stats")
def fl_stats(body: StatsIn):
    with lock:
        e = get_exp(body.experiment_id)
        if not accept_submission(e, body.client_id, "stats", 0):
            return {"ok": False, "ignored": True}
        e["phase_done"][body.client_id] = body.stats
        e["client_status"][body.client_id] = "Statistics received"
    return {"ok": True}


class UpdateIn(BaseModel):
    client_id: str
    experiment_id: str
    round: int
    num_samples: int
    weights: Optional[list[float]] = None
    model: Optional[str] = None


@app.post("/fl/update")
def fl_update(body: UpdateIn):
    with lock:
        e = get_exp(body.experiment_id)
        if not accept_submission(e, body.client_id, "train", body.round):
            return {"ok": False, "ignored": True}
        e["phase_done"][body.client_id] = {"num_samples": body.num_samples,
                                           "weights": body.weights, "model": body.model}
        e["client_status"][body.client_id] = "Weights received"
    return {"ok": True}


class MetricsIn(BaseModel):
    client_id: str
    experiment_id: str
    round: int
    accuracy: float
    auc: Optional[float] = None
    loss: Optional[float] = None
    f1: float
    precision: float
    sensitivity: float
    tn: int
    fp: int
    fn: int
    tp: int
    num_samples: int


@app.post("/fl/metrics")
def fl_metrics(body: MetricsIn):
    with lock:
        e = get_exp(body.experiment_id)
        if not accept_submission(e, body.client_id, "evaluate", body.round):
            return {"ok": False, "ignored": True}
        m = body.model_dump(exclude={"client_id", "experiment_id", "round"})
        e["phase_done"][body.client_id] = m
        e["client_status"][body.client_id] = "Metrics received"
    return {"ok": True}


class ErrorIn(BaseModel):
    client_id: str
    experiment_id: str
    message: str


@app.post("/fl/error")
def fl_error(body: ErrorIn):
    with lock:
        e = experiments.get(body.experiment_id)
        if e:
            e["client_status"][body.client_id] = "Error"
            log(f"{hname(body.client_id)} reported an error: {body.message}", e["id"], body.client_id)
    return {"ok": True}


@app.get("/fl/status")
def fl_status():
    with lock:
        live = next((e for e in experiments.values() if e["status"] in LIVE_STATUSES), None)
        if not live:
            return {"model": None, "phase": "idle", "round": 0, "num_rounds": 0,
                    "clients": list(hospitals), "holdout": None, "last_metrics": None}
        return {"model": live["model_type"], "phase": live["phase"], "round": live["round"],
                "num_rounds": live["num_rounds"], "clients": live["active"], "holdout": None,
                "last_metrics": live["history"][-1]["global"] if live["history"] else None}


@app.get("/fl/invitations")
def fl_invitations(client_id: str):
    with lock:
        out = []
        for e in sorted(experiments.values(), key=lambda x: -x["created_at"]):
            if client_id not in e["participants"]:
                continue
            mine = [x for x in e["history"]]
            out.append({
                **summary(e),
                "my_invitation": e["invitations"].get(client_id),
                "my_status": e["client_status"].get(client_id),
                "participant_names": [hname(c) for c in e["participants"]],
                "my_history": [{"round": h["round"], "global": h["global"],
                                "mine": next((p for p in h["per_client"] if p["client_id"] == client_id), None)}
                               for h in mine],
            })
        return out


class RespondIn(BaseModel):
    client_id: str
    accept: bool


@app.post("/fl/invitations/{exp_id}/respond")
def fl_respond(exp_id: str, body: RespondIn):
    with lock:
        e = get_exp(exp_id)
        if e["status"] != "inviting":
            raise HTTPException(409, "This experiment is no longer accepting answers")
        if body.client_id not in e["invitations"]:
            raise HTTPException(403, "This hospital was not invited")
        if body.accept and not hospitals.get(body.client_id, {}).get("has_data"):
            raise HTTPException(409, "Upload local data before joining")
        e["invitations"][body.client_id] = "accepted" if body.accept else "declined"
        e["client_status"][body.client_id] = "Accepted" if body.accept else "Declined"
        log(f"{hname(body.client_id)} {'accepted' if body.accept else 'declined'} the invitation",
            exp_id, body.client_id)
        save_state()
    return {"ok": True}


@app.get("/fl/models")
def fl_models():
    with lock:
        return [{"experiment_id": e["id"], "name": e["name"], "model_type": e["model_type"],
                 "model_label": ml.MODEL_TYPES[e["model_type"]], "round": e["latest"]["round"],
                 "accuracy": e["latest"]["accuracy"], "auc": e["latest"]["auc"],
                 "published_at": e.get("published_at")}
                for e in experiments.values() if e.get("published") and e["latest"]]


@app.get("/fl/models/{exp_id}")
def fl_model(exp_id: str):
    with lock:
        e = get_exp(exp_id)
        if not e.get("published") or not e["latest"]:
            raise HTTPException(404, "Model not published")
        return {"experiment_id": e["id"], "name": e["name"], "round": e["latest"]["round"],
                "accuracy": e["latest"]["accuracy"], "auc": e["latest"]["auc"], **e["latest"]["model"]}


# ---- admin UI API ----
@app.get("/api/overview")
def api_overview():
    with lock:
        hs = list(hospitals.values())
        return {
            "hospitals": len(hs),
            "online": sum(1 for c in hospitals if is_online(c)),
            "with_data": sum(1 for h in hs if h.get("has_data")),
            "patients": sum(h.get("num_patients", 0) for h in hs if h.get("has_data")),
            "experiments": len(experiments),
            "live": next((summary(e) for e in experiments.values() if e["status"] in LIVE_STATUSES), None),
            "inviting": [summary(e) for e in experiments.values() if e["status"] == "inviting"],
            "recent": [summary(e) for e in sorted(experiments.values(), key=lambda x: -x["created_at"])[:5]],
            "published": sum(1 for e in experiments.values() if e.get("published")),
        }


@app.get("/api/hospitals")
def api_hospitals():
    with lock:
        out = []
        for cid, h in sorted(hospitals.items()):
            live = live_experiment_for(cid)
            out.append({"client_id": cid, **{k: v for k, v in h.items()}, "online": is_online(cid),
                        "experiment": live["name"] if live else None,
                        "status": live["client_status"].get(cid) if live else None})
        return out


@app.get("/api/experiments")
def api_experiments():
    with lock:
        return [summary(e) for e in sorted(experiments.values(), key=lambda x: -x["created_at"])]


class ExperimentIn(BaseModel):
    name: str = "Heart disease"
    model_type: str = "mlp"
    num_rounds: int = 100
    local_epochs: int = 10
    learning_rate: float
    patience: int = 0
    min_clients: int = 3
    round_timeout: float = 60
    round_delay: float = 0.5  # only slows the simulation down, does not change the results
    participants: list[str]
    auto_start: bool = True


@app.post("/api/experiments")
def api_create(body: ExperimentIn):
    if body.model_type not in ml.MODEL_TYPES:
        raise HTTPException(400, "Unknown model type")
    if body.model_type != "rf" and body.learning_rate <= 0:
        raise HTTPException(400, "Learning rate must be greater than 0")
    if not body.participants:
        raise HTTPException(400, "Select at least one hospital")
    with lock:
        unknown = [p for p in body.participants if p not in hospitals]
        if unknown:
            raise HTTPException(400, f"Unknown hospitals: {', '.join(unknown)}")
        eid = uuid.uuid4().hex[:8]
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        e = {
            **body.model_dump(),
            "num_rounds": 1 if body.model_type == "rf" else max(1, body.num_rounds),
            "local_epochs": max(1, body.local_epochs),
            "min_clients": max(1, min(body.min_clients, len(body.participants))),
            "patience": max(0, body.patience),
            "id": eid, "dir": f"{stamp}_{body.model_type}_{eid}",
            "created_at": now(), "status": "inviting", "phase": "waiting", "round": 0,
            "invitations": {c: "pending" for c in body.participants},
            "client_status": {c: "Invited" for c in body.participants},
            "active": [], "phase_done": {}, "timed_out": [], "phase_started": now(),
            "history": [], "latest": None, "best_accuracy": -1.0, "no_improve": 0,
            "preprocessing": None, "global_weights": None, "global_forest": None,
            "published": False, "step_once": False,
        }
        experiments[eid] = e
        log(f"Experiment “{e['name']}” created · invitations sent to "
            + ", ".join(hname(c) for c in body.participants), eid, "admin")
        save_state()
        return summary(e)


@app.get("/api/experiments/{exp_id}")
def api_experiment(exp_id: str):
    with lock:
        return summary(get_exp(exp_id), full=True)


@app.post("/api/experiments/{exp_id}/{action}")
def api_action(exp_id: str, action: str):
    with lock:
        e = get_exp(exp_id)
        if action == "start":
            if e["status"] != "inviting":
                raise HTTPException(409, "Experiment already started")
            if any_live():
                raise HTTPException(409, "Another experiment is running. Stop it first.")
            accepted = [c for c, v in e["invitations"].items() if v == "accepted"]
            if len(accepted) < e["min_clients"]:
                raise HTTPException(409, f"Need at least {e['min_clients']} accepted hospitals "
                                         f"(have {len(accepted)})")
            for c, v in e["invitations"].items():
                if v == "pending":
                    e["invitations"][c] = "expired"
                    e["client_status"][c] = "Not joined"
            e["active"] = accepted
            log("Experiment started by admin", exp_id, "admin")
            begin_training(e)
        elif action == "pause":
            if e["status"] != "running":
                raise HTTPException(409, "Experiment is not running")
            e["status"] = "paused"
            log("Experiment paused by admin (current round will finish)", exp_id, "admin")
        elif action == "resume":
            if e["status"] != "paused":
                raise HTTPException(409, "Experiment is not paused")
            e["status"] = "running"
            e["step_once"] = False
            log("Experiment resumed by admin", exp_id, "admin")
        elif action == "next":
            if e["status"] not in LIVE_STATUSES:
                raise HTTPException(409, "Experiment is not active")
            if e["phase"] != "between":
                raise HTTPException(409, "A round is already in progress")
            if e["status"] == "paused":
                e["status"] = "running"
                e["step_once"] = True
            e["next_at"] = 0
            log(f"Next round requested by admin", exp_id, "admin")
        elif action == "stop":
            if e["status"] == "inviting":
                e["status"] = "stopped"
                e["phase"] = "finished"
                e["finished_at"] = now()
                log("Experiment cancelled by admin", exp_id, "admin")
            elif e["status"] in LIVE_STATUSES:
                finish(e, "stopped", "stopped by admin")
            else:
                raise HTTPException(409, "Experiment already finished")
        elif action == "publish":
            if not e["latest"]:
                raise HTTPException(409, "No evaluated model yet")
            e["published"] = True
            e["published_at"] = now()
            b = e["latest"]
            log(f"Model from round {b['round']} (accuracy {b['accuracy']:.3f}) published to hospitals",
                exp_id, "admin")
        elif action == "unpublish":
            e["published"] = False
            log("Model withdrawn from hospitals", exp_id, "admin")
        else:
            raise HTTPException(404, "Unknown action")
        save_state()
        return summary(e, full=True)


@app.get("/api/events")
def api_events(limit: int = 300):
    with lock:
        names = {e["id"]: e["name"] for e in experiments.values()}
        return [{**ev, "experiment": names.get(ev["experiment_id"]),
                 "actor_name": hname(ev["actor"]) if ev["actor"] not in ("admin", "system") else ev["actor"]}
                for ev in events[-limit:]][::-1]


@app.get("/api/models")
def api_models():
    with lock:
        return [{**summary(e)} for e in sorted(experiments.values(), key=lambda x: -x["created_at"])
                if e["latest"]]


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
