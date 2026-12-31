"""System tests T1-T17 of the platform (Table "Test scenarios of the platform" in the thesis).

Run it from the main folder of the repository:   python tests/run_tests.py
Selected tests only:                             python tests/run_tests.py T8 T14

The script starts its own copy of the platform in Docker (other ports, passwords and volumes),
so it does not change the data of the normal platform. At the end this copy is removed.
Only Python and Docker are needed, no additional libraries.
"""
import base64
import json
import os
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROJECT = "fedlearn-tests"
PORT = 18000  # administrator, the hospitals use the next four ports
TOLERANCE = 1e-12  # T14: the biggest accepted difference between two metrics

HOSPITALS = ["hospital-a", "hospital-b", "hospital-c", "hospital-d"]
ADMIN_URL = f"http://127.0.0.1:{PORT}"
URLS = {h: f"http://127.0.0.1:{PORT + i}" for i, h in enumerate(HOSPITALS, 1)}
CSV = {h: (ROOT / "platform" / "csv" / f"{h}.csv").read_bytes() for h in HOSPITALS}
PASSWORDS = {name: secrets.token_hex(8) for name in ["admin", *HOSPITALS]}

results = []  # (test, passed, details)


# ---------- help ----------


def check(test, passed, details):
    results.append((test, bool(passed), details))
    print(f"{'OK  ' if passed else 'FAIL'} {test:<4} {details}", flush=True)


def request(url, method="GET", body=None, raw=None, user=None, password=None):
    """Send one request and return (status code, answer)."""
    data = raw if raw is not None else json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"}
    if user:
        token = base64.b64encode(f"{user}:{password or PASSWORDS[user]}".encode()).decode()
        headers["Authorization"] = f"Basic {token}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, headers, method=method), timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as err:
        text = err.read().decode()
        try:
            text = json.loads(text)["detail"]
        except (ValueError, KeyError):
            pass
        return err.code, text


def admin(path, body=None):
    return request(ADMIN_URL + path, "GET" if body is None else "POST", body, user="admin")


def hospital(name, path, method="GET", body=None, raw=None):
    return request(URLS[name] + path, method, body, raw, user=name)


def upload(name, raw):
    return hospital(name, "/api/data", "POST", raw=raw)


def create(**settings):
    """Create an experiment and return its id."""
    body = {"name": "test", "model_type": "logreg", "learning_rate": 0.5, "num_rounds": 3,
            "local_epochs": 10, "round_delay": 0, "participants": HOSPITALS, **settings}
    status, answer = admin("/api/experiments", body)
    assert status == 200, answer
    return answer["id"]


def respond(exp, name, accept=True):
    return hospital(name, f"/api/invitations/{exp}/respond", "POST", {"accept": accept})


def experiment(exp):
    return admin(f"/api/experiments/{exp}")[1]


def action(exp, name):
    return admin(f"/api/experiments/{exp}/{name}", {})


def wait(exp, condition, what, limit=300):
    """Wait until the experiment meets the condition."""
    start = time.time()
    while True:
        e = experiment(exp)
        if condition(e):
            return e
        if time.time() - start > limit:
            raise RuntimeError(f"waiting too long for: {what} (round {e['round']}, {e['phase']}, {e['status']})")
        time.sleep(0.1)


def wait_for_end(exp):
    return wait(exp, lambda e: e["status"] not in ("inviting", "running", "paused"), "the end of the training")


def hospitals_in_rounds(e):
    return [len(r["per_client"]) for r in e["history"]]


# ---------- a hospital which is only a script and answers when the test wants it ----------


def fake(path, body):
    return request(f"{ADMIN_URL}/fl/{path}", "POST", {"client_id": "fake", **body})


def create_with_fake(**settings):
    fake("register", {"name": "Fake", "has_data": True, "num_train": 10})
    exp = create(participants=[*HOSPITALS, "fake"], **settings)
    for h in HOSPITALS:
        respond(exp, h)
    fake(f"invitations/{exp}/respond", {"accept": True})
    return exp


# ---------- tests ----------


def test_data():
    exp = create()
    status, _ = respond(exp, "hospital-a")
    check("T1", status == 409, f"hospital without data accepts an invitation: {status}")
    action(exp, "stop")

    without_columns = b"\n".join(line.rsplit(b",", 2)[0] for line in CSV["hospital-a"].splitlines())
    status, text = upload("hospital-a", without_columns)
    check("T2", status == 400 and "Missing required columns" in text, f"CSV without two columns: {status}, {text}")

    header, *rows = CSV["hospital-b"].splitlines()
    one_class = b"\n".join([header] + [row for row in rows if row.endswith(b",1")])
    status, text = upload("hospital-a", one_class)
    check("T3", status == 400 and "at least 4" in text, f"CSV with one class: {status}, {text}")


def upload_all():
    for h in HOSPITALS:
        status, answer = upload(h, CSV[h])
        assert status == 200, answer
    while sum(h["has_data"] for h in admin("/api/hospitals")[1] if h["client_id"] in HOSPITALS) < 4:
        time.sleep(0.3)


def test_start():
    exp = create(min_clients=3)
    for h in HOSPITALS[:3]:
        respond(exp, h)
    time.sleep(1.5)
    before = experiment(exp)["status"]
    respond(exp, "hospital-d", accept=False)
    e = wait_for_end(exp)
    check("T4", before == "inviting" and e["status"] == "finished" and hospitals_in_rounds(e) == [3, 3, 3],
          f"before the last answer: {before}, after it: {e['status']}, hospitals in rounds {hospitals_in_rounds(e)}")

    exp = create(min_clients=3)
    for h in HOSPITALS[:2]:
        respond(exp, h)
    status, text = action(exp, "start")
    check("T5", status == 409, f"manual start with 2 hospitals, minimum 3: {status}, {text}")

    respond(exp, "hospital-c")
    status, _ = action(exp, "start")
    e = wait_for_end(exp)
    invitation = e["invitations"]["hospital-d"]
    check("T6", status == 200 and e["status"] == "finished" and invitation == "expired",
          f"manual start with 3 hospitals: {status}, {e['status']}, the fourth invitation: {invitation}")


def test_answers():
    e = wait_for_end(create_with_fake(min_clients=4, round_timeout=3))
    check("T7", e["status"] == "finished" and hospitals_in_rounds(e) == [4, 4, 4],
          f"one of 5 never answers, minimum 4: {e['status']}, hospitals in rounds {hospitals_in_rounds(e)}")

    exp = create_with_fake(min_clients=5, round_timeout=2)
    time.sleep(8)
    e = experiment(exp)
    action(exp, "stop")
    stopped = experiment(exp)["status"]
    check("T9", e["status"] == "running" and e["round"] == 0 and not e["history"] and stopped == "stopped",
          f"4 answers, minimum 5, 8 s with the limit of 2 s: {e['status']}, round {e['round']}, then {stopped}")

    exp = create_with_fake(min_clients=4, round_timeout=5)
    wait(exp, lambda e: e["round"] == 2 and e["phase"] == "train", "round 2")

    def update(round_number, value):
        return fake("update", {"experiment_id": exp, "round": round_number, "num_samples": 10,
                               "weights": [value] * 14})[1]

    answer = update(1, 9.0)
    check("T10", answer.get("ignored") is True, f"update from round 1 sent in round 2: {answer}")

    answers = []
    threads = [threading.Thread(target=lambda: answers.append(update(2, 0.0))) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    accepted = sum(a == {"ok": True} for a in answers)
    ignored = sum(a.get("ignored", False) for a in answers)
    check("T11", (accepted, ignored) == (1, 19), f"the same update 20 times: {accepted} accepted, {ignored} ignored")

    changed = upload("hospital-a", CSV["hospital-a"])[0]
    deleted = hospital("hospital-a", "/api/data", "DELETE")[0]
    status = experiment(exp)["status"]
    check("T12", (changed, deleted, status) == (409, 409, "running"),
          f"change of data during the training: {changed}, delete: {deleted}")

    wait(exp, lambda e: e["latest"], "the first evaluated round")
    published, text = action(exp, "publish")
    e = experiment(exp)
    check("T16", published == 409 and e["status"] == "running" and not e["published"],
          f"publishing during the training: {published}, {text}")
    wait_for_end(exp)


def test_publish():
    exp = create()
    for h in HOSPITALS:
        respond(exp, h)
    wait_for_end(exp)
    published, _ = action(exp, "publish")
    received = []
    for h in HOSPITALS:
        for _ in range(60):
            if any(m["experiment_id"] == exp for m in hospital(h, "/api/models")[1]):
                received.append(h)
                break
            time.sleep(0.5)
    status, p = hospital("hospital-a", f"/api/models/{exp}/predict", "POST", {"features": {"age": 60, "sex": 1}})
    check("T13", published == 200 and len(received) == 4 and status == 200 and 0 <= p["probability"] <= 1,
          f"published: {published}, received by {len(received)} hospitals, prediction: {p}")


def test_failure():
    for model, rate in [("logreg", 0.5), ("mlp", 0.001)]:
        exp = create(model_type=model, learning_rate=rate, num_rounds=40, round_delay=0.2, round_timeout=5)
        for h in HOSPITALS:
            respond(exp, h)
        wait(exp, lambda e: e["round"] >= 5, "round 5")
        compose("kill", "platform-hospital-d")
        stopped = experiment(exp)["round"]
        wait(exp, lambda e: len(e["history"]) >= stopped + 2, "rounds without hospital D")
        compose("start", "platform-hospital-d")
        e = wait_for_end(exp)
        n = hospitals_in_rounds(e)
        missing = [i for i, count in enumerate(n, 1) if count == 3]
        check("T8", e["status"] == "finished" and len(n) == 40 and missing and set(n) == {3, 4} and n[-1] == 4,
              f"{model}: {e['status']}, without hospital D: rounds {missing}, in the last round: {n[-1]} hospitals")


def test_no_connection():
    exp = create(num_rounds=20, round_delay=0.2)
    for h in HOSPITALS:
        respond(exp, h)
    wait(exp, lambda e: e["round"] >= 3, "round 3")
    compose("pause", "platform-admin")  # the server does not answer, but the experiment is not finished
    try:
        changed = upload("hospital-a", CSV["hospital-b"])[0]
        deleted = hospital("hospital-a", "/api/data", "DELETE")[0]
        rows = hospital("hospital-a", "/api/data")[1].get("rows")
    finally:
        compose("unpause", "platform-admin")
    e = wait_for_end(exp)
    check("T17", (changed, deleted, rows) == (503, 503, 123) and e["status"] == "finished"
          and hospitals_in_rounds(e) == [4] * 20,
          f"server does not answer during the training, change of data: {changed}, delete: {deleted}, "
          f"patients: {rows}, then {e['status']} after {len(e['history'])} rounds")


def reference(model):
    """The newest result of fl_server.py for all four hospitals (without folds and holdout)."""
    found = []
    for folder in sorted((ROOT / "results" / "fl").iterdir()):
        config = json.loads((folder / "config.json").read_text())
        if config["model"] == model and config["holdout"] is None and config["fold"] is None:
            found.append(folder)
    return found[-1]


def biggest_difference(a, b):
    """Compare all numbers saved in b with the same numbers in a."""
    return max(abs(a[k] - v) for k, v in b.items() if isinstance(v, (int, float)) and k != "round")


def test_same_results():
    for model, rate, rounds in [("logreg", 0.5, 100), ("mlp", 0.001, 100), ("rf", 0, 1)]:
        exp = create(model_type=model, learning_rate=rate, num_rounds=rounds, min_clients=4)
        for h in HOSPITALS:
            respond(exp, h)
        platform = wait_for_end(exp)["history"]
        folder = reference(model)
        script = json.loads((folder / "metrics.json").read_text())
        difference = 0
        for p, s in zip(platform, script):
            hospitals = {c["client_id"]: c for c in p["per_client"]}
            difference = max([difference, biggest_difference(p["global"], s["global"])]
                             + [biggest_difference(hospitals[c["client_id"]], c) for c in s["per_client"]])
        check("T14", len(platform) == len(script) == rounds and difference <= TOLERANCE,
              f"{model}: {len(platform)} rounds, biggest difference {difference:.1e}, "
              f"accuracy {platform[-1]['global']['accuracy']:.3f} (compared with {folder.name})")


def test_passwords():
    url = URLS["hospital-a"] + "/api/data"
    without = request(url)[0]
    other = request(url, user="hospital-b")[0]
    own = request(url, user="hospital-a")[0]
    check("T15", (without, other, own) == (401, 401, 200),
          f"data of hospital A: without a password {without}, with the password of B {other}, with its own {own}")


# ---------- Docker ----------


def compose(*arguments):
    env = {**os.environ, "ADMIN_PASSWORD": PASSWORDS["admin"]}
    for h in HOSPITALS:
        env[h.upper().replace("-", "_") + "_PASSWORD"] = PASSWORDS[h]
    command = ["docker", "compose", "-p", PROJECT, "-f", str(ROOT / "docker-compose.yaml"), "-f", str(override),
               "--profile", "platform", *arguments]
    r = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-1500:])


def write_override():
    """Other ports, and the results are not saved in the results folder."""
    lines = ["services:", "  platform-admin:", f'    ports: !override ["127.0.0.1:{PORT}:8000"]',
             "    volumes: !reset []", "    environment: {RESULTS_DIR: /tmp/results}"]
    for i, h in enumerate(HOSPITALS, 1):
        lines += [f"  platform-{h}:", f'    ports: !override ["127.0.0.1:{PORT + i}:{8000 + i}"]']
    override.write_text("\n".join(lines) + "\n")


def wait_for_panels():
    for name, url in {"admin": ADMIN_URL, **URLS}.items():
        for _ in range(120):
            try:
                request(url + "/api/info", user=name)
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise RuntimeError(f"{name} does not answer")
    for _ in range(120):  # every hospital has to register in the server first
        if len(admin("/api/hospitals")[1]) == len(HOSPITALS):
            return
        time.sleep(0.5)
    raise RuntimeError("not all hospitals registered in the server")


GROUPS = [  # T1-T3 need hospitals without data, so they are always first
    ({"T1", "T2", "T3"}, test_data),
    ({"T4", "T5", "T6"}, test_start),
    ({"T7", "T9", "T10", "T11", "T12", "T16"}, test_answers),
    ({"T13"}, test_publish),
    ({"T8"}, test_failure),
    ({"T17"}, test_no_connection),
    ({"T14"}, test_same_results),
    ({"T15"}, test_passwords),
]

if __name__ == "__main__":
    selected = {name.upper() for name in sys.argv[1:]}
    unknown = selected - set().union(*(names for names, _ in GROUPS))
    if unknown:
        sys.exit(f"Unknown tests: {', '.join(sorted(unknown))}")
    with tempfile.TemporaryDirectory() as folder:
        override = Path(folder) / "tests.yaml"
        write_override()
        try:
            print("Building and starting the platform...", flush=True)
            compose("up", "-d", "--build")
            wait_for_panels()
            uploaded = False
            for names, test in GROUPS:
                if selected and not names & selected:
                    continue
                if test is not test_data and not uploaded:
                    upload_all()
                    uploaded = True
                try:
                    test()
                except Exception as err:  # one broken test does not stop the others
                    check("/".join(sorted(names)), False, f"{type(err).__name__}: {err}")
        finally:
            print("Removing the test containers...", flush=True)
            compose("down", "-v")
    failed = [test for test, passed, _ in results if not passed]
    print(f"\n{len(results) - len(failed)} checks passed, {len(failed)} failed" + (f": {', '.join(failed)}" if failed else ""))
    sys.exit(1 if failed else 0)
