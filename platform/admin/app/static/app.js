// Admin panel UI
const view = $("#view");
let pollTimer = null;
let chartMetric = "accuracy";
let lastServerOk = true;

function poll(fn, ms = 1000) {
  clearInterval(pollTimer);
  fn();
  pollTimer = setInterval(fn, ms);
}
function stopPoll() { clearInterval(pollTimer); }

function methodLabel(e) {
  if (e.model_type === "rf") return "Tree merging (Random forest)";
  return `FedAvg (${e.model_type === "mlp" ? "MLP" : "Logistic regression"})`;
}

function subtitle(e) {
  const es = e.patience ? `early stopping after ${e.patience} rounds without improvement` : "no early stopping";
  if (e.model_type === "rf") {
    return `${e.status === "inviting" ? "1 round" : `Round ${e.round} of 1`} · 100 trees per hospital · forests merged into one`;
  }
  const r = e.status === "inviting" ? `${e.num_rounds} rounds`
    : e.phase === "stats" ? `Round 0 (feature statistics) of ${e.num_rounds}` : `Round ${e.round} of ${e.num_rounds}`;
  return `${r} · ${e.local_epochs} local epoch${e.local_epochs > 1 ? "s" : ""} · learning rate ${e.learning_rate} · ${es}`;
}

async function act(id, action, confirmText) {
  if (confirmText && !window.confirm(confirmText)) return;
  try {
    await api(`/api/experiments/${id}/${action}`, { method: "POST" });
    toast({ start: "Experiment started", pause: "Pause requested — the current round will finish",
            resume: "Experiment resumed", next: "Next round started", stop: "Experiment stopped",
            publish: "Model published to hospitals", unpublish: "Model withdrawn" }[action] || "Done");
    route();
  } catch (err) { toast(err.message, true); }
}

// ------------------------------------------------------------- footer
async function refreshFoot() {
  try {
    const o = await api("/api/overview");
    lastServerOk = true;
    $("#foot").innerHTML = `<div class="ok">● Federation server online</div>
      <div class="sub">${o.online} of ${o.hospitals} hospitals connected</div>`;
  } catch {
    lastServerOk = false;
    $("#foot").innerHTML = `<div class="bad">● Server unreachable</div>`;
  }
}
setInterval(refreshFoot, 3000);
refreshFoot();

// ------------------------------------------------------------- dashboard
function renderDashboard() {
  poll(async () => {
    const [o, hs, ev] = await Promise.all([api("/api/overview"), api("/api/hospitals"), api("/api/events?limit=8")]);
    const live = o.live;
    view.innerHTML = `
      <h1>Dashboard</h1>
      <p class="subtitle">Federated learning across hospitals. Patient records never leave the hospital nodes.</p>
      <div class="grid g4">
        <div class="card stat"><div class="label">Hospitals online</div><div class="value">${o.online} / ${o.hospitals}</div><div class="hint">${o.with_data} with local data uploaded</div></div>
        <div class="card stat"><div class="label">Patients in federation</div><div class="value">${o.patients}</div><div class="hint">counts only, no records</div></div>
        <div class="card stat"><div class="label">Experiments</div><div class="value">${o.experiments}</div><div class="hint">${live ? "1 running now" : "none running"}</div></div>
        <div class="card stat"><div class="label">Published models</div><div class="value">${o.published}</div><div class="hint">available to hospitals</div></div>
      </div>
      <div class="grid g2 mt">
        <div class="card">
          <div class="card-head"><h2>Active experiment</h2>${live ? statusPill(live.status) : ""}</div>
          ${live ? `
            <div style="font-size:18px;font-weight:700">${esc(live.name)} · ${esc(methodLabel(live))}</div>
            <div class="muted" style="margin:4px 0 12px">${esc(subtitle(live))}</div>
            <div class="progress" style="margin:8px 0 14px"><div style="width:${(live.round / live.num_rounds) * 100}%"></div></div>
            <div class="grid g2" style="gap:10px">
              <div><div class="muted small">Global accuracy</div><div style="font-size:20px;font-weight:700">${fmt.n3(live.last_metrics?.accuracy)}</div></div>
              <div><div class="muted small">Global AUC</div><div style="font-size:20px;font-weight:700">${fmt.n3(live.last_metrics?.auc)}</div></div>
            </div>
            <div class="btn-row mt"><a class="btn primary" href="#/experiments/${live.id}" style="text-decoration:none">Open monitor</a></div>`
          : o.inviting.length ? `
            <div class="muted">Waiting for invitations:</div>
            ${o.inviting.map(e => `<div style="margin-top:10px"><a href="#/experiments/${e.id}"><b>${esc(e.name)}</b></a>
              · ${Object.values(e.invitations).filter(v => v === "accepted").length} of ${Object.keys(e.invitations).length} accepted</div>`).join("")}`
          : `<div class="empty">No experiment is running.<div class="mt"><a class="btn primary" href="#/experiments/new" style="text-decoration:none">New experiment</a></div></div>`}
        </div>
        <div class="card">
          <div class="card-head"><h2>Hospitals</h2><a class="meta" href="#/hospitals">View all</a></div>
          ${hs.length ? `<table><tr><th>Hospital</th><th class="num">Patients</th><th>Data</th><th>Connection</th></tr>
            ${hs.map(h => `<tr><td class="strong">${esc(h.name)}</td><td class="num">${h.has_data ? h.num_patients : "—"}</td>
              <td>${h.has_data ? '<span class="pill green">Uploaded</span>' : '<span class="pill amber">No data</span>'}</td>
              <td>${h.online ? '<span class="pill dot green">Online</span>' : '<span class="pill dot red">Offline</span>'}</td></tr>`).join("")}
            </table>` : `<div class="empty">No hospital has connected yet.</div>`}
        </div>
      </div>
      <div class="card mt">
        <div class="card-head"><h2>Recent activity</h2><a class="meta" href="#/audit">Audit log</a></div>
        ${ev.length ? `<div class="log">${ev.map(x => `<div class="t">${fmt.time(x.ts)}</div><div>${esc(x.text)}${x.experiment ? ` <span class="muted small">· ${esc(x.experiment)}</span>` : ""}</div>`).join("")}</div>`
          : `<div class="empty">Nothing yet.</div>`}
      </div>`;
  }, 2000);
}

// ------------------------------------------------------------- hospitals
function renderHospitals() {
  poll(async () => {
    const hs = await api("/api/hospitals");
    const now = Date.now() / 1000;
    view.innerHTML = `
      <h1>Hospitals</h1>
      <p class="subtitle">Hospital nodes registered with the federation. Only counts are shown — patient records stay on each node.</p>
      <div class="card" style="padding:0;overflow:hidden">
        ${hs.length ? `<table>
          <tr><th>Hospital</th><th>Node</th><th class="num">Patients</th><th class="num">Healthy / disease</th>
              <th class="num">Train / test</th><th>Data</th><th>Connection</th><th>Current experiment</th><th>Last seen</th></tr>
          ${hs.map(h => `<tr>
            <td><div class="strong">${esc(h.name)}</div><div class="muted small">${esc(h.client_id)}</div></td>
            <td>${h.ui_url ? `<a href="${esc(h.ui_url)}" target="_blank">${esc(h.ui_url.replace(/^https?:\/\//, ""))}</a>` : "—"}</td>
            <td class="num">${h.has_data ? h.num_patients : "—"}</td>
            <td class="num">${h.has_data ? `${h.healthy} / ${h.disease}` : "—"}
              ${h.has_data && h.healthy < 15 ? `<div><span class="pill amber" title="Few healthy patients: test metrics for this hospital are unstable">few healthy</span></div>` : ""}</td>
            <td class="num">${h.has_data ? `${h.num_train} / ${h.num_test}` : "—"}</td>
            <td>${h.has_data ? '<span class="pill green">Uploaded</span>' : '<span class="pill amber">No data</span>'}</td>
            <td>${h.online ? '<span class="pill dot green">Online</span>' : '<span class="pill dot red">Offline</span>'}</td>
            <td>${h.experiment ? `${esc(h.experiment)}<div>${clientPill(h.status)}</div>` : '<span class="muted">—</span>'}</td>
            <td class="muted">${fmt.ago(h.last_seen, now)}</td></tr>`).join("")}
        </table>` : `<div class="empty">No hospital has connected yet. Start the hospital containers.</div>`}
      </div>`;
  }, 2000);
}

// ------------------------------------------------------------- experiments list
function renderExperiments() {
  poll(async () => {
    const list = await api("/api/experiments");
    view.innerHTML = `
      <div class="title-row" style="justify-content:space-between">
        <h1>Experiments</h1>
        <a class="btn primary" href="#/experiments/new" style="text-decoration:none">New experiment</a>
      </div>
      <p class="subtitle">Each experiment invites hospitals, trains a model in federated rounds and keeps the global model of the last round.</p>
      <div class="card" style="padding:0;overflow:hidden">
        ${list.length ? `<table>
          <tr><th>Experiment</th><th>Method</th><th>Status</th><th class="num">Round</th><th class="num">Hospitals</th>
              <th class="num">Accuracy</th><th class="num">AUC</th><th>Created</th></tr>
          ${list.map(e => `<tr style="cursor:pointer" onclick="location.hash='#/experiments/${e.id}'">
            <td class="strong">${esc(e.name)}</td><td>${esc(methodLabel(e))}</td><td>${statusPill(e.status)}</td>
            <td class="num">${e.round} / ${e.num_rounds}</td>
            <td class="num">${e.active.length || Object.values(e.invitations).filter(v => v === "accepted").length} / ${e.participants.length}</td>
            <td class="num">${fmt.n3(e.latest?.accuracy)}</td>
            <td class="num">${fmt.n2(e.latest?.auc)}</td>
            <td class="muted">${fmt.datetime(e.created_at)}</td></tr>`).join("")}
        </table>` : `<div class="empty">No experiments yet.</div>`}
      </div>`;
  }, 2000);
}

// ------------------------------------------------------------- new experiment
// The same settings as in the experiments (federated.py, MLP: default learning rate of sklearn).
const DEFAULTS = {
  mlp: { num_rounds: 100, local_epochs: 10, learning_rate: 0.001, patience: 0 },
  logreg: { num_rounds: 100, local_epochs: 10, learning_rate: 0.5, patience: 0 },
  rf: { num_rounds: 1, local_epochs: 1, learning_rate: 0, patience: 0 },
};

async function renderNewExperiment() {
  stopPoll();
  const hs = await api("/api/hospitals");
  view.innerHTML = `
    <div class="crumbs"><a href="#/experiments">Experiments</a> / New</div>
    <h1>New experiment</h1>
    <p class="subtitle">Invitations are sent to the selected hospitals. Training starts when they accept. The default settings are the same as in the experiments.</p>
    <form id="f" class="card">
      <div class="form-grid">
        <div class="field"><label>Name</label><input name="name" value="Heart disease" required></div>
        <div class="field"><label>Model</label>
          <select name="model_type">
            <option value="mlp">Neural network (MLP) · FedAvg</option>
            <option value="logreg">Logistic regression · FedAvg</option>
            <option value="rf">Random forest · tree merging</option>
          </select></div>
        <div class="field"><label>Rounds</label><input name="num_rounds" type="number" min="1" max="1000"></div>
        <div class="field"><label>Local epochs per round</label><input name="local_epochs" type="number" min="1" max="200"></div>
        <div class="field"><label>Learning rate</label><input name="learning_rate" type="number" step="any" min="0"></div>
        <div class="field"><label>Early stopping (rounds without improvement)</label><input name="patience" type="number" min="0"><div class="help">0 = disabled</div></div>
        <div class="field"><label>Minimum hospitals to aggregate</label><input name="min_clients" type="number" min="1" value="3"></div>
        <div class="field"><label>Round timeout (seconds)</label><input name="round_timeout" type="number" min="5" value="60"></div>
        <div class="field"><label>Pause between rounds (seconds)</label><input name="round_delay" type="number" min="0" step="0.5" value="0.5"><div class="help">only slows the simulation down, does not change the results</div></div>
      </div>
      <h2 class="mt" style="margin-bottom:10px">Hospitals to invite</h2>
      ${hs.length ? `<div class="grid g4" style="gap:10px">${hs.map(h => `
        <label class="check"><input type="checkbox" name="p" value="${esc(h.client_id)}" ${h.has_data ? "checked" : ""}>
          <span><b>${esc(h.name)}</b><br><span class="muted small">${h.has_data ? `${h.num_patients} patients` : "no data uploaded yet"} · ${h.online ? "online" : "offline"}</span></span></label>`).join("")}</div>`
        : `<div class="empty">No hospital has connected yet.</div>`}
      <label class="check mt" style="display:inline-flex"><input type="checkbox" name="auto_start" checked> Start automatically when all invited hospitals have answered</label>
      <div class="btn-row mt"><button class="btn primary" type="submit">Send invitations</button><a class="btn" href="#/experiments" style="text-decoration:none">Cancel</a></div>
    </form>`;
  const f = $("#f");
  const applyDefaults = () => {
    const d = DEFAULTS[f.model_type.value];
    for (const k of Object.keys(d)) f[k].value = d[k];
    const rf = f.model_type.value === "rf";
    for (const k of ["num_rounds", "local_epochs", "learning_rate", "patience"]) f[k].disabled = rf;
  };
  f.model_type.onchange = applyDefaults;
  applyDefaults();
  f.onsubmit = async ev => {
    ev.preventDefault();
    const participants = [...f.querySelectorAll('input[name="p"]:checked')].map(x => x.value);
    const body = {
      name: f.name.value.trim() || "Experiment", model_type: f.model_type.value,
      num_rounds: +f.num_rounds.value, local_epochs: +f.local_epochs.value, learning_rate: +f.learning_rate.value,
      patience: +f.patience.value, min_clients: +f.min_clients.value, round_timeout: +f.round_timeout.value,
      round_delay: +f.round_delay.value, participants, auto_start: f.auto_start.checked,
    };
    try {
      const e = await api("/api/experiments", { method: "POST", json: body });
      toast("Invitations sent");
      location.hash = `#/experiments/${e.id}`;
    } catch (err) { toast(err.message, true); }
  };
}

// ------------------------------------------------------------- experiment monitor
function renderExperiment(id) {
  poll(async () => {
    let e;
    try { e = await api(`/api/experiments/${id}`); }
    catch (err) { view.innerHTML = `<div class="empty">${esc(err.message)}</div>`; stopPoll(); return; }
    const now = Date.now() / 1000;
    const live = ["running", "paused"].includes(e.status);
    const accepted = Object.values(e.invitations).filter(v => v === "accepted").length;
    const total = e.participants.length;
    const activeIds = e.active.length ? e.active : e.participants;
    const hist = e.history;
    const last = e.last_metrics;
    const progress = e.status === "inviting" ? 0 : e.status === "finished" ? 100 : (Math.max(0, e.phase === "between" || e.phase === "finished" ? e.round : e.round - 1) / e.num_rounds) * 100;

    // received counter
    let recvLabel = "Weights received", recvVal = "—", recvHint = `minimum to aggregate: ${e.min_clients}`;
    if (e.status === "inviting") { recvLabel = "Invitations accepted"; recvVal = `${accepted} / ${total}`; }
    else if (e.phase === "stats") { recvLabel = "Statistics received"; recvVal = `${e.phase_done.length} / ${e.active.length}`; }
    else if (e.phase === "train") { recvVal = `${e.phase_done.length} / ${e.active.length}`; }
    else if (e.phase === "evaluate") { recvLabel = "Metrics received"; recvVal = `${e.phase_done.length} / ${e.active.length}`; }
    else if (hist.length) { recvVal = `${hist[hist.length - 1].per_client.length} / ${e.active.length}`; recvHint = `in round ${hist[hist.length - 1].round}`; }

    const patients = e.participants_detail.filter(p => e.active.length ? e.active.includes(p.client_id) : p.invitation === "accepted")
      .reduce((s, p) => s + (p.num_patients || 0), 0);

    const metricKey = chartMetric;
    const series = [{ cls: "line", values: hist.map(h => ({ x: h.round, y: h.global[metricKey] })) }];
    const chart = lineChart(series, { xLabelEnd: hist.length ? hist[hist.length - 1].round : undefined });

    let roundTitle = e.status === "inviting" ? "Invited hospitals" : e.phase === "stats" ? "Round 0 · participants" : `Round ${e.round} · participants`;
    let roundMeta = "";
    if (e.round_timeout_left !== null && e.round_timeout_left !== undefined) roundMeta = `round timeout in ${fmt.clock(e.round_timeout_left)}`;
    else if (e.next_round_in !== null && e.next_round_in !== undefined) roundMeta = `next round in ${fmt.clock(e.next_round_in)}`;
    else if (e.status === "paused") roundMeta = "paused";

    const buttons = [];
    if (e.status === "inviting") {
      buttons.push(`<button class="btn primary" onclick="act('${id}','start')" ${accepted >= e.min_clients ? "" : "disabled"} title="Needs ${e.min_clients} accepted hospitals">Start experiment</button>`);
      buttons.push(`<button class="btn danger" onclick="act('${id}','stop','Cancel this experiment?')">Cancel experiment</button>`);
    } else if (live) {
      buttons.push(e.status === "running"
        ? `<button class="btn" onclick="act('${id}','pause')">Pause</button>`
        : `<button class="btn" onclick="act('${id}','resume')">Resume</button>`);
      buttons.push(`<button class="btn" onclick="act('${id}','next')" ${e.phase === "between" ? "" : "disabled"}>Next round ›</button>`);
      buttons.push(`<button class="btn danger" onclick="act('${id}','stop','Stop this experiment? The model of the last evaluated round is kept.')">Stop experiment</button>`);
    }

    const lastPer = hist.length ? hist[hist.length - 1].per_client : [];

    view.innerHTML = `
      <div class="crumbs"><a href="#/experiments">Experiments</a> / ${esc(e.name)}</div>
      <div class="title-row"><h1>${esc(e.name)} · ${esc(methodLabel(e))}</h1>${statusPill(e.status)}</div>
      <p class="subtitle">${esc(subtitle(e))}</p>
      ${e.error ? `<div class="card" style="border-color:var(--red-border);color:var(--red);margin-bottom:14px">${esc(e.error)}</div>` : ""}
      <div class="btn-row">${buttons.join("")}</div>
      <div class="progress"><div style="width:${progress}%"></div></div>
      <div class="grid g4">
        <div class="card stat"><div class="label">Global accuracy</div><div class="value">${fmt.n3(last?.accuracy)}</div>
          <div class="hint">${e.latest ? `round ${e.latest.round}` : "no round evaluated yet"}</div></div>
        <div class="card stat"><div class="label">Global AUC</div><div class="value">${fmt.n2(last?.auc)}</div><div class="hint">all hospital test sets</div></div>
        <div class="card stat"><div class="label">${recvLabel}</div><div class="value">${recvVal}</div><div class="hint">${recvHint}</div></div>
        <div class="card stat"><div class="label">Patients in federation</div><div class="value">${patients}</div><div class="hint">counts only, no records</div></div>
      </div>
      <div class="grid g2 mt">
        <div class="card chart">
          <div class="card-head"><h2>Global model ${metricKey === "auc" ? "AUC" : metricKey} per round</h2>
            <span class="tabs">${["accuracy", "auc", "loss"].map(m => `<button class="${m === metricKey ? "on" : ""}" onclick="chartMetric='${m}';route()">${m === "auc" ? "AUC" : m[0].toUpperCase() + m.slice(1)}</button>`).join("")}</span></div>
          <div class="meta small muted" style="text-align:right;margin:-8px 0 6px">${hist.length ? `rounds ${hist[0].round}–${hist[hist.length - 1].round}` : ""}</div>
          ${chart}
        </div>
        <div class="card">
          <div class="card-head"><h2>${roundTitle}</h2><span class="meta">${roundMeta}</span></div>
          <table>
            <tr><th>Hospital</th><th class="num">Patients</th><th>Status</th><th>Last seen</th></tr>
            ${e.participants_detail.map(p => {
              const st = !p.online && live && activeIds.includes(p.client_id) ? "Offline" : p.status;
              return `<tr><td class="strong">${esc(p.name)}</td><td class="num">${p.num_patients || "—"}</td>
              <td>${clientPill(st)}</td><td class="muted">${fmt.ago(p.last_seen, now)}</td></tr>`;
            }).join("")}
          </table>
        </div>
      </div>
      <div class="grid g2 mt">
        <div class="card dark-card">
          <div class="label">${e.status === "finished" || e.status === "stopped" ? "Final model" : "Current model"}</div>
          <div class="big">${e.latest ? `Round ${e.latest.round} · accuracy ${fmt.n3(e.latest.accuracy)} · AUC ${fmt.n2(e.latest.auc)}` : "No round evaluated yet"}</div>
          ${e.published
            ? `<div class="btn-row"><button class="btn white" onclick="act('${id}','publish')">Publish again</button><button class="btn" style="background:transparent;color:#fff;border-color:#4a4782" onclick="act('${id}','unpublish')">Withdraw</button></div>
               <div class="label" style="margin-top:10px">Published ${fmt.datetime(e.published_at)} · hospitals can use it in “Model & prediction”</div>`
            : `<button class="btn white" onclick="act('${id}','publish')" ${e.latest ? "" : "disabled"}>Publish model to hospitals</button>`}
        </div>
        <div class="card">
          <div class="card-head"><h2>Event log</h2></div>
          <div class="log" style="max-height:200px;overflow:auto">${e.events.slice().reverse().map(x => `<div class="t">${fmt.time(x.ts)}</div><div>${esc(x.text)}</div>`).join("")}</div>
        </div>
      </div>
      ${lastPer.length ? `
      <div class="card mt">
        <div class="card-head"><h2>Round ${hist[hist.length - 1].round} · results per hospital</h2><span class="meta">evaluated on each hospital's own 25% test set</span></div>
        <table>
          <tr><th>Hospital</th><th class="num">Test patients</th><th class="num">Healthy in test</th><th class="num">Accuracy</th><th class="num">AUC</th>
              <th class="num">F1</th><th class="num">Sensitivity</th><th class="num">Loss</th></tr>
          ${lastPer.map(p => `<tr><td class="strong">${esc(p.name)}</td><td class="num">${p.num_samples}</td>
            <td class="num">${p.tn + p.fp}${p.tn + p.fp < 5 ? ` <span class="pill amber" title="Too few healthy patients — metrics are unstable">unstable</span>` : ""}</td>
            <td class="num">${fmt.n3(p.accuracy)}</td><td class="num">${fmt.n2(p.auc)}</td><td class="num">${fmt.n3(p.f1)}</td>
            <td class="num">${fmt.n3(p.sensitivity)}</td><td class="num">${fmt.n3(p.loss)}</td></tr>`).join("")}
          <tr style="background:#f6f7f9"><td class="strong">Federation (global)</td><td class="num">${last.num_samples}</td><td class="num">${last.tn + last.fp}</td>
            <td class="num strong">${fmt.n3(last.accuracy)}</td><td class="num">${fmt.n2(last.auc)}</td><td class="num">${fmt.n3(last.f1)}</td>
            <td class="num">${fmt.n3(last.sensitivity)}</td><td class="num">${fmt.n3(last.loss)}</td></tr>
        </table>
      </div>` : ""}`;
    if (!live && e.status !== "inviting") stopPoll();
  }, 1000);
}

// ------------------------------------------------------------- models
function renderModels() {
  poll(async () => {
    const list = await api("/api/models");
    view.innerHTML = `
      <h1>Models</h1>
      <p class="subtitle">Global model of the last round of every experiment. Published models are downloaded by the hospital nodes.</p>
      <div class="card" style="padding:0;overflow:hidden">
        ${list.length ? `<table>
          <tr><th>Experiment</th><th>Method</th><th>Status</th><th class="num">Round</th><th class="num">Accuracy</th>
              <th class="num">AUC</th><th class="num">Loss</th><th>Published</th><th></th></tr>
          ${list.map(e => `<tr>
            <td class="strong"><a href="#/experiments/${e.id}">${esc(e.name)}</a></td><td>${esc(methodLabel(e))}</td><td>${statusPill(e.status)}</td>
            <td class="num">${e.latest.round}</td><td class="num">${fmt.n3(e.latest.accuracy)}</td><td class="num">${fmt.n2(e.latest.auc)}</td>
            <td class="num">${fmt.n3(e.latest.loss)}</td>
            <td>${e.published ? `<span class="pill green">Published</span> <span class="muted small">${fmt.datetime(e.published_at)}</span>` : '<span class="muted">—</span>'}</td>
            <td class="num">${e.published
              ? `<button class="btn small" onclick="act('${e.id}','unpublish')">Withdraw</button>`
              : `<button class="btn small primary" onclick="act('${e.id}','publish')">Publish to hospitals</button>`}</td></tr>`).join("")}
        </table>` : `<div class="empty">No trained models yet.</div>`}
      </div>`;
  }, 3000);
}

// ------------------------------------------------------------- audit log
let auditFilter = "";
function renderAudit() {
  poll(async () => {
    const ev = await api("/api/events?limit=1000");
    const exps = [...new Set(ev.map(x => x.experiment).filter(Boolean))];
    const rows = auditFilter ? ev.filter(x => x.experiment === auditFilter) : ev;
    view.innerHTML = `
      <div class="title-row" style="justify-content:space-between">
        <h1>Audit log</h1>
        <div class="field" style="min-width:240px"><select id="af">
          <option value="">All events</option>${exps.map(x => `<option ${x === auditFilter ? "selected" : ""}>${esc(x)}</option>`).join("")}</select></div>
      </div>
      <p class="subtitle">Everything that happened in the federation: joins, uploads, invitations, rounds and admin actions.</p>
      <div class="card" style="padding:0;overflow:hidden">
        ${rows.length ? `<table><tr><th>Time</th><th>Actor</th><th>Experiment</th><th>Event</th></tr>
          ${rows.map(x => `<tr><td class="muted" style="white-space:nowrap">${fmt.datetime(x.ts)}</td><td>${esc(x.actor_name)}</td>
            <td>${x.experiment ? esc(x.experiment) : '<span class="muted">—</span>'}</td><td>${esc(x.text)}</td></tr>`).join("")}</table>`
        : `<div class="empty">No events.</div>`}
      </div>`;
    $("#af").onchange = ev2 => { auditFilter = ev2.target.value; route(); };
  }, 4000);
}

const route = router([
  [/^\/dashboard$/, renderDashboard],
  [/^\/hospitals$/, renderHospitals],
  [/^\/experiments\/new$/, renderNewExperiment],
  [/^\/experiments\/(\w+)$/, m => renderExperiment(m[1])],
  [/^\/experiments$/, renderExperiments],
  [/^\/models$/, renderModels],
  [/^\/audit$/, renderAudit],
], "/dashboard");
