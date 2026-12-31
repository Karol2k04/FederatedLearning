// Hospital node UI
const view = $("#view");
let pollTimer = null;
let info = null;
let invitations = [];
let selectedModel = null;

function poll(fn, ms = 1500) {
  clearInterval(pollTimer);
  fn();
  pollTimer = setInterval(fn, ms);
}
function stopPoll() { clearInterval(pollTimer); }

const MODEL_LABEL = { mlp: "FedAvg (MLP)", logreg: "FedAvg (Logistic regression)", rf: "Tree merging (Random forest)" };

function invParams(e) {
  if (e.model_type === "rf") return "1 round · 100 trees per hospital";
  return `${e.num_rounds} rounds · ${e.local_epochs} local epoch${e.local_epochs > 1 ? "s" : ""} · lr ${e.learning_rate}`;
}

// ------------------------------------------------------------- sidebar / globals
async function refreshGlobals() {
  try {
    info = await api("/api/info");
    $("#hname").textContent = info.name;
    document.title = `${info.name} · Hospital node`;
    const lag = info.last_sync ? info.now - info.last_sync : null;
    $("#foot").innerHTML = info.connected
      ? `<div class="ok">● Connected to federation</div><div class="sub">Last sync ${fmt.ago(info.last_sync, info.now)}</div>`
      : `<div class="bad">● Not connected</div><div class="sub">${lag !== null ? `Last sync ${fmt.ago(info.last_sync, info.now)}` : "Federation server unreachable"}</div>`;
  } catch {
    $("#foot").innerHTML = `<div class="bad">● Node not responding</div>`;
  }
  try {
    invitations = await api("/api/invitations");
  } catch { invitations = invitations || []; }
  const pending = invitations.filter(i => i.status === "inviting" && i.my_invitation === "pending").length;
  const b = $("#inv-badge");
  b.hidden = !pending;
  b.textContent = pending;
}
setInterval(refreshGlobals, 2000);

async function respond(id, accept) {
  try {
    await api(`/api/invitations/${id}/respond`, { method: "POST", json: { accept } });
    toast(accept ? "You joined the experiment" : "Invitation declined");
    await refreshGlobals();
    route();
  } catch (err) { toast(err.message, true); }
}

function invitationCard(inv, hasData) {
  if (!inv) {
    return `<div class="card"><div class="kicker muted small" style="font-weight:700;letter-spacing:.06em">INVITATIONS</div>
      <div class="muted" style="margin-top:10px">No pending invitations. The federation admin will invite this hospital to new experiments.</div></div>`;
  }
  const sendsWeights = inv.model_type === "rf"
    ? "✓ one locally trained forest (100 trees)"
    : "✓ model weights after each round";
  return `<div class="card invite">
    <div class="kicker">New invitation</div>
    <h3>${esc(inv.name)} · ${esc(MODEL_LABEL[inv.model_type])}</h3>
    <div class="meta">${esc(invParams(inv))}</div>
    <div class="meta">Participants: ${esc(inv.participant_names.join(", "))}</div>
    <div class="sends"><b>This hospital will send</b>
      ${inv.model_type !== "rf" ? "<div>✓ feature counts, sums and class counts (round 0)</div>" : ""}
      <div>${sendsWeights}</div>
      <div>✓ number of patients and test metrics</div>
      <div class="no">✕ never patient records</div></div>
    ${hasData ? "" : `<div class="small" style="color:var(--red);margin-bottom:10px">Upload local data before joining.</div>`}
    <div class="grid g2" style="gap:8px">
      <button class="btn" onclick="respond('${inv.id}', false)">Decline</button>
      <button class="btn primary" onclick="respond('${inv.id}', true)" ${hasData ? "" : "disabled"}>Accept &amp; join</button>
    </div></div>`;
}

// ------------------------------------------------------------- overview
function renderOverview() {
  poll(async () => {
    const [d] = await Promise.all([api("/api/data"), refreshGlobals()]);
    const current = invitations.find(i => ["running", "paused"].includes(i.status) && i.active.includes(info.client_id));
    const pending = invitations.find(i => i.status === "inviting" && i.my_invitation === "pending");
    const joined = invitations.filter(i => i.my_invitation === "accepted").length;
    const mine = current?.my_history?.length ? current.my_history[current.my_history.length - 1] : null;
    view.innerHTML = `
      <h1>Overview</h1>
      <p class="subtitle">${esc(info.name)} hospital node · ${esc(info.client_id)} · federation server ${esc(info.server_url)}</p>
      <div class="grid g4">
        <div class="card stat"><div class="label">Patients</div><div class="value">${d.has_data ? d.rows : "—"}</div><div class="hint">${d.has_data ? "stored only on this machine" : "no data uploaded"}</div></div>
        <div class="card stat"><div class="label">Train / test split</div><div class="value">${d.has_data ? `${d.num_train} / ${d.num_test}` : "—"}</div><div class="hint">75% / 25%, stratified</div></div>
        <div class="card stat"><div class="label">Experiments joined</div><div class="value">${joined}</div><div class="hint">${pending ? "1 invitation waiting" : "no pending invitations"}</div></div>
        <div class="card stat"><div class="label">Node activity</div><div class="value" style="font-size:18px;margin-top:12px">${esc(info.activity)}</div><div class="hint">${info.connected ? "connected" : "offline"}</div></div>
      </div>
      <div class="grid side mt">
        <div>
          <div class="card">
            <div class="card-head"><h2>Current experiment</h2>${current ? statusPill(current.status) : ""}</div>
            ${current ? `
              <div style="font-size:17px;font-weight:700">${esc(current.name)} · ${esc(MODEL_LABEL[current.model_type])}</div>
              <div class="muted" style="margin:4px 0 14px">Round ${current.round} of ${current.num_rounds} · this hospital: ${clientPill(current.my_status)}</div>
              <div class="grid g3" style="gap:12px">
                <div><div class="muted small">Global accuracy</div><div style="font-size:20px;font-weight:700">${fmt.n3(current.last_metrics?.accuracy)}</div></div>
                <div><div class="muted small">Accuracy on this hospital</div><div style="font-size:20px;font-weight:700">${fmt.n3(mine?.mine?.accuracy)}</div></div>
                <div><div class="muted small">Global AUC</div><div style="font-size:20px;font-weight:700">${fmt.n3(current.last_metrics?.auc)}</div></div>
              </div>` : `<div class="empty">This hospital is not training right now.</div>`}
          </div>
          <div class="card mt">
            <div class="card-head"><h2>Node activity log</h2><span class="meta">what this node did and sent</span></div>
            ${info.log.length ? `<div class="log" style="max-height:320px;overflow:auto">${info.log.map(x => `<div class="t">${fmt.time(x.ts)}</div><div>${esc(x.text)}</div>`).join("")}</div>`
              : `<div class="empty">Nothing yet.</div>`}
          </div>
        </div>
        <div>${invitationCard(pending, d.has_data)}</div>
      </div>`;
  }, 1500);
}

// ------------------------------------------------------------- local data
function qualityItems(d) {
  const items = [];
  const miss = Object.entries(d.missing).filter(([c]) => !d.empty_columns.includes(c));
  if (d.empty_columns.length) {
    items.push(["bad", "!", `Column${d.empty_columns.length > 1 ? "s" : ""} ${d.empty_columns.map(c => `<code>${c}</code>`).join(", ")} ${d.empty_columns.length > 1 ? "are" : "is"} empty in every row. Federated models fill it with the federation mean.`]);
  }
  if (miss.length) {
    const total = miss.reduce((s, [, v]) => s + v, 0);
    items.push(["warn", "!", `${total} missing value${total > 1 ? "s" : ""} in ${miss.map(([c, v]) => `<code>${c}</code> (${v})`).join(", ")}. They are filled with the federation mean (random forest handles them natively).`]);
  }
  if (!d.missing_total) items.push(["ok", "✓", "No missing values."]);
  const h = d.healthy / d.rows, s = d.disease / d.rows;
  const balanced = Math.min(h, s) >= 0.35;
  items.push([balanced ? "ok" : "warn", balanced ? "✓" : "!",
    `Classes are ${balanced ? "balanced" : "imbalanced"}: ${Math.round(h * 100)}% healthy, ${Math.round(s * 100)}% with heart disease.`]);
  if (d.test_healthy < 5) {
    items.push(["warn", "!", `Only ${d.test_healthy} healthy patient${d.test_healthy === 1 ? "" : "s"} in the test set — test metrics for this hospital are unstable.`]);
  }
  if (Math.min(d.healthy, d.disease) < 2) {
    items.push(["bad", "!", "Both classes need at least 2 patients for training."]);
  }
  return items;
}

let dataCache = null;
function renderData() {
  const draw = async () => {
    const [d] = await Promise.all([api("/api/data"), refreshGlobals()]);
    const pending = invitations.find(i => i.status === "inviting" && i.my_invitation === "pending");
    const key = JSON.stringify([d, pending?.id, pending?.participant_names]);
    if (key === dataCache) return;  // avoid re-rendering while the user interacts
    dataCache = key;
    const cols = d.required_columns;
    view.innerHTML = `
      <h1>Local data</h1>
      <p class="subtitle">Patient records stay on this machine. The federation only sees the counts on this page.</p>
      <div class="grid side">
        <div>
          <div class="card">
            <div class="drop" id="drop">
              <div class="icon">⭱</div>
              <div class="text"><b>Drop a CSV file with patients here</b>
                <div>Required columns: ${cols.join(", ")}</div></div>
              <button class="btn primary" onclick="$('#file').click()">Choose file</button>
            </div>
            ${d.has_data ? `
              <div class="file-row">
                <b>${esc(d.filename)}</b><span class="muted">uploaded ${fmt.datetime(d.uploaded_at)}</span>
                <span class="pill green">${d.columns_present} / ${d.columns} columns</span>
                <span class="pill green">${d.rows} rows</span>
                ${d.rejected_rows ? `<span class="pill amber">${d.rejected_rows} rows without a diagnosis rejected</span>` : ""}
                ${d.missing_total ? `<span class="pill amber">${d.missing_total} missing values</span>` : `<span class="pill green">no missing values</span>`}
              </div>
              <div class="btn-row">
                <button class="btn small" onclick="$('#file').click()">Replace file</button>
                <button class="btn small danger" onclick="deleteData()">Delete data</button>
              </div>` : `<div class="muted" style="margin-top:14px">No data uploaded yet. Missing values may be empty, <code>?</code> or <code>-9</code>; <code>num</code> 0 = healthy, 1–4 = heart disease.</div>`}
          </div>
          ${d.has_data ? `
          <div class="grid g3 mt">
            <div class="card stat"><div class="label">Patients</div><div class="value">${d.rows}</div></div>
            <div class="card stat"><div class="label">Healthy (num = 0)</div><div class="value">${d.healthy}</div></div>
            <div class="card stat"><div class="label">Heart disease (num ≥ 1)</div><div class="value">${d.disease}</div></div>
          </div>
          <div class="card mt">
            <div class="card-head"><h2>Preview</h2><span class="meta">first ${d.preview.length} of ${d.rows} rows · visible only in this hospital</span></div>
            <div style="overflow-x:auto"><table class="mono">
              <tr>${cols.map(c => `<th class="num">${c}</th>`).join("")}</tr>
              ${d.preview.map(r => `<tr>${cols.map(c => `<td class="num">${r[c] === null ? '<span class="muted">?</span>' : esc(r[c])}</td>`).join("")}</tr>`).join("")}
            </table></div>
          </div>` : ""}
        </div>
        <div>
          ${invitationCard(pending, d.has_data)}
          ${d.has_data ? `<div class="card mt quality"><h2>Data quality</h2>
            ${qualityItems(d).map(([cls, i, t]) => `<div><span class="i ${cls}">${i}</span><span>${t}</span></div>`).join("")}</div>` : ""}
        </div>
      </div>`;
    const drop = $("#drop");
    drop.ondragover = ev => { ev.preventDefault(); drop.classList.add("over"); };
    drop.ondragleave = () => drop.classList.remove("over");
    drop.ondrop = ev => {
      ev.preventDefault(); drop.classList.remove("over");
      if (ev.dataTransfer.files[0]) upload(ev.dataTransfer.files[0]);
    };
  };
  dataCache = null;
  poll(draw, 2500);
}

$("#file").onchange = ev => {
  const f = ev.target.files[0];
  ev.target.value = "";
  if (f) upload(f);
};

async function upload(file) {
  try {
    const d = await api("/api/data", { method: "POST", body: await file.arrayBuffer(),
      headers: { "Content-Type": "text/csv", "X-Filename": file.name } });
    toast(`Uploaded ${file.name}: ${d.rows} patients`);
    dataCache = null;
    route();
  } catch (err) { toast(err.message, true); }
}

async function deleteData() {
  if (!window.confirm("Delete local patient data from this node?")) return;
  try {
    await api("/api/data", { method: "DELETE" });
    toast("Local data deleted");
    dataCache = null;
    route();
  } catch (err) { toast(err.message, true); }
}

// ------------------------------------------------------------- experiments
function renderExperiments() {
  poll(async () => {
    const d = await api("/api/data");
    await refreshGlobals();
    const pending = invitations.filter(i => i.status === "inviting" && i.my_invitation === "pending");
    const others = invitations.filter(i => !pending.includes(i));
    view.innerHTML = `
      <h1>Experiments</h1>
      <p class="subtitle">Invitations from the federation and the experiments this hospital took part in.</p>
      ${pending.length ? `<div class="grid g2">${pending.map(p => invitationCard(p, d.has_data)).join("")}</div>` : ""}
      ${others.map(e => {
        const series = [
          { cls: "line", values: e.my_history.map(h => ({ x: h.round, y: h.mine?.accuracy })) },
          { cls: "line2", values: e.my_history.map(h => ({ x: h.round, y: h.global?.accuracy })) },
        ];
        const last = e.my_history.length ? e.my_history[e.my_history.length - 1] : null;
        return `<div class="card mt">
          <div class="card-head"><div><h2>${esc(e.name)} · ${esc(MODEL_LABEL[e.model_type])}</h2>
            <div class="muted small" style="margin-top:4px">${esc(invParams(e))} · created ${fmt.datetime(e.created_at)}</div></div>
            <div style="display:flex;gap:6px;align-items:center">${statusPill(e.status)}
              ${{ accepted: '<span class="pill green">Joined</span>', declined: '<span class="pill red">Declined</span>',
                  expired: '<span class="pill">Not joined</span>', pending: '<span class="pill amber">Pending</span>' }[e.my_invitation] || ""}</div></div>
          ${e.my_invitation === "accepted" && e.my_history.length ? `
          <div class="grid g2" style="align-items:start">
            <div class="chart">${lineChart(series)}
              <div class="small muted"><span style="color:var(--accent)">━</span> accuracy on this hospital's test set &nbsp; <span>┅</span> global accuracy</div></div>
            <table>
              <tr><th>Metric (round ${last.round})</th><th class="num">This hospital</th><th class="num">Federation</th></tr>
              ${["accuracy", "auc", "f1", "sensitivity", "loss"].map(k => `<tr><td>${k === "auc" ? "AUC" : k[0].toUpperCase() + k.slice(1)}</td>
                <td class="num">${fmt.n3(last.mine?.[k])}</td><td class="num">${fmt.n3(last.global?.[k])}</td></tr>`).join("")}
              <tr><td>Test patients</td><td class="num">${last.mine?.num_samples ?? "—"}</td><td class="num">${last.global?.num_samples ?? "—"}</td></tr>
            </table>
          </div>` : e.my_invitation === "accepted"
            ? `<div class="muted">${e.status === "inviting" ? "Waiting for the other hospitals to answer." : `Status: ${esc(e.my_status || "—")}`}</div>`
            : `<div class="muted">This hospital did not take part.</div>`}
        </div>`;
      }).join("")}
      ${!invitations.length ? `<div class="card"><div class="empty">No invitations yet.</div></div>` : ""}`;
  }, 2000);
}

// ------------------------------------------------------------- model & prediction
const FIELD_HELP = {
  age: ["Age", "years", 54], sex: ["Sex", "1 = male, 0 = female", 1], cp: ["Chest pain type", "1–4", 4],
  trestbps: ["Resting blood pressure", "mm Hg", 130], chol: ["Cholesterol", "mg/dl", 240],
  fbs: ["Fasting blood sugar > 120", "1 = yes, 0 = no", 0], restecg: ["Resting ECG", "0–2", 0],
  thalach: ["Max heart rate", "bpm", 150], exang: ["Exercise angina", "1 = yes, 0 = no", 0],
  oldpeak: ["ST depression", "oldpeak", 1.0], slope: ["ST slope", "1–3", 2], ca: ["Major vessels", "0–3", 0],
  thal: ["Thalassemia", "3, 6 or 7", 3],
};

async function renderModel() {
  stopPoll();
  const models = await api("/api/models");
  if (!selectedModel || !models.find(m => m.experiment_id === selectedModel)) selectedModel = models[0]?.experiment_id;
  const m = models.find(x => x.experiment_id === selectedModel);
  view.innerHTML = `
    <h1>Model &amp; prediction</h1>
    <p class="subtitle">Global models published by the federation. Predictions run locally — patient values never leave this node.</p>
    ${!models.length ? `<div class="card"><div class="empty">No model has been published yet. The admin publishes the final model of an experiment.</div></div>` : `
    <div class="grid side">
      <div>
        <div class="card">
          <div class="card-head"><h2>Received models</h2><span class="meta">${models.length} available</span></div>
          <table><tr><th>Experiment</th><th>Method</th><th class="num">Round</th><th class="num">Global accuracy</th><th class="num">AUC</th><th>Received</th><th></th></tr>
          ${models.map(x => `<tr ${x.experiment_id === selectedModel ? 'style="background:var(--accent-soft)"' : ""}>
            <td class="strong">${esc(x.name)}</td><td>${esc(x.model_label)}</td><td class="num">${x.round}</td>
            <td class="num">${fmt.n3(x.accuracy)}</td><td class="num">${fmt.n2(x.auc)}</td><td class="muted">${fmt.datetime(x.received_at)}</td>
            <td class="num">${x.experiment_id === selectedModel ? '<span class="pill green">Selected</span>' : `<button class="btn small" onclick="selectedModel='${x.experiment_id}';route()">Use</button>`}</td></tr>`).join("")}
          </table>
        </div>
        <form class="card mt" id="pf">
          <div class="card-head"><h2>Predict for a patient</h2><span class="meta">leave a field empty if the value is unknown</span></div>
          <div class="form-grid">${Object.entries(FIELD_HELP).map(([k, [label, help, def]]) => `
            <div class="field"><label>${label} <code>${k}</code></label><input name="${k}" type="number" step="any" value="${def}"><div class="help">${help}</div></div>`).join("")}</div>
          <div class="btn-row mt"><button class="btn primary" type="submit">Predict</button></div>
        </form>
      </div>
      <div>
        <div class="card" id="result"><h2>Prediction</h2><div class="muted" style="margin-top:10px">Fill in the patient values and press Predict.</div></div>
        <div class="card mt" id="localeval"><h2>On this hospital's test set</h2><div class="muted" style="margin-top:10px">Evaluating…</div></div>
      </div>
    </div>`}`;
  if (!m) return;
  $("#pf").onsubmit = async ev => {
    ev.preventDefault();
    const features = {};
    for (const k of Object.keys(FIELD_HELP)) {
      const v = ev.target[k].value.trim();
      features[k] = v === "" ? null : Number(v);
    }
    try {
      const r = await api(`/api/models/${selectedModel}/predict`, { method: "POST", json: { features } });
      $("#result").innerHTML = `<h2>Prediction</h2>
        <div class="muted small" style="margin-top:10px">Probability of heart disease</div>
        <div class="prob">${Math.round(r.probability * 100)}%</div>
        <div class="meter"><div style="width:${r.probability * 100}%;background:${r.prediction ? "var(--red)" : "var(--green)"}"></div></div>
        <div style="margin-top:8px">${r.prediction ? '<span class="pill red">Heart disease likely (num ≥ 1)</span>' : '<span class="pill green">Healthy likely (num = 0)</span>'}</div>
        <div class="muted small" style="margin-top:12px">${esc(m.name)} · ${esc(m.model_label)} · round ${m.round}. Decision support only.</div>`;
    } catch (err) { toast(err.message, true); }
  };
  try {
    const e = await api(`/api/models/${selectedModel}/evaluate`);
    $("#localeval").innerHTML = `<h2>On this hospital's test set</h2>
      <table class="mt"><tr><td>Accuracy</td><td class="num strong">${fmt.n3(e.accuracy)}</td></tr>
      <tr><td>AUC</td><td class="num">${fmt.n2(e.auc)}</td></tr><tr><td>F1</td><td class="num">${fmt.n3(e.f1)}</td></tr>
      <tr><td>Sensitivity</td><td class="num">${fmt.n3(e.sensitivity)}</td></tr>
      <tr><td>Confusion (TN / FP / FN / TP)</td><td class="num">${e.tn} / ${e.fp} / ${e.fn} / ${e.tp}</td></tr>
      <tr><td>Test patients</td><td class="num">${e.num_samples}</td></tr></table>`;
  } catch (err) {
    $("#localeval").innerHTML = `<h2>On this hospital's test set</h2><div class="muted" style="margin-top:10px">${esc(err.message)}</div>`;
  }
}

refreshGlobals();
const route = router([
  [/^\/overview$/, renderOverview],
  [/^\/data$/, renderData],
  [/^\/experiments$/, renderExperiments],
  [/^\/model$/, renderModel],
], "/data");
