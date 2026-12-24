// Small shared helpers for the admin and hospital UIs (no framework).
const $ = (sel, root = document) => root.querySelector(sel);

function esc(v) {
  return String(v ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function api(path, opts = {}) {
  const init = { method: opts.method || "GET", headers: { ...(opts.headers || {}) } };
  if (opts.json !== undefined) {
    init.body = JSON.stringify(opts.json);
    init.headers["Content-Type"] = "application/json";
  } else if (opts.body !== undefined) {
    init.body = opts.body;
  }
  const res = await fetch(path, init);
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!res.ok) throw new Error((data && data.detail) || res.statusText);
  return data;
}

let toastTimer;
function toast(msg, isErr = false) {
  let el = $("#toast");
  if (!el) { el = document.createElement("div"); el.id = "toast"; document.body.appendChild(el); }
  el.textContent = msg;
  el.className = "show" + (isErr ? " err" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.className = ""), 3500);
}

const fmt = {
  n3: v => (v === null || v === undefined ? "—" : Number(v).toFixed(3)),
  n2: v => (v === null || v === undefined ? "—" : Number(v).toFixed(2)),
  pct: v => (v === null || v === undefined ? "—" : Math.round(v * 100) + "%"),
  time: ts => (ts ? new Date(ts * 1000).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" }) : "—"),
  datetime: ts => (ts ? new Date(ts * 1000).toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" }) : "—"),
  ago: (ts, now = Date.now() / 1000) => {
    if (!ts) return "never";
    const s = Math.max(0, Math.round(now - ts));
    if (s < 60) return `${s} s ago`;
    if (s < 3600) return `${Math.floor(s / 60)} min ago`;
    return `${Math.floor(s / 3600)} h ago`;
  },
  clock: secs => {
    secs = Math.max(0, Math.round(secs));
    return `${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, "0")}`;
  },
};

// Line chart. series: [{values:[{x,y}], cls}], best: {x,y,label}
function lineChart(series, { yMin, yMax, best, xLabelEnd } = {}) {
  const W = 440, H = 220, L = 26, R = 12, T = 14, B = 22;
  const all = series.flatMap(s => s.values).filter(p => p.y !== null && p.y !== undefined);
  if (!all.length) return `<div class="empty">No rounds evaluated yet</div>`;
  const xs = all.map(p => p.x);
  const x0 = Math.min(...xs), x1 = Math.max(Math.max(...xs), x0 + 1);
  let lo = yMin ?? Math.min(...all.map(p => p.y)), hi = yMax ?? Math.max(...all.map(p => p.y));
  if (yMin === undefined) lo = Math.floor(lo * 10) / 10;
  if (yMax === undefined) hi = Math.ceil(hi * 10) / 10;
  if (hi - lo < 0.1) hi = lo + 0.1;
  const sx = x => L + ((x - x0) / (x1 - x0)) * (W - L - R);
  const sy = y => T + (1 - (y - lo) / (hi - lo)) * (H - T - B);
  const ticks = [];
  const step = (hi - lo) / 3;
  for (let i = 0; i <= 3; i++) ticks.push(lo + i * step);
  let svg = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">`;
  for (const t of ticks) {
    svg += `<line class="gridline" x1="${L}" x2="${W - R}" y1="${sy(t)}" y2="${sy(t)}"/>`;
    svg += `<text class="axis" x="0" y="${sy(t) + 3}">${t.toFixed(t >= 10 ? 0 : 2).replace(/0$/, "")}</text>`;
  }
  svg += `<text class="axis" x="${sx(x0)}" y="${H - 4}" text-anchor="middle">${x0}</text>`;
  svg += `<text class="axis" x="${sx(x1)}" y="${H - 4}" text-anchor="middle">${xLabelEnd ?? x1}</text>`;
  for (const s of series) {
    const pts = s.values.filter(p => p.y !== null && p.y !== undefined);
    if (!pts.length) continue;
    if (pts.length === 1) {
      svg += `<circle cx="${sx(pts[0].x)}" cy="${sy(pts[0].y)}" r="3" fill="currentColor" class="${s.cls}"/>`;
    }
    svg += `<polyline class="${s.cls}" points="${pts.map(p => `${sx(p.x)},${sy(p.y)}`).join(" ")}"/>`;
  }
  if (best && best.y !== null && best.y !== undefined) {
    const bx = sx(best.x), by = sy(best.y);
    svg += `<circle class="best" cx="${bx}" cy="${by}" r="5"/>`;
    svg += `<text class="best-label" x="${Math.min(Math.max(bx, 40), W - 40)}" y="${by - 10}" text-anchor="middle">${esc(best.label)}</text>`;
  }
  return svg + "</svg>";
}

function statusPill(status) {
  const map = {
    running: ["green", "Running"], paused: ["amber", "Paused"], inviting: ["blue", "Waiting for hospitals"],
    finished: ["green", "Finished"], stopped: ["", "Stopped"], failed: ["red", "Failed"],
  };
  const [cls, label] = map[status] || ["", status];
  return `<span class="pill dot ${cls}">${esc(label)}</span>`;
}

function clientPill(status) {
  const s = status || "—";
  let cls = "";
  if (/received|accepted|finished/i.test(s)) cls = "green";
  else if (/training|evaluating|computing|uploading/i.test(s)) cls = "blue";
  else if (/downloading|invited|waiting/i.test(s)) cls = "amber";
  else if (/timed out|declined|error|offline/i.test(s)) cls = "red";
  return `<span class="pill ${cls}">${esc(s)}</span>`;
}

// Simple hash router: routes = [[regex, handler(match)]]
function router(routes, fallback) {
  function run() {
    const h = location.hash.slice(1) || fallback;
    for (const [re, fn] of routes) {
      const m = h.match(re);
      if (m) { fn(m); break; }
    }
    document.querySelectorAll(".nav a").forEach(a => {
      const key = a.getAttribute("href").slice(1);
      a.classList.toggle("active", h === key || h.startsWith(key + "/"));
    });
  }
  window.addEventListener("hashchange", run);
  run();
  return run;
}
