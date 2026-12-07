/* ==========================================================================
   Training monitor: polls /events every 2 s, rebuilds the run's state from the
   events (see credit_scoring/tracking.py for their types) and renders it.
   Uses the helpers of charts.js.
   ========================================================================== */
"use strict";

/* --------------------------------------------------------------------------
   1. Constants and formatting
   -------------------------------------------------------------------------- */
const POLL_MS = 2000;
const DATA_STAGES = [
  { id: "download", label: "Download" },
  { id: "ingest",   label: "CSV to Parquet" },
  { id: "features", label: "Feature engineering" },
  { id: "split",    label: "Train / valid / test" },
];
const MODEL_NAMES = {
  scorecard: "Scorecard", lightgbm: "LightGBM", xgboost: "XGBoost", catboost: "CatBoost",
  neural_net: "Neural net", tabm: "TabM", ebm: "EBM", blend: "Blend",
};
const MODEL_KINDS = {
  scorecard: "points table, WoE + logistic",
  lightgbm: "gradient-boosted trees",
  xgboost: "gradient-boosted trees",
  catboost: "gradient-boosted trees",
  neural_net: "multi-layer perceptron",
  tabm: "ensemble of perceptrons (ICLR 2025)",
  ebm: "explainable boosting machine",
  blend: "weighted log-odds of every model",
};
const STATUS_TEXT = { pending: "Pending", running: "Running", waiting: "Waiting", done: "Done", failed: "Failed" };
const STATUS_ICON = { pending: "", running: "", waiting: "!", done: "✓", failed: "✕" };

const modelName = key => MODEL_NAMES[key] || key;
const modelColor = key => css(`--${key}`) || css("--context");
const EPOCH_MODELS = ["neural_net", "tabm"];  // trained by epochs, not trees
const iterationUnit = key => (EPOCH_MODELS.includes(key) ? "epoch" : "tree");  // one step of a learning curve
const fmtInt = v => Math.round(v).toLocaleString("en-US");
const fmtPct = (v, digits = 1) => (v * 100).toFixed(digits) + "%";
const fmtFixed = digits => v => v.toFixed(digits);
const fmtClock = t => new Date(t * 1000).toLocaleTimeString("en-GB");

function fmtDuration(seconds) {
  if (seconds == null || !isFinite(seconds)) return "–";
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s`;
  return `${Math.floor(s / 3600)} h ${String(Math.floor((s % 3600) / 60)).padStart(2, "0")} min`;
}

/* --------------------------------------------------------------------------
   2. State, rebuilt from the event stream
   -------------------------------------------------------------------------- */
function freshState() {
  return {
    run: "", offset: 0, connected: true,     // polling position
    runStart: null, lastEvent: null,          // unix times
    plan: null,                               // models the training step will fit
    stages: {},                               // stage id -> {status, start, seconds, error, note, url}
    progress: {},                             // stage id -> last progress event
    iterations: {},                           // model -> learning-curve points
    models: {},                               // model -> its "model" event (metrics, calibration...)
    memory: [],                               // [minutes since start, MB]
    logs: [],
  };
}
let state = freshState();

function applyEvent(ev) {
  if (state.runStart === null) state.runStart = ev.t;
  state.lastEvent = ev.t;
  if (ev.rss_mb != null) addMemoryPoint((ev.t - state.runStart) / 60, ev.rss_mb);

  switch (ev.type) {
    case "run":       state.runStart = ev.t; break;
    case "plan":      state.plan = ev.models; break;
    case "stage":     applyStageEvent(ev); break;
    case "progress":  state.progress[ev.stage] = ev; break;
    case "iteration": (state.iterations[ev.model] ||= []).push(ev); break;
    case "model":     state.models[ev.model] = ev; break;
    case "log":
      state.logs.push(ev);
      if (state.logs.length > 400) state.logs.splice(0, state.logs.length - 400);
      break;
  }
}

function applyStageEvent(ev) {
  const s = state.stages[ev.stage] || (state.stages[ev.stage] = {});
  const restarting = ev.status === "running" && s.status !== "waiting";
  if (restarting) {  // a new attempt: forget the previous one
    Object.assign(s, { start: ev.t, seconds: null, error: null });
    delete state.progress[ev.stage];
    delete state.iterations[ev.stage];
    delete state.models[ev.stage];
  }
  Object.assign(s, { status: ev.status, note: ev.note, url: ev.url });
  if (ev.seconds != null) s.seconds = ev.seconds;
  if (ev.error) s.error = ev.error;
}

function addMemoryPoint(minute, mb) {
  state.memory.push([minute, mb]);
  if (state.memory.length > 3000) state.memory = state.memory.filter((_, i) => i % 2 === 0);  // thin out
}

/* --------------------------------------------------------------------------
   3. Polling
   -------------------------------------------------------------------------- */
async function poll() {
  try {
    const url = `events?offset=${state.offset}&run=${encodeURIComponent(state.run)}`;
    const data = await (await fetch(url, { cache: "no-store" })).json();
    if (data.reset) state = freshState();  // a new run started
    Object.assign(state, { connected: true, run: data.run, offset: data.offset });
    data.events.forEach(applyEvent);
    if (data.events.length || data.reset) renderAll();
  } catch (err) {
    state.connected = false;
  }
  renderClock();
  setTimeout(poll, POLL_MS);
}

/* --------------------------------------------------------------------------
   4. Derived values
   -------------------------------------------------------------------------- */
const plannedModels = () => state.plan || Object.keys(MODEL_NAMES);
const trainedModels = () => plannedModels().filter(key => state.models[key]);
const stageStatus = id => (state.stages[id] || {}).status || "pending";
const lastIteration = model => (state.iterations[model] || []).slice(-1)[0];

/** The data steps then one step per model; steps before the first one this run executed are hidden */
function visibleStages() {
  const all = [...DATA_STAGES, ...plannedModels().map(id => ({ id, label: modelName(id) }))];
  const first = all.findIndex(s => state.stages[s.id]);
  return first < 0 ? all : all.slice(first);
}

function currentStage() {
  const stages = visibleStages();
  return stages.find(s => ["running", "waiting"].includes(stageStatus(s.id)))
      || stages.find(s => stageStatus(s.id) === "failed");
}

function runStatus() {
  if (!Object.keys(state.stages).length) return "pending";
  const statuses = visibleStages().map(s => stageStatus(s.id));
  for (const status of ["failed", "waiting", "running"]) if (statuses.includes(status)) return status;
  return statuses.every(s => s === "done") ? "done" : "running";  // else: between two steps
}

function progressText(id) {
  const p = state.progress[id];
  if (!p) return "";
  return p.total ? `${fmtInt(p.done)} / ${fmtInt(p.total)} ${p.unit}` : `${fmtInt(p.done)} ${p.unit}`;
}

/** Best model by validation AUC (never chosen on test) */
function bestModel(filter = () => true) {
  let best = null;
  for (const key of trainedModels().filter(filter)) {
    if (!best || state.models[key].valid.auc > state.models[best].valid.auc) best = key;
  }
  return best;
}

/* --------------------------------------------------------------------------
   5. Header, banner, tiles, pipeline
   -------------------------------------------------------------------------- */
function statusPill(status, text) {
  return el("span", { class: "pill" },
    el("span", { class: `icon ${status}`, "aria-hidden": "true" }, STATUS_ICON[status]),
    text || STATUS_TEXT[status]);
}

function renderClock() {
  const status = runStatus();
  const now = Date.now() / 1000;
  const end = status === "done" || status === "failed" ? state.lastEvent : now;
  $("t-elapsed").textContent = state.runStart ? fmtDuration(end - state.runStart) : "–";
  $("updated").textContent = !state.connected ? "· Dashboard server not reachable"
    : state.lastEvent ? `· last event ${fmtDuration(now - state.lastEvent)} ago`
    : "· waiting for the first event (start make run)";
  renderStages();  // running steps tick every second
}

function renderHeader() {
  const words = { pending: "No run yet", running: "Running", waiting: "Waiting for Kaggle", done: "Finished", failed: "Failed" };
  const status = runStatus();
  $("run-status").replaceChildren(statusPill(status, words[status]));
  $("t-started").textContent = state.runStart ? `started at ${fmtClock(state.runStart)}` : " ";
  renderBanner();
}

/** Banner for the two situations that need the user: a failed step, or Kaggle rules to accept */
function renderBanner() {
  const banner = $("banner");
  const failed = Object.entries(state.stages).find(([, s]) => s.status === "failed");
  const waiting = Object.entries(state.stages).find(([, s]) => s.status === "waiting");
  banner.replaceChildren();
  if (failed) {
    const [id, s] = failed;
    const label = visibleStages().find(x => x.id === id)?.label || id;
    banner.append(statusPill("failed", `${label} failed`), el("span", {}, s.error || "see the log below"));
  } else if (waiting) {
    const [, s] = waiting;
    const isKaggle = s.url && s.url.startsWith("https://www.kaggle.com/");
    const link = isKaggle ? el("a", { href: s.url, target: "_blank", rel: "noopener" }, "Open the rules page") : null;
    banner.append(statusPill("waiting", s.note || "Waiting"), el("span", {}, "The download retries every 30 s."), link);
  }
  banner.hidden = !banner.childNodes.length;
}

function renderTiles() {
  const current = currentStage();
  $("t-stage").textContent = current ? current.label : runStatus() === "done" ? "Finished" : "–";
  $("t-stage-note").textContent = current ? (progressText(current.id) || STATUS_TEXT[stageStatus(current.id)]) : " ";

  const training = plannedModels().find(key => stageStatus(key) === "running" && lastIteration(key));
  $("t-models").textContent = state.plan || trainedModels().length ? `${trainedModels().length} / ${plannedModels().length}` : "–";
  $("t-models-note").textContent = training ? `${modelName(training)} at ${iterationUnit(training)} ${fmtInt(lastIteration(training).iteration)}` : " ";

  const best = bestModel();
  $("t-best").textContent = best ? modelName(best) : "–";
  $("t-best-note").textContent = best
    ? `valid AUC ${state.models[best].valid.auc.toFixed(4)} · test ${state.models[best].test.auc.toFixed(4)}` : " ";

  const memory = state.memory[state.memory.length - 1];
  $("t-mem").textContent = memory ? `${fmtInt(memory[1])} MB` : "–";
  $("t-mem-note").textContent = memory ? `peak ${fmtInt(Math.max(...state.memory.map(p => p[1])))} MB this run` : " ";
}

function renderStages() {
  const now = Date.now() / 1000;
  $("stages").replaceChildren(...visibleStages().map(stage => {
    const s = state.stages[stage.id] || {};
    const status = s.status || "pending";
    const iteration = lastIteration(stage.id);
    let detail = STATUS_TEXT[status];
    if (status === "done") detail = `Done in ${fmtDuration(s.seconds)}`;
    if (status === "failed") detail = `Failed after ${fmtDuration(s.seconds)}`;
    if (status === "running" || status === "waiting") {
      const inside = iteration ? `${iterationUnit(stage.id)} ${fmtInt(iteration.iteration)}` : progressText(stage.id);
      detail = [STATUS_TEXT[status], inside, fmtDuration(now - s.start)].filter(Boolean).join(" · ");
    }
    const p = state.progress[stage.id];
    const meter = status === "running" && p && p.total
      ? el("div", { class: "meter", role: "progressbar", "aria-valuemin": "0", "aria-valuemax": String(p.total), "aria-valuenow": String(p.done) },
          el("div", { style: { width: `${Math.min(100, (100 * p.done) / p.total)}%` } }))
      : null;
    return el("li", { class: "stage" },
      el("span", { class: `icon ${status}`, "aria-hidden": "true" }, STATUS_ICON[status]),
      el("span", { class: "name" }, stage.label),
      el("span", { class: "detail" }, detail),
      meter);
  }));
}

/* --------------------------------------------------------------------------
   6. Leaderboard
   -------------------------------------------------------------------------- */
function renderLeaderboard() {
  const models = trainedModels();
  if (!models.length) {
    $("board").replaceChildren(el("div", { class: "empty" }, "No model trained yet."));
    return;
  }
  const { valid, test } = state.models[models[0]];
  $("board-sub").textContent = `Validation: ${fmtInt(valid.n)} applicants (${fmtPct(valid.default_rate, 2)} defaulted). `
                             + `Test: ${fmtInt(test.n)} applicants never used for training or model choice.`;

  const m = key => state.models[key];
  const maxGini = Math.max(...models.map(key => m(key).test.gini));
  const giniBar = (value, key) => el("span", { class: "cellbar" },
    el("span", { class: "bar", style: { width: `${Math.max(2, (90 * value) / maxGini)}px`, background: modelColor(key) } }),
    value.toFixed(4));

  // [header, value of a model, format, better: +1 higher / -1 lower / 0 no "best"]
  const columns = [
    ["Valid AUC",         key => m(key).valid.auc,                     fmtFixed(4), +1],
    ["Valid Gini",        key => m(key).valid.gini,                    fmtFixed(4), +1],
    ["Valid KS",          key => m(key).valid.ks,                      fmtFixed(4), +1],
    ["Brier",             key => m(key).valid.brier,                   fmtFixed(5), -1],
    ["ECE",               key => m(key).valid.ece,                     fmtFixed(4), -1],
    ["Test AUC",          key => m(key).test.auc,                      fmtFixed(4), +1],
    ["Test Gini",         key => m(key).test.gini,                     giniBar,     +1],
    ["Train − valid AUC", key => m(key).train.auc - m(key).valid.auc,  fmtFixed(4), -1],
    ["Inputs",            key => m(key).n_inputs,                      fmtInt,      0],
    ["Trees / epochs",    key => m(key).best_iteration,                v => (v == null ? "–" : fmtInt(v)), 0],
    ["Time",              key => m(key).seconds,                       fmtDuration, 0],
  ];

  const header = el("tr", {}, el("th", {}, "Model"), ...columns.map(([title]) => el("th", {}, title)));
  const rows = models.map(key => el("tr", {},
    el("td", {},
      el("span", { class: "swatch", style: { background: modelColor(key) } }),
      modelName(key),
      el("span", { class: "hint" }, modelHint(key))),
    ...columns.map(([, value, format, better]) => {
      const values = models.map(value);
      const bestValue = better > 0 ? Math.max(...values) : Math.min(...values);
      const isBest = better !== 0 && models.length > 1 && value(key) === bestValue;
      return el("td", { class: isBest ? "best" : "" }, format(value(key), key));
    })));
  $("board").replaceChildren(el("table", {}, el("thead", {}, header), el("tbody", {}, ...rows)));
}

/** One line under a model's name: what it is (for the blend: its weights) */
function modelHint(key) {
  const weights = state.models[key]?.weights;
  if (!weights) return MODEL_KINDS[key] || "";
  return Object.entries(weights)
    .sort((a, b) => b[1] - a[1])
    .map(([name, weight]) => `${modelName(name)} ${weight > 0 ? "+" : ""}${weight.toFixed(2)}`)
    .join(" · ");
}

/* --------------------------------------------------------------------------
   7. Learning curves, calibration, drivers, memory, log
   -------------------------------------------------------------------------- */
function renderLearningCurves() {
  const withCurve = plannedModels().filter(key => state.iterations[key]?.length);
  drawCurves(withCurve.filter(key => iterationUnit(key) === "tree"), {
    unit: "trees", headX: x => `${fmtInt(x)} trees`, tableEvery: 100,
    empty: "The curves appear when the first boosting model starts training.",
  });
  drawCurves(withCurve.filter(key => iterationUnit(key) === "epoch"), {
    unit: "epochs", headX: x => `epoch ${x}`, tableEvery: 1,
    empty: "The curves appear when the network starts training.",
  });
  $("curves-epochs").hidden = !plannedModels().some(key => EPOCH_MODELS.includes(key));
}

/** Validation AUC and log loss of these models, by number of trees (or epochs), with table views */
function drawCurves(models, { unit, headX, tableEvery, empty }) {
  const curve = (key, metric) => {
    const points = state.iterations[key].map(p => [p.iteration, p[metric]]);
    const kept = state.models[key]?.best_iteration;  // the dot: what early stopping kept
    const mark = kept ? points.reduce((b, p) => (Math.abs(p[0] - kept) < Math.abs(b[0] - kept) ? p : b)) : null;
    return { name: modelName(key), color: modelColor(key), points, mark };
  };
  const common = { fmtX: fmtInt, fmtY: fmtFixed(3), fmtTip: fmtFixed(4), xTitle: `Number of ${unit}`, endLabels: true, headX, empty };
  lineChart($(`chart-auc-${unit}`), { ...common, label: `Validation AUC by number of ${unit}`, series: models.map(k => curve(k, "auc")) });
  lineChart($(`chart-loss-${unit}`), { ...common, label: `Validation log loss by number of ${unit}`, series: models.map(k => curve(k, "logloss")) });

  // Table views: one row every `tableEvery` trees (or epochs)
  const table = metric => {
    const allIterations = models.flatMap(k => state.iterations[k].map(p => p.iteration));
    const iterations = [...new Set(allIterations)].filter(i => i % tableEvery === 0).sort((a, b) => a - b);
    const title = unit[0].toUpperCase() + unit.slice(1);
    return dataTable([title, ...models.map(modelName)], iterations.map(i => [
      fmtInt(i),
      ...models.map(k => {
        const p = state.iterations[k].find(q => q.iteration === i);
        return p ? p[metric].toFixed(4) : "–";
      }),
    ]));
  };
  $(`table-auc-${unit}`).replaceChildren(table("auc"));
  $(`table-loss-${unit}`).replaceChildren(table("logloss"));
}

function renderCalibration() {
  const best = bestModel(key => key !== "scorecard");
  const models = ["scorecard", best].filter(key => key && state.models[key]);
  const series = models.map(key => ({
    name: modelName(key), color: modelColor(key),
    points: state.models[key].calibration.map(r => [r.mean_pd, r.default_rate]),
  }));
  const top = niceTicks(0, Math.max(0.05, ...series.flatMap(s => s.points.flat())), 4).slice(-1)[0];

  lineChart($("chart-calib"), {
    label: "Calibration: predicted PD against observed default rate", series, height: 260,
    fmtX: v => fmtPct(v, 0), fmtY: v => fmtPct(v, 0), xTitle: "Mean predicted PD of the group",
    xDomain: [0, top], yDomain: [0, top], diagonal: true, markers: true, hover: "points",
    empty: "Appears when the first model has been evaluated.",
    pointHead: (s, p, i) => `${s.name} · group ${i + 1} of 10`,
    pointRows: (s, p) => [
      { color: s.color, value: fmtPct(p[0], 2), name: "predicted PD" },
      { color: s.color, value: fmtPct(p[1], 2), name: "observed default rate" },
    ],
  });
  const rows = models.flatMap(key => state.models[key].calibration.map(r =>
    [modelName(key), String(r.bucket), fmtInt(r.n), fmtPct(r.mean_pd, 2), fmtPct(r.default_rate, 2)]));
  $("table-calib").replaceChildren(dataTable(["Model", "Group", "Applicants", "Predicted PD", "Observed"], rows));
}

function renderDrivers() {
  const best = bestModel(key => key !== "scorecard" && state.models[key].top_features.length);
  const models = ["scorecard", best].filter(key => key && state.models[key]);
  if (!models.length) {
    $("features").replaceChildren(el("div", { class: "empty" }, "Appears when the first model has been trained."));
    return;
  }
  $("features").replaceChildren(...models.map(key => {
    const model = state.models[key];
    const top = model.top_features.slice(0, 10);
    const max = Math.max(...top.map(f => f.value)) || 1;
    const format = key === "scorecard" ? fmtFixed(3) : v => fmtPct(v, 1);
    return el("div", {},
      el("h3", {}, `${modelName(key)} · ${model.top_features_label}`),
      el("div", { class: "bars" }, ...top.flatMap(f => [
        el("span", { class: "fname", title: f.feature }, f.feature),
        el("span", { class: "track" },
          el("span", { class: "bar", style: { width: `${Math.max(1, (78 * f.value) / max)}%`, background: modelColor(key) } }),
          el("span", { class: "val" }, format(f.value))),
      ])));
  }));
}

function renderMemory() {
  // x unit follows the length of the run: seconds, tenths of minutes, then minutes
  const span = state.memory.length ? state.memory[state.memory.length - 1][0] : 0;
  const fmtX = span < 2 ? v => `${Math.round(v * 60)} s` : span < 20 ? v => `${+v.toFixed(1)} min` : v => `${Math.round(v)} min`;
  lineChart($("chart-mem"), {
    label: "Process memory over time", series: [{ name: "Memory", color: css("--context"), points: state.memory }],
    fmtX, fmtY: fmtInt, fmtTip: v => `${fmtInt(v)} MB`, area: true, height: 200,
    yDomain: [0, Math.max(1, ...state.memory.map(p => p[1])) * 1.05],  // memory starts at zero
    headX: x => `${fmtDuration(x * 60)} after start`, empty: "No measurement yet.",
  });
}

function renderLog() {
  const pre = $("log");
  const atBottom = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 30;
  pre.replaceChildren(...state.logs.slice(-150).map(ev => {
    const isWarning = ev.level === "WARNING" || ev.level === "ERROR";
    const logger = String(ev.logger || "").replace(/^credit_scoring\./, "").replace(/^__main__$/, "main");
    return el("div", { class: isWarning ? "warn" : "" },
      `${fmtClock(ev.t)}  ${isWarning ? ev.level + "  " : ""}${logger}: ${ev.message}`);
  }));
  if (atBottom) pre.scrollTop = pre.scrollHeight;
}

/* --------------------------------------------------------------------------
   8. Start
   -------------------------------------------------------------------------- */
function renderAll() {
  renderHeader();
  renderTiles();
  renderStages();
  renderLeaderboard();
  renderLearningCurves();
  renderCalibration();
  renderDrivers();
  renderMemory();
  renderLog();
}

window.addEventListener("resize", renderAll);
renderAll();
poll();
setInterval(() => { renderClock(); renderTiles(); }, 1000);
