// Dataset Lab frontend. Talks to the FastAPI backend (see API_CONTRACT.md).

// Same origin when FastAPI serves the page; otherwise (e.g. Live Server) use port 8000.
const API = location.port === "8000" ? "" : "http://localhost:8000";
const MAX_MB = 25; // must match MAX_BYTES in backend/utils/file_handlers.py
const COLORS = ["#5b3fd6", "#a28ff0", "#2bb5c9", "#e06aa8", "#f0a030", "#3aa66a", "#6b7bd6", "#c05050"];

const TYPES = {
  image: {
    accept: ".zip,.png,.jpg,.jpeg,.webp,.bmp",
    help: "ZIP with one folder per class, or a single image",
    techniques: {
      rotate: "Rotate", hflip: "Flip horizontal", vflip: "Flip vertical", zoom: "Zoom",
      translate: "Shift", brightness: "Brightness", contrast: "Contrast", noise: "Noise",
    },
    defaults: ["rotate", "hflip", "brightness"],
  },
  audio: {
    accept: ".zip,.wav,.mp3,.ogg,.flac",
    help: "ZIP with one folder per class, or a single clip",
    techniques: {
      noise_addition: "Add noise", time_stretching: "Time stretch", pitch_shifting: "Pitch shift",
      volume_adjustment: "Volume", time_shifting: "Time shift", speed_adjustment: "Speed",
      normalization: "Normalize",
    },
    defaults: ["noise_addition", "pitch_shifting", "time_shifting"],
  },
  tabular: {
    accept: ".csv,.xlsx,.xls",
    help: "CSV or Excel with a header row",
    techniques: {
      numerical_noise: "Numerical noise", row_variation: "Row variation",
      random_oversampling: "Random oversampling", smote: "SMOTE (balance classes)",
      categorical: "Categorical augmentation",
    },
    defaults: ["numerical_noise"],
  },
};

const state = { type: "image", id: null, analysis: null, goal: null, busy: false, version: 0 };

const $ = (id) => document.getElementById(id);
const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const fmt = (n) => Number(n).toLocaleString();

async function api(path, options) {
  let response;
  try {
    response = await fetch(API + path, options);
  } catch {
    throw new Error("Cannot reach the backend. Is uvicorn running on port 8000?");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : `Request failed (${response.status})`);
  }
  return data;
}

function showError(message) {
  $("error").textContent = message || "";
  $("error").hidden = !message;
  if (message) $("error").scrollIntoView({ block: "nearest" });
}

// ---------- Steps 1 and 2: type and upload ----------

function selectType(type) {
  if (state.busy) return;
  state.type = type;
  document.querySelectorAll(".type").forEach((b) => b.setAttribute("aria-checked", b.dataset.type === type));
  $("file").accept = TYPES[type].accept;
  $("supports").textContent = `${TYPES[type].help}  |  Max size: ${MAX_MB} MB`;
  reset();
}

async function upload(file) {
  if (!file || state.busy) return;
  reset();
  if (file.size > MAX_MB * 1024 * 1024) return showError(`This file is larger than ${MAX_MB} MB.`);
  const version = state.version;
  $("dropTitle").textContent = `Analyzing ${file.name}…`;
  try {
    const form = new FormData();
    form.append("file", file);
    form.append("modality", state.type);
    const uploaded = await api("/upload", { method: "POST", body: form });
    const analysis = await api(`/analyze/${uploaded.dataset_id}`);
    if (version !== state.version) return; // the user picked something else meanwhile
    state.id = uploaded.dataset_id;
    state.analysis = analysis;
    $("dropTitle").textContent = `${file.name} uploaded`;
    renderAnalysis();
    renderControls();
  } catch (error) {
    if (version !== state.version) return;
    $("dropTitle").textContent = "Drag & drop your file here";
    showError(error.message);
  }
}

// ---------- Step 3: analysis ----------

function renderAnalysis() {
  const a = state.analysis;
  const score = a.quality_score;
  $("score").style.background = `conic-gradient(var(--accent) ${score}%, var(--soft) 0)`;
  $("score").innerHTML = `<b>${score}%</b>`;
  $("grade").textContent = score >= 90 ? "Excellent Quality" : score >= 70 ? "Good Quality" : "Needs Work";

  const classes = Object.entries(a.class_distribution || {});
  const imbalanced = a.issues.some((i) => /imbalance/i.test(i));
  const balance = classes.length < 2 ? "Single class" : imbalanced ? "Imbalanced" : "Balanced";
  const rows = [["Total Samples", fmt(a.summary.total_items)]];
  if (state.type === "tabular") {
    const cells = a.summary.rows * a.summary.columns;
    rows.push(["Missing Values", `${((a.summary.missing_values / cells) * 100).toFixed(1)}%`]);
    rows.push(["Class Balance", balance]);
    rows.push(["Duplicates", `${((a.summary.duplicate_rows / a.summary.rows) * 100).toFixed(1)}%`]);
  } else {
    rows.push(["Corrupted Files", a.metrics.corrupted_count]);
    rows.push(["Class Balance", balance]);
    rows.push(["Duplicates", a.metrics.duplicate_count]);
  }
  $("stats").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("");

  const total = classes.reduce((sum, [, n]) => sum + n, 0);
  let start = 0;
  const slices = classes.map(([, n], i) => {
    const end = start + (n / total) * 100;
    const slice = `${COLORS[i % COLORS.length]} ${start}% ${end}%`;
    start = end;
    return slice;
  });
  $("donut").style.background = slices.length ? `conic-gradient(${slices.join(",")})` : "";
  $("legend").innerHTML = classes.length
    ? classes.map(([name, n], i) =>
        `<li><i style="background:${COLORS[i % COLORS.length]}"></i>${esc(name)}<b>${((n / total) * 100).toFixed(1)}%</b></li>`).join("")
    : `<li class="muted">No class column found.</li>`;

  $("insights").innerHTML = a.issues.length
    ? a.issues.map((i) => `<li class="warn">${esc(i)}</li>`).join("")
    : `<li class="ok">No major issues detected</li>`;
  $("reportBtn").disabled = false;

  $("beforeCount").textContent = `${fmt(a.summary.total_items)} samples`;
  drawBars($("beforeBars"), a.class_distribution);

  if (state.type === "image") {
    $("preview").innerHTML = `<div class="thumbs">${a.preview.map((p) =>
      `<img src="${esc(p.src)}" alt="${esc(p.label)}" title="${esc(p.label)}: ${esc(p.filename)}">`).join("")}</div>`;
  } else {
    $("preview").innerHTML = table(a.preview);
  }
}

function table(rows, columns) {
  if (!rows || !rows.length) return `<p class="muted">Nothing to show.</p>`;
  const names = columns || Object.keys(rows[0]);
  const head = names.map((n) => `<th>${esc(n)}</th>`).join("");
  const body = rows.map((r) => `<tr>${names.map((n) => `<td>${esc(r[n])}</td>`).join("")}</tr>`).join("");
  return `<div class="scroll"><table><tr>${head}</tr>${body}</table></div>`;
}

function drawBars(element, distribution) {
  const values = Object.values(distribution || {}).slice(0, 8);
  const max = Math.max(...values, 1);
  element.innerHTML = values.map((v) => `<i style="height:${(v / max) * 100}%" title="${v}"></i>`).join("");
}

function openReport() {
  const a = state.analysis;
  let html = `<h3>Issues</h3>${a.issues.length ? `<ul>${a.issues.map((i) => `<li>• ${esc(i)}</li>`).join("")}</ul>` : "<p>None found.</p>"}`;
  html += `<h3>Class counts</h3>${table(Object.entries(a.class_distribution).map(([c, n]) => ({ class: c, count: n })))}`;
  if (state.type === "tabular") {
    html += `<h3>Numerical columns</h3>${table(a.metrics.numerical)}`;
    html += `<h3>Categorical columns</h3>${table(a.metrics.categorical)}`;
  } else {
    const rows = Object.entries(a.metrics).map(([k, v]) => ({
      measure: k.replaceAll("_", " "),
      value: typeof v === "object" ? JSON.stringify(v) : v,
    }));
    html += `<h3>Measurements</h3>${table(rows)}`;
  }
  $("reportBody").innerHTML = html;
  $("report").showModal();
}

// ---------- Step 4: settings ----------

function field(label, control) {
  return `<label class="field">${label}${control}</label>`;
}

function renderControls() {
  const type = state.type;
  const config = TYPES[type];
  const options = Object.entries(config.techniques);

  if (type === "tabular") {
    const columns = state.analysis.columns;
    const target = state.analysis.suggested_target;
    $("settings").innerHTML =
      field("Technique", `<select name="technique">${options.map(([v, l]) => `<option value="${v}">${l}</option>`).join("")}</select>`) +
      field("Class column", `<select name="target"><option value="">None</option>${columns.map((c) =>
        `<option value="${esc(c.name)}" ${c.name === target ? "selected" : ""}>${esc(c.name)}</option>`).join("")}</select>`) +
      `<div data-for="numerical_noise row_variation random_oversampling categorical">${field("New rows",
        `<input name="n_rows" type="number" min="1" max="100000" value="${Math.max(1, Math.min(100000, Math.round(state.analysis.summary.rows * 0.3)))}">`)}</div>` +
      `<div data-for="numerical_noise row_variation categorical">${field("Intensity (0 to 1)",
        `<input name="intensity" type="number" min="0" max="1" step="0.05" value="0.1">`)}</div>` +
      field("Random seed", `<input name="seed" type="number" min="0" value="42">`);
    $("settings").technique.onchange = showFields;
    showFields();
  } else {
    $("settings").innerHTML =
      `<fieldset><legend>Techniques</legend>${options.map(([v, l]) =>
        `<label><input type="checkbox" name="technique" value="${v}" ${config.defaults.includes(v) ? "checked" : ""}> ${l}</label>`).join("")}</fieldset>` +
      (type === "image" ? field("Copies per technique", `<input name="copies" type="number" min="1" max="30" value="1">`) : "");
  }

  const canBalance = type === "tabular" && Object.keys(state.analysis.class_distribution).length > 1;
  document.querySelector('[data-goal="diversity"]').disabled = false;
  document.querySelector('[data-goal="balance"]').disabled = !canBalance;
  $("goalNote").textContent = type === "tabular" ? "" : "Class balancing is available for tabular data only.";
  $("recommend").disabled = false;
  $("run").disabled = false;
}

function showFields() {
  const technique = $("settings").technique.value;
  $("settings").querySelectorAll("[data-for]").forEach((el) => {
    el.hidden = !el.dataset.for.split(" ").includes(technique);
  });
}

function chooseGoal(goal) {
  state.goal = goal;
  document.querySelectorAll(".goal").forEach((b) => b.classList.toggle("on", b.dataset.goal === goal));
  const form = $("settings");
  if (state.type === "tabular") {
    const hasNumbers = state.analysis.summary.numerical_columns > 0;
    form.technique.value = goal === "balance" ? "smote" : hasNumbers ? "numerical_noise" : "categorical";
    showFields();
  } else {
    form.querySelectorAll('[name="technique"]').forEach((box) => {
      box.checked = TYPES[state.type].defaults.includes(box.value);
    });
  }
}

function recommend() {
  const imbalanced = state.analysis.issues.some((i) => /imbalance/i.test(i));
  const canBalance = !document.querySelector('[data-goal="balance"]').disabled;
  const balance = imbalanced && canBalance;
  chooseGoal(balance ? "balance" : "diversity");
  $("goalNote").textContent = balance
    ? "Classes are uneven, so SMOTE is selected."
    : "Selected a standard set of techniques to add variety.";
}

function buildRequest() {
  const form = $("settings");
  if (state.type !== "tabular") {
    const techniques = [...form.querySelectorAll('[name="technique"]:checked')].map((b) => b.value);
    const params = form.copies ? { copies_per_image: Number(form.copies.value) } : {};
    return { techniques, params };
  }
  const technique = form.technique.value;
  const params = {};
  if (form.seed.value !== "") params.seed = Number(form.seed.value);
  if (form.target.value) params.class_column = form.target.value;
  if (technique === "smote") params.target_column = form.target.value;
  else params.n_rows = Number(form.n_rows.value);
  if (technique === "categorical") params.perturbation_rate = Number(form.intensity.value);
  else if (technique === "numerical_noise" || technique === "row_variation") params.noise_intensity = Number(form.intensity.value);
  return { technique, params };
}

// ---------- Steps 4 and 5: run and compare ----------

async function augment() {
  showError("");
  const body = buildRequest();
  if (body.techniques && !body.techniques.length) return showError("Tick at least one technique.");
  const version = state.version;
  setBusy(true);
  clearResults();
  $("spinner").className = "spinner busy";
  $("progressIcon").textContent = "…";
  $("progressText").textContent = "Enhancing your dataset. This may take a few moments.";
  try {
    const result = await api(`/augment/${state.id}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (version !== state.version) return;
    renderResult(result);
    $("spinner").className = "spinner done";
    $("progressIcon").textContent = "✓";
    $("progressText").textContent = "Finished";
  } catch (error) {
    if (version !== state.version) return;
    $("spinner").className = "spinner";
    $("progressIcon").textContent = "!";
    $("progressText").textContent = "Failed";
    showError(error.message);
  } finally {
    setBusy(false);
  }
}

function setBusy(busy) {
  state.busy = busy;
  $("run").disabled = busy || !state.id;
  document.querySelectorAll(".type").forEach((b) => (b.disabled = busy));
  $("file").disabled = busy;
}

function renderResult(r) {
  const before = r.before.total_items;
  const after = r.after.total_items;
  const change = before ? Math.round(((after - before) / before) * 100) : 0;
  $("beforeCount").textContent = `${fmt(before)} samples`;
  $("afterCount").textContent = `${fmt(after)} samples (${change >= 0 ? "+" : ""}${change}%)`;
  drawBars($("beforeBars"), r.before.class_distribution);
  drawBars($("afterBars"), r.after.class_distribution);

  $("done").className = "panel good";
  $("done").innerHTML = "<b>✓ Augmentation Completed!</b><span>Your dataset is ready to download.</span>";
  const notes = [...(r.warnings || []), ...r.changes];
  $("changes").innerHTML = notes.map((c) => `<li>• ${esc(c)}</li>`).join("");

  $("download").href = API + r.download_url;
  $("download").setAttribute("aria-disabled", "false");
  if (state.type === "tabular") {
    $("downloadXlsx").href = `${API}${r.download_url}?format=xlsx`;
    $("downloadXlsx").hidden = false;
    // Generated rows are appended at the end, so show the tail as "after".
    const columns = state.analysis.columns.map((c) => c.name);
    $("preview").innerHTML = `<b>Original rows</b>${table(r.original_preview, columns)}<b>New rows</b><div id="newRows"></div>`;
    const version = state.version;
    api(`/preview/${state.id}?which=augmented&offset=${before}&limit=8`)
      .then((p) => { if (version === state.version) $("newRows").innerHTML = table(p.rows, columns); })
      .catch((e) => showError(e.message));
    return;
  }

  const media = (src) => state.type === "image"
    ? `<img src="${esc(src)}" alt="">`
    : `<audio controls preload="none" src="${esc(API + src)}"></audio>`;
  $("preview").innerHTML = r.preview.map((p) => `
    <div class="pair">
      <figure>${media(p.original)}<figcaption>Original</figcaption></figure>
      <span>→</span>
      <figure>${media(p.augmented)}<figcaption>${esc(p.label)}</figcaption></figure>
    </div>`).join("") || `<p class="muted">No preview returned.</p>`;
}

// ---------- reset and events ----------

function clearResults() {
  $("afterCount").textContent = "–";
  $("afterBars").innerHTML = "";
  $("changes").innerHTML = "";
  $("done").className = "panel";
  $("done").innerHTML = `<b>Not augmented yet</b><span class="muted">Run step 4 first.</span>`;
  $("download").removeAttribute("href");
  $("download").setAttribute("aria-disabled", "true");
  $("downloadXlsx").hidden = true;
}

function reset() {
  state.version += 1;
  state.id = state.analysis = state.goal = null;
  showError("");
  clearResults();
  $("file").value = "";
  $("dropTitle").textContent = "Drag & drop your file here";
  $("score").style.background = "";
  $("score").innerHTML = "<b>–</b>";
  $("grade").textContent = "Waiting for data";
  $("stats").innerHTML = ["Total Samples", "Missing Values", "Class Balance", "Duplicates"].map((k) => `<dt>${k}</dt><dd>–</dd>`).join("");
  $("donut").style.background = "";
  $("legend").innerHTML = "";
  $("insights").innerHTML = `<li class="muted">Upload a dataset to see insights.</li>`;
  $("settings").innerHTML = "";
  $("goalNote").textContent = "";
  $("preview").innerHTML = `<p class="muted">Your samples will appear here.</p>`;
  $("beforeCount").textContent = "–";
  $("beforeBars").innerHTML = "";
  $("spinner").className = "spinner";
  $("progressIcon").textContent = "–";
  $("progressText").textContent = "Not started";
  ["run", "recommend", "reportBtn"].forEach((id) => ($(id).disabled = true));
  document.querySelectorAll(".goal").forEach((b) => { b.disabled = true; b.classList.remove("on"); });
}

document.querySelectorAll(".type").forEach((b) => (b.onclick = () => selectType(b.dataset.type)));
document.querySelectorAll(".goal").forEach((b) => (b.onclick = () => chooseGoal(b.dataset.goal)));
$("file").onchange = (e) => upload(e.target.files[0]);
$("drop").ondragover = (e) => { e.preventDefault(); $("drop").classList.add("over"); };
$("drop").ondragleave = () => $("drop").classList.remove("over");
$("drop").ondrop = (e) => { e.preventDefault(); $("drop").classList.remove("over"); upload(e.dataTransfer.files[0]); };
// A file dropped next to the box must not replace the page.
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());
$("settings").onsubmit = (e) => e.preventDefault();
$("run").onclick = augment;
$("recommend").onclick = recommend;
$("reportBtn").onclick = openReport;
$("closeReport").onclick = () => $("report").close();
$("theme").onclick = () => {
  const dark = document.documentElement.dataset.theme !== "dark";
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  try { localStorage.setItem("theme", dark ? "dark" : "light"); } catch {}
};
try { document.documentElement.dataset.theme = localStorage.getItem("theme") || "light"; } catch {}

selectType("image");
