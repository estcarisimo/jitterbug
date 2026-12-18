// The page: builds the form from what the worker offers, sends analyses to the worker and
// shows the results. Everything the worker returns is shown with textContent, never as HTML.

const $ = (id) => document.getElementById(id);

const NARROW = window.matchMedia("(max-width: 640px)");
const ADVICE = "Try a longer minimum-RTT interval or a shorter series.";
const OUT_OF_MEMORY = `The analysis needed more memory than the browser gives this page. ${ADVICE}`;

let worker = null;
let options = null;
let limits = null;
let nextId = 1;
let pending = null; // {id, resolve, reject, timer}
let downloadUrls = [];
let workerReady = false;

// ---------------------------------------------------------------- worker

function startWorker() {
  workerReady = false;
  worker = new Worker("worker.js");
  worker.onmessage = ({ data }) => {
    if (data.type === "progress") {
      setStatus(data.text, true);
      console.info(`Jitterbug: ${(performance.now() / 1000).toFixed(1)} s, ${data.text}`);
    }
    else if (data.type === "ready") onReady(JSON.parse(data.version));
    else if (data.type === "result" && pending && data.id === pending.id) {
      const { resolve, timer } = pending;
      clearTimeout(timer);
      pending = null;
      resolve(JSON.parse(data.json));
    } else if (data.type === "fatal") fail(data.message);
  };
  worker.onerror = (event) => {
    event.preventDefault();
    fail(event.message || "The worker stopped.");
  };
}

// Stop the worker (a running analysis cannot be interrupted otherwise) and start a new one,
// which loads Pyodide again from the browser's cache.
function restartWorker(message) {
  worker.terminate();
  if (pending) {
    clearTimeout(pending.timer);
    pending.resolve({ error: message });
    pending = null;
  }
  startWorker();
  setBusy(false);
}

// A failure during an analysis restarts the worker; one while starting is shown as it is,
// since starting again would most likely fail the same way.
function fail(message) {
  if (pending) {
    restartWorker(/memory|alloc|abort/i.test(message) ? OUT_OF_MEMORY : message);
    return;
  }
  worker.terminate();
  workerReady = false;
  setBusy(false);
  showError(`${message} Reload the page to try again.`);
}

function request(message, transfer = []) {
  return new Promise((resolve) => {
    const id = nextId++;
    const seconds = limits ? limits.seconds : 300;
    const timer = setTimeout(
      () => restartWorker(`The analysis was stopped after ${seconds} seconds. ${ADVICE}`),
      seconds * 1000,
    );
    pending = { id, resolve, timer };
    worker.postMessage({ id, ...message }, transfer);
  });
}

// ---------------------------------------------------------------- form

function radios(container, name, items, checked) {
  for (const item of items) {
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "radio";
    input.name = name;
    input.value = item.value;
    input.checked = item.value === checked;
    if (item.available === false) {
      input.disabled = true;
      label.classList.add("disabled");
    }
    label.append(input, ` ${item.label}`);
    container.append(label);
  }
}

function fillSelect(select, values, selected, label = (v) => String(v)) {
  select.replaceChildren(
    ...values.map((value) => {
      const option = document.createElement("option");
      option.value = typeof value === "object" ? value.value : value;
      option.textContent = typeof value === "object" ? value.label : label(value);
      option.selected = option.value === String(selected);
      return option;
    }),
  );
}

function buildForm(offer) {
  const d = offer.defaults;
  if (!$("examples").querySelector("input")) {
    radios($("examples"), "example", offer.examples, offer.examples[0].value);
    radios($("detectors"), "detector", offer.detectors, d.detector);
    radios($("methods"), "method", offer.methods, d.method);
    fillSelect($("series"), offer.series, offer.examples[0].value);
    fillSelect($("interval_minutes"), offer.intervals, d.interval_minutes);
    fillSelect($("time_unit"), offer.time_units, "s");
    fillSelect($("rtt_unit"), offer.rtt_units, "ms");
    $("change_point_threshold").value = d.change_point_threshold;
    $("latency_threshold").value = d.latency_threshold;
  }
  $("series-label").textContent = `Or any of the ${offer.series.length} series`;
  $("upload-label").textContent =
    `RTT samples, up to ${offer.limits.upload_mb} MB and ` +
    `${offer.limits.rows.toLocaleString("en-US")} rows`;
  $("limits").textContent =
    `Limits: ${offer.limits.upload_mb} MB and ${offer.limits.rows.toLocaleString("en-US")} ` +
    `rows per file, ${offer.limits.intervals.toLocaleString("en-US")} minimum-RTT intervals ` +
    `and ${offer.limits.seconds} seconds per analysis. For more, pip install jitterbug-inference.`;
  showValues();
}

function showValues() {
  $("cpt-value").textContent = Number($("change_point_threshold").value).toFixed(2);
  $("lat-value").textContent = Number($("latency_threshold").value).toFixed(1);
}

function checked(name) {
  const input = document.querySelector(`input[name="${name}"]:checked`);
  return input ? input.value : null;
}

function settings() {
  return {
    detector: checked("detector"),
    method: checked("method"),
    interval_minutes: Number($("interval_minutes").value),
    change_point_threshold: Number($("change_point_threshold").value),
    latency_threshold: Number($("latency_threshold").value),
  };
}

function onSourceChange() {
  const upload = checked("source") === "upload";
  $("dataset-group").hidden = upload;
  $("upload-group").hidden = !upload;
}

// ---------------------------------------------------------------- results

function setStatus(text, busy = false) {
  $("status").textContent = text;
  $("status").classList.toggle("busy", busy);
  $("status").hidden = !text;
}

function setBusy(busy) {
  $("analyze").disabled = busy || !workerReady;
  $("cancel").hidden = !busy;
}

function clearResults() {
  for (const url of downloadUrls) URL.revokeObjectURL(url);
  downloadUrls = [];
  $("summary").replaceChildren();
  $("details").hidden = true;
}

function showError(message) {
  clearResults();
  setStatus("");
  const box = document.createElement("div");
  box.className = "error";
  box.setAttribute("role", "alert");
  box.textContent = message;
  $("summary").append(box);
}

function fillTable(table, data, congested = null) {
  const head = document.createElement("tr");
  for (const column of data.columns) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = column;
    head.append(cell);
  }
  const rows = data.rows.map((row, index) => {
    const line = document.createElement("tr");
    if (congested && congested[index]) line.className = "congested";
    for (const value of row) {
      const cell = document.createElement("td");
      cell.textContent = value === null ? "" : String(value);
      line.append(cell);
    }
    return line;
  });
  const thead = document.createElement("thead");
  thead.append(head);
  const tbody = document.createElement("tbody");
  tbody.append(...rows);
  table.replaceChildren(thead, tbody);
}

function showPage(page) {
  clearResults();
  setStatus("");
  if (page.error) {
    showError(page.error);
    return;
  }
  const heading = document.createElement("h2");
  heading.textContent = page.name;
  const verdict = document.createElement("p");
  const strong = document.createElement("strong");
  strong.textContent = page.verdict;
  verdict.append(strong, document.createElement("br"), page.facts);
  $("summary").append(heading, verdict);

  $("figure").src = `data:image/png;base64,${page.figure}`;
  $("figure").alt = page.figure_text;
  fillTable($("periods"), page.periods, page.congested);
  $("command").textContent = page.command;

  const links = Object.entries(page.files).map(([name, text]) => {
    const type = name.endsWith(".json") ? "application/json" : "application/yaml";
    const url = URL.createObjectURL(new Blob([text], { type }));
    downloadUrls.push(url);
    const link = document.createElement("a");
    link.className = "download";
    link.href = url;
    link.download = name;
    link.textContent = name.endsWith(".json") ? "Result (JSON)" : "Configuration (YAML)";
    return link;
  });
  $("downloads").replaceChildren(...links);

  $("label-section").hidden = !page.labels;
  if (page.labels) fillTable($("labels"), page.labels);
  $("details").hidden = false;
}

// ---------------------------------------------------------------- actions

async function analyze() {
  if (pending) return;
  const narrow = NARROW.matches;
  let message;
  let transfer = [];
  if (checked("source") === "upload") {
    const file = $("upload").files[0];
    if (!file) {
      showError("Choose a file first.");
      return;
    }
    if (file.size > limits.upload_mb * 2 ** 20) {
      showError(`The file is larger than ${limits.upload_mb} MB.`);
      return;
    }
    const bytes = await file.arrayBuffer();
    transfer = [bytes];
    message = {
      type: "upload",
      name: file.name,
      bytes,
      settings: settings(),
      narrow,
      inputOptions: {
        time_column: $("time_column").value,
        rtt_column: $("rtt_column").value,
        time_unit: $("time_unit").value,
        rtt_unit: $("rtt_unit").value,
      },
    };
    setStatus(`Analyzing ${file.name}…`, true);
  } else {
    const seriesId = $("series").value;
    message = { type: "series", seriesId, settings: settings(), narrow };
    setStatus(`Fetching and analyzing ${seriesId}…`, true);
  }
  setBusy(true);
  const started = performance.now();
  const page = await request(message, transfer);
  setBusy(false);
  showPage(page);
  if (!page.error) {
    setStatus(`Analyzed in ${((performance.now() - started) / 1000).toFixed(1)} s.`);
  }
}

async function onReady(versions) {
  console.info(`Jitterbug: ${(performance.now() / 1000).toFixed(1)} s, ready`);
  $("versions").textContent =
    `Jitterbug ${versions.jitterbug}; bcp: ${versions.bcp}; ruptures ${versions.ruptures}; ` +
    `Python ${versions.python} (Pyodide) · dataset revision `;
  setStatus("Loading the dataset…", true);
  const offer = await request({ type: "options" });
  if (offer.error) {
    showError(offer.error);
    return;
  }
  const firstTime = options === null;
  options = offer;
  limits = offer.limits;
  $("versions").append(offer.dataset.revision);
  buildForm(offer);
  workerReady = true;
  setBusy(false);
  if (firstTime) analyze();
  else setStatus("Ready.");
}

function wire() {
  for (const input of document.querySelectorAll('input[name="source"]')) {
    input.addEventListener("change", onSourceChange);
  }
  $("examples").addEventListener("change", () => {
    $("series").value = checked("example");
  });
  $("series").addEventListener("change", () => {
    for (const input of document.querySelectorAll('input[name="example"]')) {
      input.checked = input.value === $("series").value;
    }
  });
  $("change_point_threshold").addEventListener("input", showValues);
  $("latency_threshold").addEventListener("input", showValues);
  $("form").addEventListener("submit", (event) => {
    event.preventDefault();
    analyze();
  });
  $("cancel").addEventListener("click", () =>
    restartWorker(`The analysis was stopped. ${ADVICE}`),
  );
}

if (!("Worker" in window) || typeof WebAssembly !== "object") {
  setStatus("This demo needs a browser with Web Workers and WebAssembly.");
} else {
  wire();
  startWorker();
}
