// The analysis side of the page: Pyodide, the Python packages and `jitterbug_web`, in a
// Web Worker so that the page stays responsive while Jitterbug runs.
//
// Messages from the page: {id, type: "options"}, {id, type: "series", seriesId, settings,
// narrow} and {id, type: "upload", name, bytes, settings, inputOptions, narrow}. Answers:
// {type: "progress", text}, {type: "ready"}, {id, type: "result", json} and
// {type: "fatal", message}.

"use strict";

const PYODIDE_VERSION = "0.29.5";
const PYODIDE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

// Packages of the Pyodide distribution, at the versions of its lock file.
const PACKAGES = [
  "micropip",
  "numpy",
  "pandas",
  "scipy",
  "pydantic",
  "pyyaml",
  "rich",
  "lzma",
  "zstandard",
  "pyarrow",
  "matplotlib",
];

// Wheels that are not in the distribution. ruptures has no WebAssembly wheel on PyPI, so the
// Space ships one (`tools/build_ruptures_wasm_wheel.sh`). The others are pure Python, from PyPI.
// `typer`, the CLI's dependency, is left out: the page does not use the CLI.
const WHEELS = [
  "wheels/ruptures-1.1.10-cp313-cp313-pyemscripten_2025_0_wasm32.whl",
  "https://files.pythonhosted.org/packages/2f/a4/c97ac8172df4de379b5031c90b80915a3463a9fe405aaab087a3f5a0768b/jitterbug_inference-2.8.0-py3-none-any.whl",
  "https://files.pythonhosted.org/packages/d3/35/b4540541f66c9bd9508e44e1147af2032a43bed1f279a696c22dfa4e0e4e/pydantic_settings-2.16.4-py3-none-any.whl",
  "https://files.pythonhosted.org/packages/60/d1/38f3a3405989a89ac18390803e70c6ad7c7760da4f9b83cbeca0c44a0c72/python_dotenv-1.2.4-py3-none-any.whl",
];

// Files of the `jitterbug_web` package, copied into the worker's file system.
const MODULES = [
  "__init__.py",
  "dataset.py",
  "figure.py",
  "page.py",
  "runner.py",
  "settings.py",
  "worker_api.py",
];

// The NumPy port of the offline detector of bayesian-changepoint (`bcp_numpy/`), installed
// under the package's import name, so Jitterbug's `bcp` detector finds it. The real package
// needs PyTorch, which Pyodide does not have.
const BCP_PORT = ["__init__.py", "bayesian_models.py", "offline_likelihoods.py", "priors.py"];
const BCP_PACKAGE = "bayesian_changepoint_detection";

const HOME = "/home/pyodide";
const UPLOADS = "/uploads";

importScripts(`${PYODIDE_URL}pyodide.js`);

let pyodide = null;
let session = null;
let api = null;

function progress(text) {
  postMessage({ type: "progress", text });
}

async function start() {
  progress("Loading Python (Pyodide " + PYODIDE_VERSION + ")…");
  pyodide = await loadPyodide({ indexURL: PYODIDE_URL });
  progress("Loading NumPy, pandas, SciPy, pyarrow and matplotlib…");
  await pyodide.loadPackage(PACKAGES, { messageCallback: () => {}, errorCallback: () => {} });
  progress("Installing Jitterbug…");
  const micropip = pyodide.pyimport("micropip");
  const wheels = WHEELS.map((wheel) => new URL(wheel, self.location.href).href);
  await micropip.install(wheels, { deps: false });
  pyodide.FS.mkdirTree(UPLOADS);
  await Promise.all([
    ...copy("jitterbug_web", MODULES, "jitterbug_web"),
    ...copy("bcp_numpy", BCP_PORT, BCP_PACKAGE),
  ]);
  progress("Starting Jitterbug…");
  api = pyodide.pyimport("jitterbug_web.worker_api");
  session = api.Session(api.fetch_range);
  postMessage({ type: "ready", version: api.version() });
}

// Fetch Python files of the Space into a package folder of the worker's file system.
function copy(source, names, target) {
  pyodide.FS.mkdirTree(`${HOME}/${target}`);
  return names.map(async (name) => {
    const response = await fetch(new URL(`${source}/${name}`, self.location.href));
    if (!response.ok) throw new Error(`${source}/${name}: HTTP ${response.status}`);
    pyodide.FS.writeFile(`${HOME}/${target}/${name}`, await response.text());
  });
}

// A file name the worker's file system accepts, with the visitor's extension kept, since
// Jitterbug picks the reader by extension.
function safeName(name) {
  const base = String(name).split(/[\\/]/).pop() || "upload";
  return base.replace(/[^\w.\-]+/g, "_").slice(-120) || "upload";
}

async function handle(message) {
  const settings = JSON.stringify(message.settings || {});
  if (message.type === "options") return session.options();
  if (message.type === "series") {
    return session.analyze_series(message.seriesId, settings, Boolean(message.narrow));
  }
  if (message.type === "upload") {
    const path = `${UPLOADS}/${safeName(message.name)}`;
    pyodide.FS.writeFile(path, new Uint8Array(message.bytes));
    return api.analyze_upload(
      path,
      settings,
      JSON.stringify(message.inputOptions || {}),
      Boolean(message.narrow),
    );
  }
  throw new Error(`unknown message ${message.type}`);
}

const ready = start().catch((error) => {
  postMessage({ type: "fatal", message: `Jitterbug could not start: ${error.message || error}` });
  throw error;
});

// One message at a time, in order: Python runs one analysis at a time anyway.
let queue = Promise.resolve();
self.onmessage = (event) => {
  const message = event.data;
  queue = queue.then(async () => {
    await ready;
    try {
      const json = await handle(message);
      postMessage({ id: message.id, type: "result", json: String(json) });
    } catch (error) {
      // A WebAssembly failure (out of memory, most often) leaves Pyodide unusable.
      postMessage({ type: "fatal", message: String(error.message || error).slice(0, 500) });
    }
  });
};
