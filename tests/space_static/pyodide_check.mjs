// Run the static Space's Python side in Pyodide under Node, with the packages, wheels and
// modules that worker.js lists, and write what it returns. tests/test_huggingface_space_static.py
// starts it (only when PYODIDE_CHECK is set) and compares the results with native Jitterbug.
//
// Usage: node pyodide_check.mjs <space folder> <output.json> <upload file> [series id]
// Needs the npm package pyodide at the version of worker.js, and network access (Pyodide's
// CDN, PyPI and, with a series id, the dataset on Hugging Face).

import { readFileSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { loadPyodide, version } from "pyodide";

const [space, output, upload, seriesId] = process.argv.slice(2);
const worker = readFileSync(join(space, "worker.js"), "utf8");

function list(name) {
  const match = worker.match(new RegExp(`const ${name} = \\[([\\s\\S]*?)\\];`));
  if (!match) throw new Error(`worker.js has no ${name}`);
  return [...match[1].matchAll(/"([^"]+)"/g)].map((m) => m[1]);
}

const wanted = worker.match(/const PYODIDE_VERSION = "([^"]+)"/)[1];
if (version !== wanted) throw new Error(`npm pyodide is ${version}, worker.js wants ${wanted}`);

const started = performance.now();
const pyodide = await loadPyodide({ stdout: () => {}, stderr: (line) => console.error(line) });
await pyodide.loadPackage(list("PACKAGES"), { messageCallback: () => {} });
const wheels = list("WHEELS").map((wheel) => {
  if (wheel.startsWith("https://")) return wheel;
  pyodide.FS.writeFile(`/tmp/${basename(wheel)}`, readFileSync(join(space, wheel)));
  return `emfs:/tmp/${basename(wheel)}`;
});
await pyodide.pyimport("micropip").install(wheels, { deps: false });
// As the worker does: the page's package, and the NumPy port of bayesian-changepoint under
// the import name of the real package.
const bcpPackage = worker.match(/const BCP_PACKAGE = "([^"]+)"/)[1];
for (const [folder, names, target] of [
  ["jitterbug_web", list("MODULES"), "jitterbug_web"],
  ["bcp_numpy", list("BCP_PORT"), bcpPackage],
]) {
  pyodide.FS.mkdirTree(`/home/pyodide/${target}`);
  for (const name of names) {
    const source = readFileSync(join(space, folder, name), "utf8");
    pyodide.FS.writeFile(`/home/pyodide/${target}/${name}`, source);
  }
}
const loaded = performance.now();
const api = pyodide.pyimport("jitterbug_web.worker_api");

const results = { version: JSON.parse(api.version()), uploads: {} };
pyodide.FS.mkdirTree("/uploads");
for (const detector of ["bcp", "ruptures"]) {
  for (const method of ["jitter_dispersion", "ks_test"]) {
    const path = `/uploads/${basename(upload)}`;
    pyodide.FS.writeFile(path, readFileSync(upload));
    const t = performance.now();
    const settings = JSON.stringify({ detector, method });
    const page = JSON.parse(api.analyze_upload(path, settings, "{}", false));
    if (page.error) throw new Error(page.error);
    const file = (suffix) => page.files[Object.keys(page.files).find((n) => n.endsWith(suffix))];
    results.uploads[`${detector} ${method}`] = {
      result: JSON.parse(file(".json")),
      config: file(".yaml"),
      facts: page.facts,
      seconds: (performance.now() - t) / 1000,
      deleted: !pyodide.FS.analyzePath(path).exists,
    };
  }
}
if (seriesId) {
  const session = api.Session(api.fetch_range);
  const page = JSON.parse(await session.analyze_series(seriesId, "{}", false)); // bcp, default
  if (page.error) throw new Error(page.error);
  results.series = { id: seriesId, facts: page.facts, verdict: page.verdict };
  results.series.downloaded = session.rtt.downloaded;
}
results.seconds = {
  load: (loaded - started) / 1000,
  total: (performance.now() - started) / 1000,
};
writeFileSync(output, JSON.stringify(results));
console.log(JSON.stringify(results.seconds));
