// One measurement of tools/evaluation/profile_bcp.py inside Pyodide under Node: the static
// Space's packages, wheels and NumPy port of the Bayesian detector, loaded as worker.js
// does, then ChangePointDetector.detect on a synthetic series. Prints one JSON line.
//
// Usage: node profile_pyodide.mjs <space folder> <node_modules with pyodide> <bins> <workload>
//        [<src folder>]
// With a src folder, its `jitterbug` package replaces the released one that worker.js pins.
// Needs the network (Pyodide's packages, the Jitterbug wheel on PyPI).

import { readdirSync, readFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const [space, nodeModules, length, workload, source] = process.argv.slice(2);
const { loadPyodide, version } = await import(
  pathToFileURL(join(nodeModules, "pyodide", "pyodide.mjs")).href
);
const worker = readFileSync(join(space, "worker.js"), "utf8");

function list(name) {
  const match = worker.match(new RegExp(`const ${name} = \\[([\\s\\S]*?)\\];`));
  if (!match) throw new Error(`worker.js has no ${name}`);
  return [...match[1].matchAll(/"([^"]+)"/g)].map((m) => m[1]);
}

const wanted = worker.match(/const PYODIDE_VERSION = "([^"]+)"/)[1];
if (version !== wanted) throw new Error(`npm pyodide is ${version}, worker.js wants ${wanted}`);

const pyodide = await loadPyodide({ stdout: () => {}, stderr: (line) => console.error(line) });
await pyodide.loadPackage(list("PACKAGES"), { messageCallback: () => {} });
const wheels = list("WHEELS").map((wheel) => {
  if (wheel.startsWith("https://")) return wheel;
  pyodide.FS.writeFile(`/tmp/${basename(wheel)}`, readFileSync(join(space, wheel)));
  return `emfs:/tmp/${basename(wheel)}`;
});
await pyodide.pyimport("micropip").install(wheels, { deps: false });
const bcpPackage = worker.match(/const BCP_PACKAGE = "([^"]+)"/)[1];
pyodide.FS.mkdirTree(`/home/pyodide/${bcpPackage}`);
for (const name of list("BCP_PORT")) {
  const source = readFileSync(join(space, "bcp_numpy", name), "utf8");
  pyodide.FS.writeFile(`/home/pyodide/${bcpPackage}/${name}`, source);
}
if (source) {
  // The working directory comes before site-packages on sys.path.
  const entries = readdirSync(join(source, "jitterbug"), { recursive: true, withFileTypes: true });
  for (const entry of entries) {
    if (!entry.isFile() || !entry.name.endsWith(".py")) continue;
    const path = join(entry.parentPath, entry.name);
    const target = `/home/pyodide/${path.slice(source.length + 1)}`;
    pyodide.FS.mkdirTree(dirname(target));
    pyodide.FS.writeFile(target, readFileSync(path, "utf8"));
  }
}
const here = dirname(fileURLToPath(import.meta.url));
pyodide.FS.writeFile(
  "/home/pyodide/eval_workload.py",
  readFileSync(join(here, "eval_workload.py"), "utf8"),
);

const heapMb = () => pyodide._module.HEAPU8.length / (1024 * 1024);
pyodide.globals.set("LENGTH", Number(length));
pyodide.globals.set("WORKLOAD", workload);
pyodide.runPython(`
from datetime import UTC, datetime
from eval_workload import series
from jitterbug.detection import ChangePointDetector
from jitterbug.models import ChangePointDetectionConfig, MinimumRTTDataset, RTTMeasurement

dataset = MinimumRTTDataset(
    measurements=[
        RTTMeasurement(
            timestamp=datetime.fromtimestamp(900 * index, tz=UTC),
            epoch=900.0 * index,
            rtt_value=float(value),
        )
        for index, value in enumerate(series(LENGTH, WORKLOAD))
    ],
    interval_minutes=15,
)
detector = ChangePointDetector(ChangePointDetectionConfig(algorithm="bcp"))
`);
// The WebAssembly heap only grows, so its size after the call is the peak.
const baseline = heapMb();
const started = performance.now();
const cpu = process.cpuUsage();
const points = pyodide.runPython("len(detector.detect(dataset))");
const seconds = (performance.now() - started) / 1000;
const used = process.cpuUsage(cpu);
console.log(
  JSON.stringify({
    seconds,
    cpu_seconds: (used.user + used.system) / 1e6,
    peak_mb: heapMb(),
    baseline_mb: baseline,
    allocated_mb: heapMb() - baseline,
    change_points: points,
    jitterbug: pyodide.runPython("import jitterbug; jitterbug.__file__"),
    pyodide: version,
  }),
);
