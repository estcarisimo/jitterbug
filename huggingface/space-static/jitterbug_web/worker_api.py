"""
What the Web Worker calls. Every function returns JSON text: a page, or ``{"error": ...}``.

The worker imports this module once Pyodide and the packages are loaded. Nothing here runs
at import time, so the tests import it with CPython and a local fetch function.
"""

import json
import logging
import platform
import traceback
from collections import OrderedDict
from importlib import metadata
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from jitterbug import JitterbugConfig

from . import dataset, runner
from .dataset import Catalog, Fetch, RemoteParquet
from .page import result_page
from .runner import LIMITS, AnalysisError
from .settings import (
    BROWSER_DETECTORS,
    DETECTOR_LABELS,
    DETECTORS,
    INTERVAL_CHOICES,
    METHOD_LABELS,
    METHODS,
    RTT_UNITS,
    TIME_UNITS,
    Settings,
)

logger = logging.getLogger(__name__)

EXAMPLES = {
    "s106": "Daily congestion (the example of the paper)",
    "s019": "Daily congestion, higher peaks",
    "s021": "No congestion: the RTT steps up for most of a day",
    "s105": "Hard case: several level shifts, as after route changes",
    "s046": "Hard case: congestion from day 6; the detectors disagree",
}
"""Curated series, the first one shown on load; the same as the Gradio demo."""

CACHE_SIZE = 16
"""Dataset pages kept, so going back to a series and settings already seen is instant."""

OUT_OF_MEMORY = (
    "The analysis needed more memory than the browser gives this page. Try a longer "
    "minimum-RTT interval or a shorter series."
)


class Session:
    """
    The state of one worker: the dataset files fetched so far and recent pages.

    Parameters
    ----------
    fetch : Fetch
        Range request function.
    """

    def __init__(self, fetch: Fetch) -> None:
        self.fetch = fetch
        self.rtt = RemoteParquet(dataset.file_url(dataset.RTT_FILE), fetch)
        self._catalog: Catalog | None = None
        self._pages: OrderedDict[tuple[Any, ...], str] = OrderedDict()

    async def catalog(self) -> Catalog:
        """Return the series table and the labels, fetching them the first time."""
        if self._catalog is None:
            series, _ = await self.fetch(dataset.file_url(dataset.SERIES_FILE), "bytes=0-")
            labels, _ = await self.fetch(dataset.file_url(dataset.LABELS_FILE), "bytes=0-")
            self._catalog = Catalog.from_bytes(series, labels)
        return self._catalog

    async def options(self) -> str:
        """
        Return what the form offers: series, examples, choices, defaults and limits.

        Returns
        -------
        str
            JSON object.
        """
        try:
            catalog = await self.catalog()
        except Exception as e:
            return _error(f"The dataset could not be loaded: {e}")
        defaults = Settings()
        return json.dumps(
            {
                "series": catalog.choices(),
                "examples": [{"value": k, "label": f"{k}: {v}"} for k, v in EXAMPLES.items()],
                "detectors": [
                    {
                        "value": d,
                        "label": DETECTOR_LABELS.get(d, d),
                        "available": d in BROWSER_DETECTORS,
                    }
                    for d in sorted(DETECTORS, key=_detector_order)
                ],
                "methods": [{"value": m, "label": METHOD_LABELS.get(m, m)} for m in METHODS],
                "intervals": list(INTERVAL_CHOICES),
                "time_units": list(TIME_UNITS),
                "rtt_units": list(RTT_UNITS),
                "defaults": {
                    "detector": defaults.detector,
                    "method": defaults.method,
                    "interval_minutes": defaults.interval_minutes,
                    "change_point_threshold": defaults.change_point_threshold,
                    "latency_threshold": defaults.latency_threshold,
                },
                "limits": LIMITS.to_dict(),
                "dataset": {
                    "repo_id": dataset.DATASET_REPO_ID,
                    "revision": dataset.DATASET_REVISION,
                    "url": dataset.DATASET_URL,
                },
            }
        )

    async def analyze_series(self, series_id: str, settings: str, narrow: bool) -> str:
        """
        Analyze one series of the dataset.

        Parameters
        ----------
        series_id : str
            Series identifier.
        settings : str
            JSON object of `Settings` fields.
        narrow : bool
            Draw the portrait figure.

        Returns
        -------
        str
            JSON page, or error.
        """
        key = (series_id, settings, narrow)
        if key in self._pages:
            self._pages.move_to_end(key)
            return self._pages[key]
        try:
            catalog = await self.catalog()
            if series_id not in catalog.series.index:
                raise AnalysisError("Choose a series of the dataset.")
            # The same options reproduce the run with the CLI on the complete rtt.parquet.
            config = _config(
                settings, rtt_column=dataset.RTT_COLUMN, series={dataset.SERIES_COLUMN: series_id}
            )
            samples = await self.rtt.read_series(series_id)
            analysis = runner.analyze(samples, config)
            page = json.dumps(
                result_page(
                    analysis,
                    config,
                    series_id,
                    dataset.RTT_FILE,
                    catalog.labels(series_id),
                    narrow=narrow,
                )
            )
        except Exception as e:
            return _describe(e, None)
        self._pages[key] = page
        if len(self._pages) > CACHE_SIZE:
            self._pages.popitem(last=False)
        return page


def version() -> str:
    """
    Return the versions the footer shows.

    Returns
    -------
    str
        JSON object: ``jitterbug``, ``ruptures``, ``bcp`` (what runs the Bayesian
        detector) and ``python``.
    """
    return json.dumps(
        {
            "jitterbug": metadata.version("jitterbug-inference"),
            "ruptures": metadata.version("ruptures"),
            "bcp": bcp_implementation(),
            "python": platform.python_version(),
        }
    )


def bcp_implementation() -> str:
    """
    Say what ``bayesian_changepoint_detection`` is: the real package or the NumPy port.

    Returns
    -------
    str
        For example ``NumPy port of bayesian-changepoint==1.3.0``, or ``not installed``.
    """
    try:
        import bayesian_changepoint_detection as package
    except ImportError:
        return "not installed"
    ported = getattr(package, "PORTED_FROM", None)
    if ported:
        return f"NumPy port of {ported}"
    return f"bayesian-changepoint {metadata.version('bayesian-changepoint')}"


def analyze_upload(path: str, settings: str, input_options: str, narrow: bool) -> str:
    """
    Analyze a file the visitor chose, and delete the worker's copy, whatever happens.

    Parameters
    ----------
    path : str
        Copy of the file in the worker's in-memory file system; its name is the visitor's.
    settings : str
        JSON object of `Settings` fields.
    input_options : str
        JSON object of ``InputConfig`` fields; empty values keep the default.
    narrow : bool
        Draw the portrait figure.

    Returns
    -------
    str
        JSON page, or error.
    """
    file = Path(path)
    try:
        if file.stat().st_size > LIMITS.upload_mb * 2**20:
            raise AnalysisError(f"The file is larger than {LIMITS.upload_mb} MB.")
        options = {k: str(v).strip() for k, v in json.loads(input_options).items()}
        config = _config(settings, **{k: v for k, v in options.items() if v})
        analysis = runner.analyze(file, config)
        return json.dumps(result_page(analysis, config, file.name, file.name, narrow=narrow))
    except Exception as e:
        return _describe(e, file)
    finally:
        file.unlink(missing_ok=True)


def _detector_order(detector: str) -> int:
    """Offered detectors first, in their order, then the others."""
    return BROWSER_DETECTORS.index(detector) if detector in BROWSER_DETECTORS else 99


def _config(settings: str, **input_options: Any) -> JitterbugConfig:
    """Build the configuration, refusing a detector that cannot run in the browser."""
    choice = Settings.from_page(json.loads(settings))
    if choice.detector not in BROWSER_DETECTORS:
        raise AnalysisError(
            f"The {choice.detector} detector does not run in the browser. Choose "
            f"{' or '.join(BROWSER_DETECTORS)}, or install Jitterbug on your computer."
        )
    return choice.to_config(**input_options)


async def fetch_range(url: str, range_header: str) -> tuple[bytes, int]:
    """
    Make one range request with the browser's ``fetch``.

    Parameters
    ----------
    url : str
        Address of the file.
    range_header : str
        Value of the ``Range`` header, such as ``bytes=-65536``.

    Returns
    -------
    tuple[bytes, int]
        The body, and the size of the whole file.

    Raises
    ------
    OSError
        If the server answers with an error.
    """
    from pyodide.http import pyfetch  # only in Pyodide

    response = await pyfetch(url, headers={"Range": range_header})
    if response.status not in (200, 206):
        raise OSError(f"HTTP {response.status} for {url.rsplit('/', 1)[-1]}")
    body = await response.bytes()
    if response.status == 200:  # the server ignored the range and sent the whole file
        return _slice(body, range_header), len(body)
    total = response.headers.get("content-range", "").rpartition("/")[2]
    return body, int(total) if total.isdigit() else len(body)


def _slice(body: bytes, range_header: str) -> bytes:
    """Cut the requested range out of a whole file."""
    first, _, last = range_header.removeprefix("bytes=").partition("-")
    if not first:
        return body[-int(last) :]
    return body[int(first) : int(last) + 1 if last else None]


def _describe(error: Exception, file: Path | None) -> str:
    """Turn any failure into a message for the visitor."""
    if isinstance(error, AnalysisError):
        return _error(str(error))
    if isinstance(error, ValidationError):
        return _error("; ".join(f"{i['loc'][-1]}: {i['msg']}" for i in error.errors()))
    text = str(error)
    if isinstance(error, MemoryError) or "alloc" in text.lower():
        return _error(OUT_OF_MEMORY)
    if not isinstance(error, ValueError | ImportError | OSError):
        where = "".join(traceback.format_tb(error.__traceback__))
        logger.error("Analysis failed: %s: %s\n%s", type(error).__name__, text, where)
        return _error(f"The analysis failed with an unexpected error ({type(error).__name__}).")
    if file is not None:
        text = text.replace(str(file), file.name)
        return _error(f"Jitterbug could not read this input: {text}")
    return _error(text)


def _error(message: str) -> str:
    return json.dumps({"error": message})
