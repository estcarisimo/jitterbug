"""The Gradio page."""

import functools
import html
import logging
from importlib.metadata import version
from pathlib import Path

import gradio as gr
import pandas as pd
from pydantic import ValidationError

from jitterbug.models import InputConfig

from . import runner
from .dataset import (
    DATASET_REPO_ID,
    RTT_COLUMN,
    RTT_FILE,
    SERIES_COLUMN,
    Dataset,
)
from .page import LABEL_COLUMNS, PERIOD_COLUMNS, Page, error_page, result_page
from .runner import LIMITS, AnalysisError
from .settings import (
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

PAPER_URL = "https://estcarisimo.github.io/assets/pdf/papers/2022-pam-jitterbug.pdf"
LABELS_URL = "https://doi.org/10.1145/3230543.3230549"
REPOSITORY_URL = "https://github.com/estcarisimo/jitterbug"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_REPO_ID}"
FORMATS_URL = "https://estcarisimo.github.io/jitterbug/INPUT_FORMATS/"

EXAMPLES = {
    "s106": "Daily congestion (the example of the paper)",
    "s019": "Daily congestion, higher peaks",
    "s021": "No congestion: the RTT steps up for most of a day",
    "s105": "Hard case: several level shifts, as after route changes",
    "s046": "Hard case: congestion from day 6; the detectors disagree",
}
"""Curated series, the first one shown on load."""

DATASET_SOURCE = "Dataset series"
UPLOAD_SOURCE = "Your file"

FILE_TYPES = [
    *(".csv", ".tsv", ".txt", ".json", ".jsonl", ".parquet", ".pq", ".arrow", ".feather"),
    *(".gz", ".zst", ".bz2", ".xz"),
]
UPLOAD_LIFETIME_SECONDS = 600
"""Age at which Gradio removes a file that was uploaded but never analyzed."""

CSS = """
.jb-figure { width: 100%; height: auto; border-radius: 8px; }
.jb-error { padding: 12px 16px; border-left: 4px solid #dc3c3d;
  background: var(--background-fill-secondary); }
.jb-download { display: inline-block; margin: 0 12px 8px 0; padding: 8px 14px;
  border: 1px solid var(--border-color-primary); border-radius: 8px; text-decoration: none; }
.jb-note { padding: 8px 12px; background: var(--block-background-fill); }
.jb-results pre { white-space: pre-wrap; overflow-wrap: anywhere; }
"""


def analyze_series(dataset: Dataset, series_id: str, settings: Settings) -> Page:
    """
    Analyze one series of the dataset.

    Parameters
    ----------
    dataset : Dataset
        The dataset.
    series_id : str
        Series identifier.
    settings : Settings
        Visitor's choices.

    Returns
    -------
    Page
        The result.

    Raises
    ------
    AnalysisError
        With a message for the visitor.
    """
    if series_id not in dataset.series.index:
        raise AnalysisError("Choose a series of the dataset.")
    # The same options reproduce the run with the CLI on the complete rtt.parquet.
    config = settings.to_config(rtt_column=RTT_COLUMN, series={SERIES_COLUMN: series_id})
    analysis = runner.run(dataset.samples(series_id), config)
    return result_page(analysis, config, series_id, RTT_FILE, dataset.labels(series_id))


def analyze_upload(path: Path | None, settings: Settings, input_options: dict[str, str]) -> Page:
    """
    Analyze an uploaded file and delete it, whatever happens.

    Parameters
    ----------
    path : Path | None
        Temporary copy of the upload; ``None`` when nothing was uploaded.
    settings : Settings
        Visitor's choices.
    input_options : dict[str, str]
        Fields of ``InputConfig``; empty values keep the default.

    Returns
    -------
    Page
        The result.

    Raises
    ------
    AnalysisError
        With a message for the visitor.
    """
    if path is None:
        raise AnalysisError("Choose a file first.")
    try:
        if path.stat().st_size > LIMITS.upload_mb * 2**20:
            raise AnalysisError(f"The file is larger than {LIMITS.upload_mb} MB.")
        config = settings.to_config(**{k: v.strip() for k, v in input_options.items() if v.strip()})
        return result_page(runner.run(path, config), config, path.name, path.name)
    finally:
        path.unlink(missing_ok=True)


def build(dataset: Dataset) -> gr.Blocks:
    """
    Build the page.

    Parameters
    ----------
    dataset : Dataset
        The dataset to offer.

    Returns
    -------
    gr.Blocks
        The application, not started.
    """
    cached_series = functools.lru_cache(maxsize=32)(functools.partial(analyze_series, dataset))

    def on_analyze(
        source: str,
        series_id: str | None,
        upload: str | None,
        time_column: str,
        rtt_column: str,
        time_unit: str,
        rtt_unit: str,
        *choices: str | float,
    ) -> tuple[str, dict, str, pd.DataFrame, pd.DataFrame, str, None]:
        """Run the chosen analysis; the last output empties the upload box."""
        detector, method, interval, change_point_threshold, latency_threshold = choices
        settings = Settings(
            str(detector),
            str(method),
            int(interval),
            float(change_point_threshold),
            float(latency_threshold),
        )
        try:
            if source == UPLOAD_SOURCE:
                options = {
                    "time_column": time_column,
                    "rtt_column": rtt_column,
                    "time_unit": time_unit,
                    "rtt_unit": rtt_unit,
                }
                page = analyze_upload(Path(upload) if upload else None, settings, options)
            else:
                page = cached_series(series_id or "", settings)
        except AnalysisError as e:
            page = error_page(str(e))
        except ValidationError as e:
            page = error_page("; ".join(f"{i['loc'][-1]}: {i['msg']}" for i in e.errors()))
        details = gr.update(visible=bool(page.figure))
        return (
            *(page.summary, details, page.figure, page.periods, page.labels, page.downloads),
            None,
        )

    defaults = Settings()
    input_defaults = InputConfig()
    series_choices = [
        (f"{series_id}: {row.days} days, {row.n_samples:,} samples", series_id)
        for series_id, row in dataset.series.iterrows()
    ]
    first = next(iter(EXAMPLES))

    with gr.Blocks(
        title="Jitterbug demo",
        analytics_enabled=False,
        delete_cache=(UPLOAD_LIFETIME_SECONDS // 2, UPLOAD_LIFETIME_SECONDS),
    ) as app:
        gr.Markdown(
            "# Jitterbug: congestion inference from RTT\n"
            "Jitterbug looks for periods in which the minimum round-trip time of a network path "
            "goes up **and** its jitter changes, and reports them as congested. Pick a series "
            f"or upload your own. Method: [PAM 2022 paper]({PAPER_URL})."
        )
        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                source = gr.Radio(
                    [DATASET_SOURCE, UPLOAD_SOURCE],
                    value=DATASET_SOURCE,
                    label="Data",
                )
                with gr.Group() as dataset_group:
                    example = gr.Radio(
                        [(f"{key}: {text}", key) for key, text in EXAMPLES.items()],
                        value=first,
                        label="Examples",
                    )
                    series = gr.Dropdown(
                        series_choices,
                        value=first,
                        label=f"Or any of the {len(series_choices)} series",
                    )
                with gr.Group(visible=False) as upload_group:
                    upload = gr.File(
                        label=f"RTT samples, up to {LIMITS.upload_mb} MB and {LIMITS.rows:,} rows",
                        file_types=FILE_TYPES,
                        height=140,
                    )
                    gr.Markdown(
                        f"A CSV with the columns `{input_defaults.time_column}` (Unix seconds) and "
                        "`values` (milliseconds) needs no options; "
                        f"[other formats]({FORMATS_URL}) work too. The file is deleted from the "
                        "server after each analysis.",
                        elem_classes="jb-note",
                    )
                    with gr.Accordion("File options", open=False):
                        time_column = gr.Textbox(
                            input_defaults.time_column, label="Time column", max_length=100
                        )
                        rtt_column = gr.Textbox(
                            "", label="RTT column", placeholder="automatic", max_length=100
                        )
                        time_unit = gr.Dropdown(
                            list(TIME_UNITS), value=input_defaults.time_unit, label="Time unit"
                        )
                        rtt_unit = gr.Dropdown(
                            list(RTT_UNITS), value=input_defaults.rtt_unit, label="RTT unit"
                        )
                with gr.Group():
                    detector = gr.Radio(
                        [(DETECTOR_LABELS.get(d, d), d) for d in reversed(DETECTORS)],
                        value=defaults.detector,
                        label="Change point detector",
                    )
                    method = gr.Radio(
                        [(METHOD_LABELS.get(m, m), m) for m in METHODS],
                        value=defaults.method,
                        label="Jitter method",
                    )
                    with gr.Accordion("More settings", open=False):
                        interval = gr.Dropdown(
                            list(INTERVAL_CHOICES),
                            value=defaults.interval_minutes,
                            label="Minimum-RTT interval (minutes)",
                            info="Long series need a longer one",
                        )
                        change_point_threshold = gr.Slider(
                            0,
                            1,
                            value=defaults.change_point_threshold,
                            step=0.05,
                            label="Change point threshold",
                        )
                        latency_threshold = gr.Slider(
                            0.1,
                            10,
                            value=defaults.latency_threshold,
                            step=0.1,
                            label="Latency jump threshold (ms)",
                        )
                button = gr.Button("Analyze", variant="primary")
            with gr.Column(scale=3, min_width=320, elem_classes="jb-results"):
                summary = gr.HTML()
                with gr.Column(visible=False) as details:
                    figure = gr.HTML(padding=False)
                    periods = gr.Dataframe(
                        headers=PERIOD_COLUMNS,
                        label="Periods between change points",
                        interactive=False,
                        max_height=360,
                    )
                    gr.Markdown(
                        "The time before the first comparison and after the last change point is "
                        "not classified. The jitter metric is the Kolmogorov-Smirnov statistic for "
                        "the KS test, and the change of the mean jitter dispersion (ms) otherwise."
                    )
                    downloads = gr.HTML()
                    with gr.Accordion("Daily labels of this series", open=False) as label_section:
                        gr.Markdown(
                            "One label per UTC day, as the pipeline of "
                            f"[Dhamdhere et al. (SIGCOMM 2018)]({LABELS_URL}) "
                            "assigned it. They are **the output of another inference method, not "
                            "ground truth**; a disagreement does not say which one is wrong."
                        )
                        labels = gr.Dataframe(
                            headers=LABEL_COLUMNS, show_label=False, interactive=False
                        )
        gr.Markdown(_footer(dataset))

        source.change(
            lambda chosen: (
                gr.update(visible=chosen == DATASET_SOURCE),
                gr.update(visible=chosen == UPLOAD_SOURCE),
                gr.update(visible=chosen == DATASET_SOURCE),
            ),
            source,
            [dataset_group, upload_group, label_section],
            api_visibility="private",
        )
        # `input` fires for the visitor's clicks only, so these two do not trigger each other.
        example.input(lambda chosen: chosen, example, series, api_visibility="private")
        series.input(
            lambda chosen: chosen if chosen in EXAMPLES else None,
            series,
            example,
            api_visibility="private",
        )
        gr.on(
            [app.load, button.click],
            on_analyze,
            inputs=[
                *(source, series, upload, time_column, rtt_column, time_unit, rtt_unit),
                *(detector, method, interval, change_point_threshold, latency_threshold),
            ],
            outputs=[summary, details, figure, periods, labels, downloads, upload],
            concurrency_limit=2,
            api_visibility="private",
        )
    app.queue(max_size=20)
    return app


def launch(app: gr.Blocks, **options: object) -> None:
    """
    Start the server with the demo's limits and style.

    Parameters
    ----------
    app : gr.Blocks
        Output of :func:`build`.
    **options : object
        Passed to ``Blocks.launch`` (the tests use it to choose the port).
    """
    app.launch(
        css=CSS,
        max_file_size=LIMITS.upload_mb * 2**20,
        run_history=False,
        footer_links=["gradio", "settings"],
        **options,  # type: ignore[arg-type]
    )


def _footer(dataset: Dataset) -> str:
    """Return versions, links and limits."""
    release = version("jitterbug-inference")
    return (
        "---\n"
        f"[Jitterbug {release}](https://pypi.org/project/jitterbug-inference/{release}/) · "
        f"[dataset]({DATASET_URL}), {html.escape(dataset.origin)} · "
        f"[paper]({PAPER_URL}) · [source code]({REPOSITORY_URL})\n\n"
        f"Limits: {LIMITS.upload_mb} MB and {LIMITS.rows:,} rows per file, "
        f"{LIMITS.intervals:,} minimum-RTT intervals and {LIMITS.seconds:.0f} seconds per "
        "analysis. For more, `pip install jitterbug-inference`."
    )
