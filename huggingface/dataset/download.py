# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "huggingface_hub>=2.0",
#     "pandas>=2.0",
#     "pyarrow>=14.0.1",
#     "typer>=0.12",
# ]
# ///
"""
Download the Jitterbug TSLP RTT dataset from Hugging Face and check it.

Fetches the version pinned by ``manifest.json`` (``repo_id`` and ``revision``) and runs
``validate.py`` on it, so a file that differs from the digests kept in Git is reported. The
default folder is ignored by Git.

    uv run huggingface/dataset/download.py
    uv run huggingface/dataset/download.py FOLDER
"""

from pathlib import Path
from typing import Annotated

import typer
from validate import HERE, Manifest, load_manifest, report, validate_folder

# Typer's own tracebacks can print local variables, and those of the Hugging Face client
# may hold the access token.
app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)


def download(folder: Path, manifest: Manifest) -> None:
    """
    Fetch the card and the data files of the pinned version into ``folder``.

    Parameters
    ----------
    folder : Path
        Destination; created if needed.
    manifest : Manifest
        Repository, revision and files to fetch.
    """
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=manifest.repo_id,
        repo_type="dataset",
        revision=manifest.revision,
        local_dir=folder,
        allow_patterns=["README.md", *manifest.files],
    )


@app.command()
def main(
    folder: Annotated[Path, typer.Argument(help="Destination folder.")] = HERE / "data",
) -> None:
    """Download the pinned version of the dataset and validate it."""
    manifest = load_manifest()
    download(folder, manifest)
    report(validate_folder(folder, manifest), folder)


if __name__ == "__main__":
    app()
