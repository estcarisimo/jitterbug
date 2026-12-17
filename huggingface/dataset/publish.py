# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "huggingface_hub>=2.0",
#     "pandas>=2.0",
#     "pyarrow>=14.0.1",
#     "pyyaml>=6.0",
#     "typer>=0.12",
# ]
# ///
"""
Publish the Jitterbug TSLP RTT dataset on Hugging Face (maintainer only).

Uploads the dataset card next to this script and the three Parquet files of FOLDER in one
commit, and tags it with the ``revision`` of ``manifest.json``. It stops before any network
access if the card is unfinished or the data fails ``validate.py``. Without ``--upload`` it
only says what it would do.

The repository must exist already. The credentials are those of ``hf auth login``.

    uv run huggingface/dataset/publish.py FOLDER
    uv run huggingface/dataset/publish.py FOLDER --upload
"""

from pathlib import Path
from typing import Annotated, Any

import typer
import yaml
from validate import HERE, Manifest, contains_ip_address, load_manifest, report, validate_folder

CARD_NAME = "README.md"

# Typer's own tracebacks can print local variables, and those of the Hugging Face client
# may hold the access token.
app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)


def check_card(text: str) -> list[str]:
    """
    Check that the dataset card is ready to be published.

    Parameters
    ----------
    text : str
        The card: YAML front matter between ``---`` lines, then Markdown.

    Returns
    -------
    list[str]
        One message per problem: a TODO anywhere, no ``license`` in the front matter, or
        an IP-address-like string.
    """
    lines = text.splitlines()
    problems = [
        f"{CARD_NAME}:{number}: unfinished: {line.strip()}"
        for number, line in enumerate(lines, start=1)
        if "todo" in line.lower()
    ]
    if contains_ip_address(text):
        problems.append(f"{CARD_NAME}: contains an IP-address-like string")
    if lines[:1] != ["---"] or "---" not in lines[1:]:
        return [*problems, f"{CARD_NAME}: no YAML front matter"]
    try:
        front_matter = yaml.safe_load("\n".join(lines[1 : lines.index("---", 1)]))
    except yaml.YAMLError:
        return [*problems, f"{CARD_NAME}: the front matter is not valid YAML"]
    if not isinstance(front_matter, dict) or not front_matter.get("license"):
        problems.append(f"{CARD_NAME}: no license in the front matter")
    return problems


def upload(card: bytes, folder: Path, manifest: Manifest) -> str:
    """
    Upload the card and the data files in one commit, and tag it.

    Parameters
    ----------
    card : bytes
        Contents of the dataset card.
    folder : Path
        Folder with the validated data files.
    manifest : Manifest
        Target repository, version tag and the files to upload; nothing else is sent.

    Returns
    -------
    str
        Id of the tagged commit.

    Raises
    ------
    RuntimeError
        If the repository is missing, or already has the version tag.
    """
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    target: dict[str, Any] = {"repo_id": manifest.repo_id, "repo_type": "dataset"}
    if not api.repo_exists(**target):
        raise RuntimeError(
            f"dataset {manifest.repo_id} does not exist, or your login cannot see it; "
            "create it first"
        )
    if manifest.revision in {tag.name for tag in api.list_repo_refs(**target).tags}:
        raise RuntimeError(
            f"{manifest.repo_id} already has the tag {manifest.revision}; "
            "a new version needs a new revision in manifest.json"
        )
    operations = [CommitOperationAdd(path_in_repo=CARD_NAME, path_or_fileobj=card)]
    operations += [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=folder / name)
        for name in manifest.files
    ]
    commit = api.create_commit(
        **target, operations=operations, commit_message=f"Publish {manifest.revision}"
    )
    api.create_tag(**target, tag=manifest.revision, revision=commit.oid)
    return str(commit.oid)


@app.command()
def main(
    folder: Annotated[Path, typer.Argument(help="Folder with the three Parquet files.")],
    do_upload: Annotated[
        bool, typer.Option("--upload", help="Upload for real instead of a dry run.")
    ] = False,
) -> None:
    """Validate the card and the data, then upload them if --upload is given."""
    manifest = load_manifest()
    card = (HERE / CARD_NAME).read_bytes()
    problems = check_card(card.decode("utf-8")) + validate_folder(folder, manifest)
    report(problems, f"{CARD_NAME} and {folder}")

    files = ", ".join([CARD_NAME, *manifest.files])
    plan = f"{files} -> dataset {manifest.repo_id}, tag {manifest.revision}"
    if not do_upload:
        typer.echo(f"Dry run, nothing uploaded: {plan}. Add --upload to publish.")
        return
    try:
        oid = upload(card, folder, manifest)
    except RuntimeError as error:
        typer.echo(f"Not published: {error}", err=True)
        raise typer.Exit(1) from error
    typer.echo(f"Uploaded: {plan}, commit {oid}")


if __name__ == "__main__":
    app()
