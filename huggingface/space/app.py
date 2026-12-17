"""Entry point of the Hugging Face Space: `python app.py`."""


def main() -> None:
    """Open the dataset, build the page and start the server."""
    import logging

    from demo import runner, ui
    from demo.dataset import open_dataset

    logging.basicConfig(level=logging.WARNING)
    dataset = open_dataset()
    runner.warm_up()
    ui.launch(ui.build(dataset))


# The imports are inside `main` because each analysis process loads this file again.
if __name__ == "__main__":
    main()
