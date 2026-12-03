from pathlib import Path
import nbformat


ROOT = Path(__file__).resolve().parents[1]

NOTEBOOK_PATH = ROOT / "Klasifikasi_Sampah(2).ipynb"
MODEL_PATH = ROOT / "best.pt"


def test_notebook_exists():
    assert NOTEBOOK_PATH.is_file()


def test_notebook_is_valid():
    notebook = nbformat.read(
        NOTEBOOK_PATH,
        as_version=4
    )

    nbformat.validate(notebook)

    assert len(notebook.cells) > 0


def test_training_components_exist():
    notebook = nbformat.read(
        NOTEBOOK_PATH,
        as_version=4
    )

    code = "\n".join(
        cell.source
        for cell in notebook.cells
        if cell.cell_type == "code"
    )

    required_components = [
        "kagglehub.dataset_download",
        "from ultralytics import YOLO",
        "wandb.sweep",
        "wandb.agent",
        "model.train("
    ]

    for component in required_components:
        assert component in code, (
            f"Missing component: {component}"
        )


def test_model_weights_exist():
    assert MODEL_PATH.is_file()
    assert MODEL_PATH.stat().st_size > 0