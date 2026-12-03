
from pathlib import Path
import nbformat


ROOT = Path(__file__).resolve().parents[1]

NOTEBOOK_PATH = ROOT / "Klasifikasi_Sampah.ipynb"

MODEL_PATHS = [
    ROOT / "yolo11n-cls.pt",
    ROOT / "yolo11s-cls.pt"
]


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
        "kagglehub.dataset_download(",
        "from ultralytics import YOLO",
        "wandb.login()",
        "wandb.sweep(",
        "wandb.agent(",
        "model.train(",
        "yolo11n-cls.pt",
        "yolo11s-cls.pt"
    ]

    for component in required_components:
        assert component in code, (
            f"Missing component: {component}"
        )


def test_model_weights_exist():
    for model_path in MODEL_PATHS:
        assert model_path.is_file(), (
            f"Model not found: {model_path.name}"
        )

        assert model_path.stat().st_size > 0
