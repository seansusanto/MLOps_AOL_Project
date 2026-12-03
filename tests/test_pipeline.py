import csv
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from mlops.data import prepare
from mlops.model import active_release, promotion_reason, publish, read_json, rollback
from mlops.monitoring import compare, summarize
from mlops.report import write_dashboard


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def class_folder(tmp_path):
    root = tmp_path / "images"
    for index, label in enumerate(("paper", "plastic")):
        folder = root / label
        folder.mkdir(parents=True)
        for number in range(5):
            Image.new("RGB", (64, 64), (index * 200, number * 40, 20)).save(folder / f"{number}.png")
    return root


def test_split_keeps_duplicates_out_and_preserves_the_holdout(class_folder, tmp_path):
    shutil.copyfile(class_folder / "paper/0.png", class_folder / "paper/duplicate.png")
    base = prepare(class_folder, tmp_path / "prepared", seed=42)
    extra = tmp_path / "reviewed"
    (extra / "paper").mkdir(parents=True)
    Image.new("RGB", (64, 64), (2, 0, 77)).save(extra / "paper/new.png")
    updated = prepare(class_folder, tmp_path / "updated", seed=42, extra=extra)
    assert base["splits"]["train"]["count"] == 6
    assert updated["splits"]["train"]["count"] == 7
    assert base["splits"]["val"] == updated["splits"]["val"]
    assert base["splits"]["test"] == updated["splits"]["test"]
    assert len({path.stem for path in (tmp_path / "updated").rglob("*.png")}) == 11


def test_split_rejects_conflicting_labels(class_folder, tmp_path):
    shutil.copyfile(class_folder / "paper/0.png", class_folder / "plastic/conflict.png")
    with pytest.raises(ValueError, match="conflicting labels"):
        prepare(class_folder, tmp_path / "prepared", seed=42)


def test_drift_alerts_and_dashboard_without_labels(tmp_path):
    reference = summarize([{"prediction": "paper", "actual": "paper", "confidence": 0.9,
                            "brightness": 40}] * 40, elapsed_seconds=2)
    rows = [{"prediction": "plastic", "actual": None, "confidence": 0.5, "brightness": 200}] * 40
    batch = summarize(rows, elapsed_seconds=3)
    comparison = compare(reference, batch)
    assert comparison["alerts"] == ["data_drift", "prediction_drift"]
    assert comparison["accuracy_drop"] is None
    output = tmp_path / "dashboard.html"
    write_dashboard(output, {"version": "local", "baseline": reference, "current": batch, **comparison})
    assert "prediction_drift" in output.read_text(encoding="utf-8")
    assert compare(reference, summarize(rows[:2], 1))["alerts"] == []


def test_labeled_monitoring_detects_accuracy_drop_at_constant_prediction_mix():
    good = [{"prediction": "paper", "actual": "paper", "confidence": 0.9, "brightness": 40}] * 40
    bad = [{**row, "actual": "plastic"} for row in good]
    report = compare(summarize(good, 2), summarize(bad, 2))
    assert report["alerts"] == ["accuracy_degradation"]
    assert compare(summarize(good[:36] + bad[:4], 2),
                   summarize(good[:32] + bad[:8], 2))["alerts"] == ["accuracy_degradation"]


def test_candidate_must_match_the_holdout_and_active_accuracy():
    def candidate(accuracy, fingerprint):
        return {"baseline": {"accuracy": accuracy}, "data": {"splits": {"test": fingerprint}}}

    active = candidate(0.8, "same")
    assert promotion_reason(candidate(0.77, "same"), active, 0.75) == "worse_than_active_model"
    assert promotion_reason(candidate(0.95, "changed"), active, 0.75) == "holdout_changed"
    assert promotion_reason(candidate(0.6, "same"), None, 0.75) == "below_minimum_accuracy"
    assert promotion_reason(candidate(0.9, "same"), active, 0.75) is None


def test_registry_keeps_active_model_on_rejection_and_supports_rollback(tmp_path):
    registry = tmp_path / "artifacts"
    versions = [registry / "releases" / (name * 32) for name in ("a", "b", "c")]
    for release, accuracy in zip(versions, [0.8, 0.7, 0.9], strict=True):
        release.mkdir(parents=True)
        (release / "model.pt").touch()
        metadata = {"baseline": {"accuracy": accuracy}, "data": {"splits": {"test": "same"}}}
        publish(registry, release, metadata, 0.75)
    assert active_release(registry) == versions[2]
    assert read_json(versions[1] / "metadata.json")["status"] == "rejected"
    with pytest.raises(ValueError, match="no previously promoted checkpoint"):
        rollback(registry, versions[1].name)
    rollback(registry, versions[0].name)
    assert active_release(registry) == versions[0]


@pytest.mark.integration
def test_train_and_run_real_batch(class_folder, tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("PREFECT_HOME", str(tmp_path / "prefect"))
    monkeypatch.setenv("PREFECT_SERVER_ANALYTICS_ENABLED", "false")
    registry = tmp_path / "artifacts"
    command = [sys.executable, "-m", "mlops.pipeline", "--registry", str(registry)]
    subprocess.run([*command, "train", "--source", str(class_folder), "--weights", str(ROOT / "yolo11n-cls.pt"),
                    "--epochs", "1", "--imgsz", "64", "--batch", "2", "--min-accuracy", "0"],
                   cwd=ROOT, check=True, timeout=300)
    active = read_json(registry / "active.json")["version"]
    release = registry / "releases" / active
    assert (release / "model.pt").is_file()
    assert read_json(release / "metadata.json")["wandb_run_id"]
    assert list((registry / "wandb").glob("offline-run-*/run-*.wandb"))

    subprocess.run([*command, "batch", "--images", str(release / "dataset/test"), "--labeled"],
                   cwd=ROOT, check=True, timeout=120)
    report_path, = (registry / "batches").glob("*/monitoring.json")
    assert read_json(report_path)["current"]["labeled_images"] == 2
    assert report_path.with_name("dashboard.html").is_file()
    with report_path.with_name("predictions.csv").open(encoding="utf-8", newline="") as handle:
        predictions = list(csv.DictReader(handle))
    assert {row["model_version"] for row in predictions} == {active}
    assert all(row["prediction"] in {"paper", "plastic"} for row in predictions)
