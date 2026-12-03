import csv
import json
import shutil
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from mlops.data import image_paths
from mlops.monitoring import summarize


def write_json(path, data):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def train(dataset, run_dir, config):
    from ultralytics import YOLO, settings

    # This pipeline logs explicitly so W&B also works in offline mode.
    settings.update({"wandb": False})
    model = YOLO(config["weights"])
    model.train(
        data=str(dataset), project=str(run_dir), name="training", exist_ok=True,
        epochs=config["epochs"], imgsz=config["imgsz"], batch=config["batch"],
        lr0=config["lr0"], dropout=config["dropout"], seed=config["seed"],
        device=config["device"], optimizer="AdamW", workers=0, plots=False, amp=False,
    )
    checkpoint = Path(model.trainer.save_dir) / "weights" / "best.pt"
    shutil.copyfile(checkpoint, run_dir / "model.pt")
    return run_dir / "model.pt"


def score(checkpoint, folder, imgsz, batch, device, labeled=False):
    from PIL import Image, ImageOps, ImageStat
    from ultralytics import YOLO

    paths = image_paths(folder)
    model = YOLO(str(checkpoint))
    classes = set(model.names.values())
    rows = []
    elapsed = 0.0
    for start in range(0, len(paths), batch):
        inputs, brightness, labels = [], [], []
        chunk = paths[start:start + batch]
        for path in chunk:
            relative = path.relative_to(folder)
            label = relative.parts[0] if labeled else None
            if labeled and (len(relative.parts) != 2 or label not in classes):
                raise ValueError(f"Expected <known class>/<image>, found {relative}")
            with Image.open(path) as original:
                image = ImageOps.exif_transpose(original).convert("RGB")
            inputs.append(image)
            brightness.append(ImageStat.Stat(image.convert("L")).mean[0])
            labels.append(label)

        started = perf_counter()
        predictions = model.predict(inputs, imgsz=imgsz, batch=batch, device=device, verbose=False)
        elapsed += perf_counter() - started
        for path, prediction, level, label in zip(chunk, predictions, brightness, labels, strict=True):
            rows.append({"image": path.relative_to(folder).as_posix(), "actual": label,
                         "prediction": prediction.names[prediction.probs.top1],
                         "confidence": float(prediction.probs.top1conf), "brightness": level})
    return rows, summarize(rows, elapsed)


def write_predictions(output, rows, version):
    with output.open("w", newline="", encoding="utf-8") as handle:
        columns = ["model_version", "image", "actual", "prediction", "confidence", "brightness"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({"model_version": version, **row} for row in rows)


def active_release(registry):
    version = read_json(registry / "active.json")["version"]
    return registry / "releases" / version


def promotion_reason(candidate, incumbent, min_accuracy):
    accuracy = candidate["baseline"]["accuracy"]
    if incumbent is not None:
        if incumbent["data"]["splits"]["test"] != candidate["data"]["splits"]["test"]:
            return "holdout_changed"
        if accuracy < incumbent["baseline"]["accuracy"]:
            return "worse_than_active_model"
    if accuracy < min_accuracy:
        return "below_minimum_accuracy"
    return None


def publish(registry, release, metadata, min_accuracy, expected_active=None):
    from filelock import FileLock

    with FileLock(str(registry / ".promotion.lock")):
        pointer = registry / "active.json"
        active = active_release(registry) if pointer.exists() else None
        incumbent = read_json(active / "metadata.json") if active else None
        reason = promotion_reason(metadata, incumbent, min_accuracy)
        if expected_active is not None and (active is None or active.name != expected_active):
            reason = "active_model_changed_during_retraining"
        metadata["status"] = "rejected" if reason else "promoted"
        metadata["rejection_reason"] = reason
        metadata["min_accuracy"] = min_accuracy
        write_json(release / "metadata.json", metadata)
        if not reason:
            write_json(pointer, {"version": release.name})
    return metadata


def rollback(registry, version):
    from filelock import FileLock

    if len(version) != 32 or any(letter not in "0123456789abcdef" for letter in version):
        raise ValueError("Enter a model version from the model registry")
    with FileLock(str(registry / ".promotion.lock")):
        release = registry / "releases" / version
        if not (release / "model.pt").is_file() or read_json(release / "metadata.json")["status"] != "promoted":
            raise ValueError(f"Version {version} has no previously promoted checkpoint")
        write_json(registry / "active.json", {"version": version})
