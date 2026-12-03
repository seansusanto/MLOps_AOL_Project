import argparse
import os
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from prefect import flow, task

from mlops.data import DATASET, ingest, prepare
from mlops.model import active_release, publish, read_json, rollback, score, train, write_json, write_predictions
from mlops.monitoring import compare
from mlops.report import write_dashboard


ROOT = Path(__file__).resolve().parents[1]


@task(name="Train, evaluate and track in W&B", persist_result=False)
def train_and_evaluate(dataset, release, config, provenance):
    import wandb

    commit = None
    if git := shutil.which("git"):
        revision = subprocess.run([git, "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        commit = revision.stdout.strip() or None
    packages = {name: version(name) for name in ("ultralytics", "torch", "prefect", "wandb", "Pillow")}
    metadata = {"version": release.name, "config": config, "data": provenance,
                "git_commit": commit, "packages": packages}
    with wandb.init(project="sampah_mlops_gslc", name=release.name, config=metadata,
                    mode=os.environ.get("WANDB_MODE", "offline"), dir=str(release.parent.parent)) as run:
        checkpoint = train(dataset, release, config)
        rows, baseline = score(checkpoint, dataset / "test", config["imgsz"], config["batch"],
                               config["device"], labeled=True)
        run.log({"test/top1_accuracy": baseline["accuracy"],
                 "test/inference_ms_per_image": baseline["inference_ms_per_image"],
                 "test/images": baseline["images"]})
        metadata.update({"baseline": baseline, "wandb_run_id": run.id})
        write_predictions(release / "holdout_predictions.csv", rows, release.name)
    return metadata


@flow(name="Garbage classifier training and promotion", persist_result=False)
def training_flow(registry, config, min_accuracy, extra=None, expected_active=None):
    release = registry / "releases" / uuid4().hex
    release.mkdir(parents=True)
    root = task(ingest, name="Ingest images", persist_result=False)(config["source"])
    dataset = release / "dataset"
    provenance = task(prepare, name="Validate and split data", persist_result=False)(root, dataset, config["seed"], extra)
    provenance["source_path"] = str(root)
    if expected_active:
        incumbent = read_json(registry / "releases" / expected_active / "metadata.json")
        if provenance["splits"]["test"] != incumbent["data"]["splits"]["test"]:
            raise ValueError("Holdout changed. Use the original dataset and seed for retraining.")
        if not set(incumbent["data"]["extra_hashes"]) < set(provenance["extra_hashes"]):
            raise ValueError("Include all previously reviewed images and at least one new labeled image.")
    metadata = train_and_evaluate(dataset, release, config, provenance)
    result = task(publish, name="Evaluate promotion gate", persist_result=False)(
        registry, release, metadata, min_accuracy, expected_active,
    )
    print(f"{release}: {result['status']} at accuracy {result['baseline']['accuracy']:.3f}")
    return result


@flow(name="Batch inference and monitoring", persist_result=False)
def batch_flow(registry, images, labeled, device):
    release = active_release(registry)
    metadata = read_json(release / "metadata.json")
    config = metadata["config"]
    rows, metrics = task(score, name="Predict batch", persist_result=False)(
        release / "model.pt", images, config["imgsz"], config["batch"], device, labeled,
    )
    baseline = metadata["baseline"]
    report = {"version": release.name, "baseline": baseline, "current": metrics,
              **task(compare, name="Check drift and performance", persist_result=False)(baseline, metrics)}
    output = registry / "batches" / uuid4().hex
    output.mkdir(parents=True)
    write_predictions(output / "predictions.csv", rows, release.name)
    write_dashboard(output / "dashboard.html", report)
    write_json(output / "monitoring.json", report)
    print(f"Batch results: {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description="Garbage classification MLOps pipeline")
    parser.add_argument("--registry", type=Path, default=ROOT / "artifacts")
    commands = parser.add_subparsers(dest="command", required=True)

    initial = commands.add_parser("train", help="Train and promote an initial model")
    initial.add_argument("--source", default=DATASET, help="Kaggle dataset handle or local class folder")
    initial.add_argument("--weights", type=Path, default=ROOT / "yolo11s-cls.pt")
    initial.add_argument("--seed", type=int, default=42)
    initial.add_argument("--imgsz", type=int, default=256)
    initial.add_argument("--batch", type=int, default=32)
    initial.add_argument("--epochs", type=int, default=2)
    initial.add_argument("--device", default="cpu")
    initial.add_argument("--min-accuracy", type=float, default=0.75)

    batch = commands.add_parser("batch", help="Predict images and write a monitoring dashboard")
    batch.add_argument("--images", type=Path, required=True)
    batch.add_argument("--labeled", action="store_true")
    batch.add_argument("--device", default="cpu")

    update = commands.add_parser("retrain", help="Retrain with reviewed labels after a monitoring alert")
    update.add_argument("--report", type=Path, required=True)
    update.add_argument("--extra", type=Path, required=True)
    update.add_argument("--device", default="cpu")
    update.add_argument("--source", help="Original dataset folder at a new path")

    revert = commands.add_parser("rollback", help="Reactivate a previously promoted version")
    revert.add_argument("version")
    args = parser.parse_args()
    registry = args.registry.resolve()

    if args.command == "batch":
        batch_flow(registry, args.images.resolve(), args.labeled, args.device)
        return
    if args.command == "rollback":
        rollback(registry, args.version)
        print(f"Active model: {args.version}")
        return
    if args.command == "retrain":
        active = active_release(registry)
        report = read_json(args.report)
        if active.name != report["version"] or not report["alerts"]:
            parser.error("Retraining requires a monitoring alert from the currently active model")
        old = read_json(active / "metadata.json")
        config = old["config"] | {"device": args.device, "weights": str(active / "model.pt")}
        if args.source is not None:
            config["source"] = args.source
        result = training_flow(registry, config, old["min_accuracy"], args.extra.resolve(), active.name)
    else:
        if min(args.epochs, args.imgsz, args.batch) < 1 or not 0 <= args.min_accuracy <= 1:
            parser.error("epochs, imgsz and batch must be positive, and min-accuracy must be between 0 and 1")
        if not args.weights.is_file():
            parser.error(f"Weights file not found: {args.weights}")
        source = str(Path(args.source).resolve()) if Path(args.source).is_dir() else args.source
        config = {"source": source, "weights": str(args.weights.resolve()), "seed": args.seed,
                  "imgsz": args.imgsz, "batch": args.batch, "epochs": args.epochs,
                  "device": args.device, "lr0": 0.0005, "dropout": 0.0}
        result = training_flow(registry, config, args.min_accuracy)
    if result["status"] != "promoted":
        parser.exit(1, f"Candidate rejected ({result['rejection_reason']}).\n")


if __name__ == "__main__":
    main()
