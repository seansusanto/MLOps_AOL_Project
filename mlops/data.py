import hashlib
import random
import shutil
from collections import defaultdict
from pathlib import Path


DATASET = "sumn2u/garbage-classification-v2"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def image_paths(folder):
    if not folder.is_dir():
        raise ValueError(f"Image folder does not exist: {folder}")
    paths = sorted(path for path in folder.rglob("*")
                   if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise ValueError(f"No supported images found in {folder}")
    return paths


def ingest(source):
    if Path(source).is_dir():
        root = Path(source).resolve()
    elif source == DATASET or source.startswith(f"{DATASET}/versions/"):
        import kagglehub

        root = Path(kagglehub.dataset_download(source))
    else:
        raise ValueError(f"Expected a local class folder or a Kaggle dataset version: {source}")
    standardized = root / "standardized_256"
    return standardized if standardized.is_dir() else root


def labeled_images(folder):
    for path in image_paths(folder):
        relative = path.relative_to(folder)
        if len(relative.parts) != 2:
            raise ValueError(f"Expected <class>/<image>, found {relative}")
        yield relative.parts[0], path, hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root, target, seed, extra=None):
    seen = {}
    by_class = defaultdict(list)

    def add_unique(label, path, digest, images):
        if digest in seen:
            if seen[digest] != label:
                raise ValueError(f"Identical images have conflicting labels: {path}")
            return
        seen[digest] = label
        images.append((label, path, digest))

    for label, path, digest in labeled_images(root):
        add_unique(label, path, digest, by_class[label])
    if len(by_class) < 2:
        raise ValueError("Training requires at least two classes")

    splits = {"train": [], "val": [], "test": []}
    rng = random.Random(seed)
    for label, images in sorted(by_class.items()):
        if len(images) < 3:
            raise ValueError(f"Class {label!r} needs at least three unique images")
        images.sort(key=lambda image: image[2])
        rng.shuffle(images)
        holdout_count = max(1, round(len(images) * 0.1))
        splits["test"].extend(images[:holdout_count])
        splits["val"].extend(images[holdout_count:2 * holdout_count])
        splits["train"].extend(images[2 * holdout_count:])

    additions = []
    if extra is not None:
        for label, path, digest in labeled_images(extra):
            if label not in by_class:
                raise ValueError(f"Unexpected retraining class {label!r}: {path}")
            add_unique(label, path, digest, additions)
        if not additions:
            raise ValueError("Retraining requires new labeled images")
        splits["train"].extend(additions)

    from PIL import Image

    metadata = {"classes": sorted(by_class), "extra_hashes": sorted(image[2] for image in additions), "splits": {}}
    for split, images in splits.items():
        fingerprint = hashlib.sha256()
        for label, path, digest in sorted(images, key=lambda image: (image[0], image[2])):
            try:
                with Image.open(path) as image:
                    image.load()
            except OSError as exc:
                raise ValueError(f"Cannot decode image: {path}") from exc
            folder = target / split / label
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, folder / f"{digest}{path.suffix.lower()}")
            fingerprint.update(f"{label}\0{digest}\n".encode())
        metadata["splits"][split] = {"count": len(images), "sha256": fingerprint.hexdigest()}
    return metadata
