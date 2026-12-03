from collections import Counter
from math import isclose
from statistics import mean


MIN_IMAGES = 30
MAX_DISTRIBUTION_SHIFT = 0.20
MAX_ACCURACY_DROP = 0.10


def summarize(rows, elapsed_seconds):
    labeled = [row for row in rows if row["actual"] is not None]
    counts = Counter(row["prediction"] for row in rows)
    brightness = Counter(str(min(9, int(row["brightness"] / 25.6))) for row in rows)
    return {
        "images": len(rows),
        "labeled_images": len(labeled),
        "accuracy": (mean(row["prediction"] == row["actual"] for row in labeled)
                     if labeled else None),
        "mean_confidence": mean(row["confidence"] for row in rows),
        "inference_ms_per_image": elapsed_seconds * 1000 / len(rows),
        "prediction_distribution": {key: count / len(rows) for key, count in counts.items()},
        "brightness_distribution": {key: count / len(rows) for key, count in brightness.items()},
    }


def distribution_shift(reference, current):
    return sum(abs(reference.get(key, 0) - current.get(key, 0))
               for key in reference.keys() | current.keys()) / 2


def compare(reference, current):
    brightness_shift = distribution_shift(reference["brightness_distribution"],
                                          current["brightness_distribution"])
    prediction_shift = distribution_shift(reference["prediction_distribution"],
                                          current["prediction_distribution"])
    accuracy_drop = None
    if current["accuracy"] is not None:
        accuracy_drop = reference["accuracy"] - current["accuracy"]

    alerts = []
    if min(reference["images"], current["images"]) >= MIN_IMAGES:
        if brightness_shift >= MAX_DISTRIBUTION_SHIFT or isclose(brightness_shift, MAX_DISTRIBUTION_SHIFT):
            alerts.append("data_drift")
        if prediction_shift >= MAX_DISTRIBUTION_SHIFT or isclose(prediction_shift, MAX_DISTRIBUTION_SHIFT):
            alerts.append("prediction_drift")
    if min(reference["labeled_images"], current["labeled_images"]) >= MIN_IMAGES:
        if accuracy_drop >= MAX_ACCURACY_DROP or isclose(accuracy_drop, MAX_ACCURACY_DROP):
            alerts.append("accuracy_degradation")

    return {"brightness_shift": brightness_shift, "prediction_shift": prediction_shift,
            "accuracy_drop": accuracy_drop, "alerts": alerts, "min_images": MIN_IMAGES}
