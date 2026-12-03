from html import escape


def write_dashboard(path, report):
    baseline = report["baseline"]
    current = report["current"]

    def percent(value):
        return "—" if value is None else f"{value:.1%}"

    metrics = [
        ("Images", baseline["images"], current["images"]),
        ("Labeled images", baseline["labeled_images"], current["labeled_images"]),
        ("Top-1 accuracy", percent(baseline["accuracy"]), percent(current["accuracy"])),
        ("Mean confidence", percent(baseline["mean_confidence"]), percent(current["mean_confidence"])),
        ("Inference ms per image", f"{baseline['inference_ms_per_image']:.1f}",
         f"{current['inference_ms_per_image']:.1f}"),
    ]
    rows = "".join(f"<tr><th scope='row'>{label}</th><td>{reference}</td><td>{batch}</td></tr>"
                   for label, reference, batch in metrics)
    status = ", ".join(report["alerts"]) or "No alerts"
    if min(baseline["images"], current["images"]) < report["min_images"]:
        status = "Too few images to assess alerts"
    path.write_text(f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Waste classification batch report</title>
<style>
body {{ font: 16px/1.5 system-ui, sans-serif; margin: 3rem auto; max-width: 44rem; padding: 0 1rem; color: #182720; }}
table {{ width: 100%; border-collapse: collapse; }}
td, th {{ text-align: left; padding: .5rem; border-bottom: 1px solid #d1ded7; }}
code {{ overflow-wrap: anywhere; }}
a {{ color: #135342; }}
</style>
<main>
<h1>Waste classification batch report</h1>
<p>Model <code>{escape(report['version'])}</code></p>
<p><strong>{escape(status)}</strong></p>
<table>
<thead><tr><th scope="col">Metric</th><th scope="col">Holdout</th><th scope="col">Current batch</th></tr></thead>
<tbody>{rows}</tbody>
</table>
<h2>Drift and performance</h2>
<ul>
<li>Brightness distribution shift {report['brightness_shift']:.3f}</li>
<li>Predicted class distribution shift {report['prediction_shift']:.3f}</li>
<li>Accuracy drop {percent(report['accuracy_drop'])}</li>
</ul>
<p>Alerts require at least {report['min_images']} images in each group. Accuracy alerts require labels.</p>
<p><a href="predictions.csv">Predictions CSV</a> · <a href="monitoring.json">Monitoring JSON</a></p>
</main>
</html>
""", encoding="utf-8")
