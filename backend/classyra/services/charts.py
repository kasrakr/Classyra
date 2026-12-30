"""Chart specifications built from stored metrics, and one drawing of them used for both SVG and PDF.

A specification holds only measured values: {id, title, kind ("bar" or "line"), labels or x, series, y_max}.
An undefined value stays None and is not drawn.
"""

from classyra.services import pdftext

GRAY = "#515c65"
COLORS = ("#1f5f99", "#b25e00", "#00795c", "#9c3d7a")
SHOWN = ("accuracy", "balanced_accuracy", "f1_macro", "f1_micro", "f1_positive", "precision_macro", "recall_macro",
         "roc_auc", "roc_auc_ovr_macro", "mean_average_precision")
MAX_CLASSES = 15


def label(name: str) -> str:
    return name.replace("_", " ").replace("f1", "F1").replace("roc auc", "ROC AUC")


def build(measured: dict | None, test: dict | None) -> list[dict]:
    parts = [(name, report) for name, report in (("validation", (measured or {}).get("val")), ("test", test)) if report]
    result = []
    if parts:
        values = [{m["name"]: m["value"] for m in report["metrics"]} for _, report in parts]
        names = [n for n in SHOWN if any(v.get(n) is not None for v in values)]
        if names:
            result.append({"id": "metric_profile", "title": "Scores by the rows they come from", "kind": "bar",
                           "labels": [label(n) for n in names], "y_max": 1.0,
                           "series": [{"name": part, "values": [v.get(n) for n in names]}
                                      for (part, _), v in zip(parts, values)]})
        part, report = parts[-1]
        rows = sorted(report.get("per_class") or [], key=lambda r: -r["support"])[:MAX_CLASSES]
        if rows:
            result.append({"id": "per_class", "title": f"F1 by class, {part} rows", "kind": "bar",
                           "labels": [r["name"] for r in rows], "y_max": 1.0,
                           "series": [{"name": "F1", "values": [r["f1"] for r in rows]}]})
    history = (measured or {}).get("history")
    if history:
        series = [{"name": name, "values": [e[key] for e in history]}
                  for name, key in (("training loss", "train_loss"), ("validation loss", "val_loss"))
                  if any(e[key] is not None for e in history)]
        result.append({"id": "loss", "title": "Loss by epoch", "kind": "line",
                       "labels": [str(e["epoch"]) for e in history], "y_max": None, "series": series})
    return result


def drawing(spec: dict, width: float = 480, height: float = 250, for_pdf: bool = True):
    """`for_pdf` joins and reorders Persian and Arabic text; a browser does that itself for SVG."""
    from reportlab.graphics.shapes import Drawing, Line, PolyLine, Rect, String
    from reportlab.lib.colors import HexColor

    d = Drawing(width, height)
    left, bottom, top, right = 40, 62, 34, 8
    plot_w, plot_h = width - left - right, height - bottom - top
    values = [v for s in spec["series"] for v in s["values"] if v is not None]
    highest = spec["y_max"] or (max(values) * 1.05 if values and max(values) > 0 else 1.0)

    def text(x, y, value, size=8, anchor="start"):
        value, font = str(value), "Helvetica"
        if for_pdf and not pdftext.western(value):
            value, font = pdftext.shown(value), pdftext.FONT
        d.add(String(x, y, value, fontName=font, fontSize=size, textAnchor=anchor, fillColor=HexColor(GRAY)))

    text(0, height - 11, spec["title"], 10)
    for i, series in enumerate(spec["series"]):
        x = left + i * 110
        d.add(Rect(x, height - 26, 8, 8, fillColor=HexColor(COLORS[i]), strokeColor=None))
        text(x + 12, height - 25, series["name"])
    for step in range(5):
        y = bottom + plot_h * step / 4
        d.add(Line(left, y, width - right, y, strokeColor=HexColor("#cdd2ce"), strokeWidth=0.5))
        text(left - 4, y - 3, f"{highest * step / 4:.2f}", anchor="end")
    count = max(len(spec["labels"]), 1)
    slot = plot_w / count
    every = max(1, -(-count // 15))
    for i, name in enumerate(spec["labels"]):
        if i % every == 0:
            short = name if len(name) <= 16 else name[:15] + "…"
            # alternate two rows so neighbouring names do not collide
            text(left + slot * (i + 0.5), bottom - 12 - (11 if count > 5 and (i // every) % 2 else 0), short, 7, "middle")
    for n, series in enumerate(spec["series"]):
        color = HexColor(COLORS[n])
        if spec["kind"] == "bar":
            bar = slot * 0.7 / len(spec["series"])
            for i, value in enumerate(series["values"]):
                if value is None:
                    continue
                x = left + slot * i + slot * 0.15 + bar * n
                tall = plot_h * min(value / highest, 1)
                d.add(Rect(x, bottom, bar, tall, fillColor=color, strokeColor=None))
                if bar >= 22:
                    text(x + bar / 2, bottom + tall + 2, f"{value:.3f}", 7, "middle")
        else:
            points = [c for i, v in enumerate(series["values"]) if v is not None
                      for c in (left + slot * (i + 0.5), bottom + plot_h * v / highest)]
            if len(points) >= 4:
                d.add(PolyLine(points, strokeColor=color, strokeWidth=1.5, strokeDashArray=[4, 2] if n else None))
            for x, y in zip(points[::2], points[1::2]):
                d.add(Rect(x - 1.5, y - 1.5, 3, 3, fillColor=color, strokeColor=None))
    return d


def svg(spec: dict) -> str:
    from reportlab.graphics import renderSVG

    return renderSVG.drawToString(drawing(spec, for_pdf=False))
