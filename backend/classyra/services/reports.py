"""Run reports. One list of blocks is built from stored records and rendered to both HTML and PDF.

Measured results, configuration and the person's own notes are kept in separate, labelled sections.
Nothing is written that is not in the database or the run's files; what was not recorded is said so.
"""

import io
import json
from html import escape
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from classyra.db import models
from classyra.db.base import new_id, utcnow
from classyra.errors import AppError
from classyra.services import charts, pdftext, tracking, training

UNKNOWN = "not recorded"


def _show(value) -> str:
    if value is None or value == "" or value == [] or value == {}:
        return UNKNOWN
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value)


def _metrics(report: dict) -> list[list[str]]:
    return [[charts.label(m["name"]), f"{m['value']:.4f}" if m["value"] is not None else
             f"N/A: {m.get('na_reason') or UNKNOWN}"] for m in report["metrics"]]


def blocks(session: Session, run_id: str) -> tuple[str, list[tuple]]:
    run = training.require_run(session, run_id)
    view = training.run_view(session, run)
    if view["state"] in ("queued", "running", "cancelling"):
        raise AppError(409, "run_not_finished", "A report can be made once the run has ended.")
    experiment = session.get(models.Experiment, run.experiment_id)
    origin = view["provenance"]
    data, split = origin["dataset"], origin["split"] or {}
    measured, env = run.metrics_json or {}, run.env_json or {}
    title = f"{view['experiment_name']}: {run.name or f'run {run.number}'}"

    result: list[tuple] = [
        ("h2", "Summary"),
        ("facts", [("Experiment", view["experiment_name"]), ("Experiment ID", experiment.id),
                   ("Objective", _show(experiment.question)), ("Run", f"{run.number}" + (f" ({run.name})" if run.name else "")),
                   ("Run ID", run.id), ("Final status", view["state"]), ("Created (UTC)", _show(run.created_at)),
                   ("Started (UTC)", _show(run.started_at)), ("Finished (UTC)", _show(run.finished_at)),
                   ("Training duration", f"{view['duration_seconds']} s" if view["duration_seconds"] is not None else UNKNOWN)]),
    ]
    if view["error"]:
        result.append(("note", f"This run did not succeed: {view['error'].get('detail')}"))

    result += [("h2", "Measured results"),
               ("note", "Computed by Classyra from the rows named above each table. Not typed in by anyone.")]
    found = False
    for part, label, report in (("val", "Validation", measured.get("val")), ("test", "Test", run.test_json),
                                ("train", "Training (only to judge overfitting)", measured.get("train"))):
        if not report:
            continue
        found = True
        identity = (split.get("parts") or {}).get(part, {}).get("identity")
        result += [("h3", f"{label}: {report['samples']:,} rows, split part identity {_show(identity)}"),
                   ("table", ["Metric", "Value"], _metrics(report))]
    if not found:
        result.append(("note", "No metrics were measured for this run."))
    cross = measured.get("cross_validation")
    if cross:
        result += [("h3", f"Cross-validation, {cross['folds']} folds of the training part"),
                   ("table", ["Metric", "Mean", "Std. deviation"],
                    [[charts.label(n), f"{v['mean']:.4f}", f"{v['std']:.4f}"] for n, v in cross["summary"].items()])]
    timing = measured.get("timing") or {}
    rows = [[name, str(v["samples"]), _show(v["seconds"]), _show(v["ms_per_sample"])]
            for name, v in timing.items() if isinstance(v, dict)]
    if rows:
        result += [("h3", "Inference timing"), ("table", ["Rows", "Count", "Seconds", "ms per row"], rows)]
    specs = charts.build(run.metrics_json, run.test_json)
    if specs:
        result += [("h2", "Charts")] + [("chart", spec) for spec in specs]

    result += [("h2", "Dataset provenance"),
               ("facts", [("Dataset", data["name"]), ("Modality", data["modality"]), ("Source", data["source"]),
                          ("Version", _show(data["version"])), ("Fingerprint", _show(data["fingerprint"])),
                          ("License note", _show(data.get("license_note"))), ("Split", _show(split.get("name"))),
                          ("Split strategy", _show(split.get("strategy"))), ("Split ratios", _show(split.get("ratios"))),
                          ("Split seed", _show(split.get("seed"))), ("Split fingerprint", _show(split.get("fingerprint")))])]

    config = run.config_json
    params = measured.get("final_params") or config.get("params") or {}
    result += [
        ("h2", "Configuration (what was asked for, not a result)"),
        ("facts", [("Task", _show(view["summary"].get("task"))), ("Target", _show(view["summary"].get("target"))),
                   ("Model", origin["model_name"]), ("Model key", run.model_key), ("Model version", _show(run.model_version)),
                   ("Seed", _show(run.seed)), ("Deterministic settings", _show(env.get("deterministic"))),
                   ("Class imbalance", _show(config.get("imbalance"))),
                   *([("Representation", config["representation"])] if config.get("representation") else []),
                   ("Training row limit", str(config.get("row_limit") or "none"))]),
        ("h3", "Hyperparameters"),
        ("table", ["Name", "Value"], [[k, _show(v)] for k, v in sorted({**params, **(config.get("training") or {})}.items())]),
        ("h3", "Preprocessing"),
        ("table", ["Step", "Enabled", "Parameters"],
         [[s["id"], "no" if s.get("enabled") is False else "yes", _show(s.get("params"))] for s in config.get("steps") or []]),
        ("h2", "Environment"),
        ("facts", [(k.replace("_", " "), _show(v)) for k, v in sorted(env.items()) if k != "deterministic"]),
    ]
    result += [("h2", "Notes written by you"), ("note", run.notes or "No notes were written for this run.")]

    caveats = list(run.warnings_json or [])
    if not run.test_json:
        caveats.append("The test part was not scored, so there is no independent final estimate.")
    if run.test_evaluation_count > 1:
        caveats.append(f"The test part was scored {run.test_evaluation_count} times. If choices followed test "
                       "results, the test score is optimistic.")
    if not origin["recorded_at_training"]:
        caveats.append("This run predates provenance snapshots; dataset and split names are the current ones.")
    caveats += ["A repeat on other hardware or library versions may give different numbers.",
                "Model scores are not calibrated probabilities."]
    result += [("h2", "Caveats"), ("list", caveats)]
    return title, result


def to_html(title: str, content: list[tuple], made: str) -> str:
    out = []
    for block in content:
        kind = block[0]
        if kind in ("h2", "h3"):
            out.append(f"<{kind}>{escape(block[1])}</{kind}>")
        elif kind == "note":
            out.append(f"<p class=note>{escape(block[1])}</p>")
        elif kind == "list":
            out.append("<ul>" + "".join(f"<li>{escape(i)}</li>" for i in block[1]) + "</ul>")
        elif kind == "facts":
            out.append("<dl>" + "".join(f"<dt>{escape(k)}</dt><dd>{escape(v)}</dd>" for k, v in block[1]) + "</dl>")
        elif kind == "table":
            head = "".join(f"<th>{escape(c)}</th>" for c in block[1])
            body = "".join("<tr>" + "".join(f"<td>{escape(c)}</td>" for c in row) + "</tr>" for row in block[2])
            out.append(f"<div class=wide><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>")
        elif kind == "chart":
            svg = charts.svg(block[1])
            out.append(f"<figure>{svg[svg.index('<svg'):]}</figure>")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>{escape(title)}</title><style>
body{{font:15px/1.55 system-ui,sans-serif;color:#171c21;background:#f8f9f6;max-width:52rem;margin:0 auto;padding:2rem 1rem}}
h1{{font-size:1.9rem;line-height:1.2;border-bottom:3px solid #b93815;padding-bottom:.5rem}}
h2{{font-size:1.25rem;margin-top:2.2rem;border-bottom:1px solid #76828c}}
dl{{display:grid;grid-template-columns:minmax(8rem,14rem) minmax(0,1fr);gap:.2rem 1rem}}dt{{color:#515c65}}
dd{{margin:0;overflow-wrap:anywhere}}table{{border-collapse:collapse;width:100%}}
th,td{{text-align:left;padding:.25rem .75rem .25rem 0;border-bottom:1px solid #cdd2ce;vertical-align:top}}
.wide{{overflow-x:auto}}.note{{white-space:pre-wrap}}figure{{margin:1rem 0;background:#fff;padding:.5rem}}
svg{{max-width:100%;height:auto}}@media print{{body{{background:#fff}}figure,tr{{break-inside:avoid}}}}
</style></head><body><h1>{escape(title)}</h1><p>Classyra report, made {escape(made)}.</p>
{''.join(out)}
</body></html>"""


def to_pdf(title: str, content: list[tuple], made: str) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()
    small = styles["BodyText"].clone("small", fontSize=8.5, leading=11, splitLongWords=1)
    width = A4[0] - 96

    def para(text: str, style=small, room: float = width, **extra):
        text = str(text)
        if pdftext.western(text):
            return Paragraph(escape(text).replace("\n", "<br/>"), style, **extra)
        wrapped = pdftext.lines(text, style.fontSize, room - 14)
        unicode_style = style.clone(f"{style.name}-unicode", fontName=pdftext.FONT, leading=style.leading * 1.25,
                                    alignment=2 if all(rtl for line, rtl in wrapped if line) else style.alignment)
        return Paragraph("<br/>".join(escape(line) for line, _ in wrapped), unicode_style, **extra)

    def table(rows: list[list[str]], widths: list[float], header: bool):
        made_table = Table([[para(c, room=w) for c, w in zip(row, widths)] for row in rows], colWidths=widths, repeatRows=int(header),
                           splitInRow=1)
        made_table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#cdd2ce"))]))
        return made_table

    story = [para(title, styles["Title"]), para(f"Classyra report, made {made}.")]
    for block in content:
        kind = block[0]
        if kind in ("h2", "h3"):
            story.append(para(block[1], styles["Heading2" if kind == "h2" else "Heading3"]))
        elif kind == "note":
            story.append(para(block[1]))
        elif kind == "list":
            story += [para(i, bulletText="•") for i in block[1]]
        elif kind == "facts" and block[1]:
            story.append(table([list(pair) for pair in block[1]], [width * 0.28, width * 0.72], False))
        elif kind == "table":
            columns = len(block[1])
            story.append(table([block[1], *block[2]], [width / columns] * columns, True))
        elif kind == "chart":
            story += [Spacer(1, 8), charts.drawing(block[1], width=width)]
    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, title=title, leftMargin=48, rightMargin=48).build(story)
    return buffer.getvalue()


def create(session: Session, report_root: Path, run_id: str, formats: list[str]) -> list[dict]:
    title, content = blocks(session, run_id)
    made = utcnow().strftime("%Y-%m-%d %H:%M UTC")
    stem = f"{utcnow():%Y%m%d-%H%M%S}-{new_id()[:8]}"
    rendered = {f: (to_html if f == "html" else to_pdf)(title, content, made) for f in dict.fromkeys(formats)}
    result = []
    for kind, body in rendered.items():
        path = tracking.write(report_root / run_id / f"report-{stem}.{kind}", body)
        record = tracking.register(session, run_id, f"report_{kind}", report_root, path)
        session.flush()
        result.append({"id": record.id, "run_id": run_id, "format": kind, "size_bytes": record.size_bytes})
    return result


def listing(session: Session, report_root: Path) -> list[dict]:
    a = models.ArtifactReference
    result = []
    for record in session.scalars(select(a).where(a.kind.in_(tracking.REPORT_KINDS)).order_by(a.created_at.desc())):
        run = session.get(models.ExperimentRun, record.owner_id)
        if run is None:
            continue
        experiment = session.get(models.Experiment, run.experiment_id)
        result.append({"id": record.id, "run_id": run.id, "format": record.kind.removeprefix("report_"),
                       "experiment_name": experiment.name, "run_number": run.number, "run_name": run.name,
                       "model_name": training.model_name(run.model_key), "size_bytes": record.size_bytes,
                       "created_at": record.created_at,
                       "available": tracking.resolve(report_root, record.rel_path) is not None})
    return result
