import { useMemo } from "react";
import { Plot, type Trace } from "@/components/charts/Plot";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { count } from "@/lib/format";
import type { Calibration, Curve, Evaluation } from "./api";

const DASHES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"];
const UNIT = { range: [-0.02, 1.02] };
const unit = { xaxis: UNIT, yaxis: UNIT };

function Figure({ title, note, children }: { title: string; note?: string | null; children: React.ReactNode }) {
  return (
    <figure className="min-w-0">
      <figcaption className="mb-1 font-semibold">{title}{note && <span className="block text-xs font-normal text-muted-foreground">{note}</span>}</figcaption>
      {children}
    </figure>
  );
}

/** Lines differ by dash pattern as well as color. */
const lines = (curves: Curve[], area: string): Trace[] =>
  curves.map((c, i) => ({ type: "scatter", mode: "lines", name: `${c.name} (${area} ${c.area.toFixed(3)})`, x: c.x, y: c.y, line: { dash: DASHES[i % DASHES.length] } }));

export function Curves({ view }: { view: Evaluation }) {
  const curves = view.curves;
  const roc = useMemo(() => curves && [...lines(curves.roc, "AUC"), { type: "scatter", mode: "lines", name: "chance", x: [0, 1], y: [0, 1], line: { dash: "dot", width: 1, color: "gray" } }], [curves]);
  const pr = useMemo(() => curves && lines(curves.pr, "AP"), [curves]);
  if (!curves) return null;
  if (curves.reason) return <p>{curves.reason}</p>;
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-6 xl:grid-cols-2">
      <Figure title="ROC curve" note={curves.note}><Plot label="ROC curve" data={roc!} x="False positive rate" y="True positive rate" layout={unit} height={360} /></Figure>
      <Figure title="Precision-recall curve" note={view.curves?.pr.length === 1 ? `A random ranking would score about ${view.curves.pr[0].baseline?.toFixed(3)}.` : curves.note}>
        <Plot label="Precision-recall curve" data={pr!} x="Recall" y="Precision" layout={unit} height={360} />
      </Figure>
    </div>
  );
}

export function CalibrationChart({ calibration }: { calibration: Calibration }) {
  const data = useMemo<Trace[]>(() => [
    { type: "scatter", mode: "lines+markers", name: "this model", x: calibration.bins.map((b) => b.mean_probability), y: calibration.bins.map((b) => b.observed), customdata: calibration.bins.map((b) => b.count), hovertemplate: "predicted %{x:.3f}<br>observed %{y:.3f}<br>%{customdata} values<extra></extra>" },
    { type: "scatter", mode: "lines", name: "perfectly calibrated", x: [0, 1], y: [0, 1], line: { dash: "dot", color: "gray" } },
  ], [calibration]);
  return (
    <Figure title="Calibration" note={`${calibration.of}. Expected calibration error ${calibration.ece.toFixed(4)}. Measured only; no correction is applied.`}>
      <Plot label="Calibration curve" data={data} x="Mean predicted probability" y="Observed share" layout={unit} />
    </Figure>
  );
}

export function Sweep({ sweep }: { sweep: NonNullable<Evaluation["sweep"]> }) {
  const data = useMemo<Trace[]>(() => (["precision", "recall", "f1"] as const).map((key, i) => ({ type: "scatter", mode: "lines", name: key === "f1" ? "F1" : key, x: sweep.thresholds, y: sweep[key], line: { dash: DASHES[i] } })), [sweep]);
  return <Figure title="Scores by threshold, validation rows"><Plot label="Precision, recall and F1 by threshold" data={data} x="Threshold" y="Score" layout={unit} /></Figure>;
}

export function Distributions({ distribution }: { distribution: NonNullable<Evaluation["distribution"]> }) {
  const counts = useMemo<Trace[]>(() => [
    { type: "bar", name: "true", x: distribution.classes.slice(0, 40), y: distribution.true.slice(0, 40) },
    { type: "bar", name: "predicted", x: distribution.classes.slice(0, 40), y: distribution.predicted.slice(0, 40), marker: { pattern: { shape: "/" } } },
  ], [distribution]);
  const scores = useMemo<Trace[] | null>(() => {
    const s = distribution.scores;
    if (!s) return null;
    const middles = s.edges.slice(0, -1).map((e, i) => (e + s.edges[i + 1]) / 2);
    return s.groups.map((g, i) => ({ type: "bar", name: g.name, x: middles, y: g.counts, ...(i ? { marker: { pattern: { shape: "/" } } } : {}) }));
  }, [distribution]);
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-6 xl:grid-cols-2">
      <Figure title="True and predicted classes" note={distribution.classes.length > 40 ? "First 40 classes." : null}>
        <Plot label="Counts of true and predicted classes" data={counts} y="Rows" layout={{ barmode: "group", xaxis: { type: "category" } }} />
      </Figure>
      {scores && <Figure title={distribution.scores!.title}><Plot label="Distribution of model scores" data={scores} x="Probability" y="Count" layout={{ barmode: "stack" }} /></Figure>}
    </div>
  );
}

export function PerClassChart({ view }: { view: Evaluation }) {
  const data = useMemo<Trace[]>(() => {
    const rows = [...(view.report?.per_class ?? [])].sort((a, b) => b.support - a.support).slice(0, 30).reverse();
    return (["precision", "recall", "f1"] as const).map((key) => ({ type: "bar", orientation: "h", name: key === "f1" ? "F1" : key, y: rows.map((r) => r.name), x: rows.map((r) => r[key]), ...(key === "recall" ? { marker: { pattern: { shape: "/" } } } : key === "f1" ? { marker: { pattern: { shape: "." } } } : {}) }));
  }, [view.report]);
  const n = Math.min(30, view.report?.per_class.length ?? 0);
  return (
    <Figure title={view.context.task === "multilabel" ? "Per label" : "Per class"} note={(view.report?.per_class.length ?? 0) > 30 ? "The 30 with most rows. An undefined value has no bar." : "An undefined value has no bar."}>
      <Plot label="Precision, recall and F1 by class" data={data} x="Score" layout={{ barmode: "group", xaxis: { range: [0, 1.02] }, yaxis: { type: "category" } }} height={Math.max(260, n * 42 + 80)} />
    </Figure>
  );
}

export function Confusion({ view, onCell }: { view: Evaluation; onCell?: (truth: string, predicted: string) => void }) {
  const { confusion, classes } = view.report!;
  if (!confusion) return null;
  const largest = Math.max(1, ...confusion.flat());
  return (
    <Figure title="Confusion matrix" note={`Rows are true classes, columns are predictions.${onCell ? " Choose a cell to see those rows." : ""}`}>
      <Table>
        <TableHeader><TableRow><TableHead>True \ predicted</TableHead>{classes.map((c) => <TableHead key={c} className="text-right">{c}</TableHead>)}</TableRow></TableHeader>
        <TableBody>
          {confusion.map((row, i) => (
            <TableRow key={classes[i]}>
              <th scope="row" className="py-2 pr-4 text-left font-medium">{classes[i]}</th>
              {row.map((value, j) => (
                <TableCell key={classes[j]} className="numeric p-0 text-right text-sm" style={{ background: `color-mix(in srgb, var(--chart-1) ${Math.round((value / largest) * 35)}%, transparent)` }}>
                  {onCell && value > 0 ? (
                    <button type="button" className="w-full cursor-pointer px-3 py-3 text-right underline" aria-label={`${value} rows of ${classes[i]} predicted as ${classes[j]}`} onClick={() => onCell(classes[i], classes[j])}>{count(value)}</button>
                  ) : <span className="block px-3 py-3">{count(value)}</span>}
                </TableCell>
              ))}
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </Figure>
  );
}
