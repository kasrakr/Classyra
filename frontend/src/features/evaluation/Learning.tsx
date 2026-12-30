import { useMemo } from "react";
import { Plot, type Trace } from "@/components/charts/Plot";
import { Button } from "@/components/ui/button";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Heading } from "@/features/analysis/shared";
import { fixed, label } from "@/features/training/api";
import type { Evaluation } from "./api";
import type { useAnalysis } from "./useAnalysis";

/** How the model learned and what it relies on. None of it uses test rows. */
export function Learning({ view, analysis }: { view: Evaluation; analysis: ReturnType<typeof useAnalysis> }) {
  const { history, importance, learning_curve: curve, context } = view;
  const loss = useMemo<Trace[] | null>(() => history && ([["training", "train_loss", "solid"], ["validation", "val_loss", "dash"]] as const).map(([name, key, dash]) => ({ type: "scatter", mode: "lines+markers", name, x: history.map((h) => h.epoch), y: history.map((h) => h[key]), line: { dash } })), [history]);
  const metric = history?.length ? ["balanced_accuracy", "f1_micro", "accuracy"].find((n) => history.some((h) => h.val_metrics[n] !== undefined)) : undefined;
  const validation = useMemo<Trace[] | null>(() => (history && metric ? [{ type: "scatter", mode: "lines+markers", name: label(metric), x: history.map((h) => h.epoch), y: history.map((h) => h.val_metrics[metric] ?? null) }] : null), [history, metric]);
  const bars = useMemo<Trace[] | null>(() => {
    if (!importance) return null;
    const top = importance.items.slice(0, 20).reverse();
    return [{ type: "bar", orientation: "h", y: top.map((i) => i.name), x: top.map((i) => i.mean), error_x: { type: "data", array: top.map((i) => i.std) } }];
  }, [importance]);
  const grown = useMemo<Trace[] | null>(() => curve && ([["training rows used", "train", "solid"], ["validation", "val", "dash"]] as const).map(([name, key, dash]) => ({ type: "scatter", mode: "lines+markers", name, x: curve.points.map((p) => p.rows), y: curve.points.map((p) => p[key]), line: { dash } })), [curve]);
  const tabular = context.dataset.modality === "tabular";

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-8">
      {context.engine === "deep" && (
        <section className="grid grid-cols-[minmax(0,1fr)] gap-6 xl:grid-cols-2">
          <div className="min-w-0"><Heading>Loss by epoch</Heading>{loss ? <Plot label="Training and validation loss" data={loss} x="Epoch" y="Loss" /> : <p>No history was stored.</p>}</div>
          {validation && <div className="min-w-0"><Heading>Validation {label(metric!)}</Heading><Plot label="Validation metric by epoch" data={validation} x="Epoch" /></div>}
        </section>
      )}
      <section>
        <Heading>Permutation importance</Heading>
        {!tabular ? <p>Offered for table data only: shuffling single pixels or tokens would not say anything useful.</p> : importance ? (
          <>
            <p className="mb-2">How much validation {label(importance.metric)} ({fixed(importance.baseline)}) drops when a column is shuffled, over {importance.repeats} repeats on {importance.rows} rows. Correlated columns can share or hide importance.</p>
            {importance.items.every((i) => i.mean === 0) && <p className="mb-2">No column changed the score on these rows. With few rows this says little.</p>}
            <Plot label="Permutation importance by column" data={bars!} x={`Drop in ${label(importance.metric)}`} layout={{ yaxis: { type: "category" } }} height={Math.max(220, Math.min(20, importance.items.length) * 26 + 70)} />
          </>
        ) : <Button variant="outline" disabled={analysis.busy || !view.parts.val} onClick={() => analysis.run("importance")}>Compute importance on validation rows</Button>}
      </section>
      <section>
        <Heading>Learning curve</Heading>
        {context.engine === "deep" ? <p>Not offered for networks, since it would retrain them several times. The curves above show how this run learned.</p> : curve ? (
          <>
            <p className="mb-2">{label(curve.metric)} after refitting on growing shares of the training rows. The saved model is unchanged.</p>
            <Plot label="Learning curve" data={grown!} x="Training rows" y={label(curve.metric)} />
            <details className="mt-2">
              <summary className="cursor-pointer">Values</summary>
              <Table>
                <TableHeader><TableRow><TableHead>Rows</TableHead><TableHead>Training</TableHead><TableHead>Validation</TableHead></TableRow></TableHeader>
                <TableBody>{curve.points.map((p) => <TableRow key={p.rows}><TableCell className="numeric">{p.rows}</TableCell><TableCell className="numeric">{p.reason ?? fixed(p.train)}</TableCell><TableCell className="numeric">{fixed(p.val)}</TableCell></TableRow>)}</TableBody>
              </Table>
            </details>
          </>
        ) : <Button variant="outline" disabled={analysis.busy || !view.parts.val} onClick={() => analysis.run("learning_curve")}>Compute learning curve (5 refits)</Button>}
      </section>
    </div>
  );
}
