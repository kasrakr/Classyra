import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useParams, useSearchParams } from "react-router";
import { Page } from "@/components/shell/Page";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Choice as Pick, Heading, Problem } from "@/features/analysis/shared";
import { Facts } from "@/features/datasets/parts";
import { fixed, label } from "@/features/training/api";
import { MetricList } from "@/features/training/Metrics";
import { count, when } from "@/lib/format";
import { evaluation, type Choice, type Evaluation, type Part, type ThresholdMode } from "./api";
import { CalibrationChart, Confusion, Curves, Distributions, PerClassChart, Sweep } from "./Charts";
import { OnnxExport } from "./OnnxExport";
import { ErrorInspector, type CellFilter } from "./ErrorInspector";
import { Learning } from "./Learning";
import { useAnalysis } from "./useAnalysis";

const HEADLINE = {
  binary: ["balanced_accuracy", "f1_positive", "roc_auc", "average_precision"],
  multiclass: ["balanced_accuracy", "f1_macro", "accuracy", "roc_auc_ovr_macro"],
  multilabel: ["f1_micro", "f1_macro", "subset_accuracy", "mean_average_precision"],
};

export function EvaluationPage() {
  const { runId = "" } = useParams();
  const [params, setParams] = useSearchParams();
  const part: Part = params.get("part") === "test" ? "test" : "val";
  const tab = params.get("view") ?? "overview";
  const set = (changes: Record<string, string>) => setParams((p) => { Object.entries(changes).forEach(([k, v]) => p.set(k, v)); return p; }, { replace: true });
  const [mode, setMode] = useState<ThresholdMode>("default");
  const [threshold, setThreshold] = useState(0.5);
  const [cell, setCell] = useState<CellFilter>({ truth: null, predicted: null });
  // Hand-set thresholds exist for validation rows only.
  const choice: Choice = { part, thresholds: part === "test" && mode === "custom" ? "default" : mode, threshold };
  const query = useQuery({ queryKey: ["evaluation", runId, choice], queryFn: () => evaluation.view(runId, choice), placeholderData: keepPreviousData });
  const view = query.data;
  const analysis = useAnalysis(runId);
  const context = view?.context;

  return (
    <Page
      title="Evaluation"
      crumbs={["Experiments", context?.experiment_name ?? "Experiment", context ? `Run ${context.number}` : "Run"]}
      lead={context && `${context.model_name}, run ${context.number} · ${context.dataset.name} · ${context.target} (${context.task})`}
      actions={context && (
        <span className="flex flex-wrap gap-2">
          <Button asChild variant="outline"><Link to={`/compare?runs=${runId}&part=${part}`}>Compare</Link></Button>
          <Button asChild><Link to={`/predict?run=${runId}`}>Predict with this model</Link></Button>
        </span>
      )}
    >
      <Problem error={query.error} />
      {!view ? !query.isError && <Skeleton className="h-64" /> : (
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 xl:grid-cols-[minmax(0,1fr)_17rem]">
          <div className="min-w-0">
            <div className="mb-4 flex flex-wrap items-end gap-4">
              <div className="w-52"><Pick id="part" label="Rows" value={part} onChange={(v) => { set({ part: v }); setCell({ truth: null, predicted: null }); }} options={[{ value: "val", label: "Validation part", disabled: !view.parts.val }, { value: "test", label: "Test part", disabled: !view.parts.test_rows }]} /></div>
              {view.thresholds?.available && (
                <div className="w-64"><Pick id="thresholds" label="Thresholds" value={choice.thresholds} onChange={(v) => setMode(v as ThresholdMode)} options={[{ value: "default", label: "Model default" }, { value: "tuned", label: "Tuned on validation", disabled: !view.parts.val }, ...(part === "val" ? [{ value: "custom", label: "Set by hand" }] : [])]} /></div>
              )}
              {choice.thresholds === "custom" && (
                <div className="w-32"><label htmlFor="threshold" className="mb-1 block font-medium">Threshold</label><Input id="threshold" type="number" min={0} max={1} step={0.05} value={threshold} onChange={(e) => setThreshold(Math.min(1, Math.max(0, Number(e.target.value))))} /></div>
              )}
            </div>
            {view.thresholds && (
              <p className="mb-4 text-muted-foreground">
                Decisions: {view.thresholds.source}
                {view.thresholds.values && ` Threshold${view.thresholds.values.length > 1 ? "s (listed under Classes)" : ` ${view.thresholds.values[0]}`}.`}
                {view.thresholds.notes.map((n) => <span key={n} className="block">{n}</span>)}
              </p>
            )}
            {view.reason && (
              <div className="mb-4 border-l-2 border-warning pl-3">
                <p>{view.reason}</p>
                {part === "test" && view.parts.test_rows > 0 && !view.samples && (
                  <>
                    <p className="text-muted-foreground">Score the test part once you have chosen your model. Each scoring is counted.</p>
                    <Button className="mt-2" disabled={analysis.busy} onClick={() => analysis.run("test")}>{view.report ? "Score the test part again" : "Evaluate on the test set"}</Button>
                  </>
                )}
                {part === "val" && view.report && <Button className="mt-2" disabled={analysis.busy} onClick={() => analysis.run("predictions")}>Score the validation part again</Button>}
              </div>
            )}
            {analysis.busy && <p aria-live="polite" className="mb-4">Working: {analysis.stage ?? "queued"}…</p>}
            <Problem error={analysis.error} />
            {part === "test" && view.context.test_evaluation_count > 1 && <p className="mb-4 text-warning">The test part has been scored {view.context.test_evaluation_count} times. If you changed settings after seeing test results, this score is no longer independent.</p>}

            <Tabs value={tab} onValueChange={(v) => set({ view: v })}>
              <TabsList className="overflow-x-auto">
                <TabsTrigger value="overview">Overview</TabsTrigger>
                <TabsTrigger value="classes">Classes</TabsTrigger>
                <TabsTrigger value="curves">Curves</TabsTrigger>
                <TabsTrigger value="errors">Errors</TabsTrigger>
                <TabsTrigger value="model">Model</TabsTrigger>
              </TabsList>
              <TabsContent value="overview">
                {view.report && <Overview view={view} onCell={view.samples ? (truth, predicted) => { setCell({ truth, predicted }); set({ view: "errors" }); } : undefined} />}
              </TabsContent>
              <TabsContent value="classes">{view.report && <Classes view={view} />}</TabsContent>
              <TabsContent value="curves">
                {view.samples ? (
                  <div className="grid grid-cols-[minmax(0,1fr)] gap-6">
                    <Curves view={view} />
                    {view.report?.calibration ? <div className="max-w-2xl"><CalibrationChart calibration={view.report.calibration} /></div> : <p>No calibration curve: it needs probabilities.</p>}
                    {view.sweep && <Sweep sweep={view.sweep} />}
                  </div>
                ) : <p>Curves need stored per-row results.</p>}
              </TabsContent>
              <TabsContent value="errors">
                {view.samples ? <ErrorInspector key={part} context={view.context} choice={choice} classes={view.classes} cell={cell} onCell={setCell} /> : <p>Sample-level errors need stored per-row results.</p>}
              </TabsContent>
              <TabsContent value="model">
                <div className="grid grid-cols-[minmax(0,1fr)] gap-6">
                  <Learning view={view} analysis={analysis} />
                  <OnnxExport runId={view.context.run_id} />
                </div>
              </TabsContent>
            </Tabs>
          </div>
          <ContextPanel view={view} />
        </div>
      )}
    </Page>
  );
}

function Overview({ view, onCell }: { view: Evaluation; onCell?: (truth: string, predicted: string) => void }) {
  const report = view.report!;
  const headline = HEADLINE[view.context.task].map((n) => report.metrics.find((m) => m.name === n)).filter((m) => m !== undefined);
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-6">
      <p className="text-base">
        <span className="numeric">{count(report.samples)}</span> {view.part === "test" ? "test" : "validation"} rows.
        {headline.map((m) => <span key={m.name} className="ml-4 inline-block">{label(m.name)} <strong className="numeric">{m.value === null ? "N/A" : fixed(m.value)}</strong></span>)}
      </p>
      {!!report.labels_without_positives && <p>{report.labels_without_positives} label(s) have no positive example here and are left out of averages.</p>}
      {report.confusion ? <Confusion view={view} onCell={onCell} /> : <PerClassChart view={view} />}
      <section>
        <Heading>All metrics</Heading>
        <MetricList metrics={report.metrics} />
      </section>
    </div>
  );
}

function Classes({ view }: { view: Evaluation }) {
  const values = view.thresholds?.values;
  const rows = view.report!.per_class;
  const columns = [["precision", "Precision"], ["recall", "Recall"], ["f1", "F1"], ["average_precision", "Avg. precision"], ["roc_auc", "ROC AUC"]] as const;
  const shown = columns.filter(([key]) => rows.some((r) => r[key] !== undefined));
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-6">
      {view.report!.confusion && <PerClassChart view={view} />}
      <Table>
        <TableHeader><TableRow>
          <TableHead>Class</TableHead><TableHead className="text-right">True rows</TableHead><TableHead className="text-right">Predicted</TableHead>
          {shown.map(([key, title]) => <TableHead key={key} className="text-right">{title}</TableHead>)}
          {values && view.context.task === "multilabel" && <TableHead className="text-right">Threshold</TableHead>}
        </TableRow></TableHeader>
        <TableBody>
          {rows.map((r, i) => (
            <TableRow key={r.name}>
              <TableCell>{r.name}</TableCell>
              <TableCell className="numeric text-right text-xs">{count(r.support)}</TableCell>
              <TableCell className="numeric text-right text-xs">{r.predicted ?? "—"}</TableCell>
              {shown.map(([key]) => <TableCell key={key} className="numeric text-right text-xs">{r[key] === null || r[key] === undefined ? "N/A" : fixed(r[key])}</TableCell>)}
              {values && view.context.task === "multilabel" && <TableCell className="numeric text-right text-xs">{values[i]}</TableCell>}
            </TableRow>
          ))}
        </TableBody>
      </Table>
      <p className="text-xs text-muted-foreground">N/A: not defined for these rows, for example a class that was never predicted has no precision.</p>
      {view.distribution && <Distributions distribution={view.distribution} />}
    </div>
  );
}

function ContextPanel({ view }: { view: Evaluation }) {
  const c = view.context;
  const steps = c.preprocessing.filter((s) => s.enabled !== false);
  return (
    <aside aria-label="Where these numbers come from" className="min-w-0 self-start border border-border bg-surface p-4">
      <details open>
        <summary className="cursor-pointer font-semibold">Context</summary>
        <div className="mt-2 text-sm break-words">
          <Facts items={[
            ["Run", <Link key="r" className="underline" to={`/runs/${c.run_id}`}>{c.experiment_name}, run {c.number}</Link>],
            ["Model", `${c.model_name}, version ${c.model_version}`],
            ["Dataset", c.dataset.name],
            ["Fingerprint", <span key="f" className="numeric text-xs">{c.dataset_fingerprint.slice(0, 16)}</span>],
            ["Split", c.split ? `${c.split.name} (${c.split.strategy})` : "—"],
            ["Rows scored", view.test_set ? <span key="t" className="numeric text-xs">{view.test_set.rows} · id {view.test_set.identity}</span> : "—"],
            ["Positive class", view.positive ?? "—"],
            ["Seed", c.seed],
            ["Finished", c.finished_at ? when(c.finished_at) : "—"],
          ]} />
          <details className="mt-2">
            <summary className="cursor-pointer">Preprocessing and settings</summary>
            <ul className="numeric mt-1 text-xs">
              {steps.map((s) => <li key={s.id}>{s.id}: {Object.entries(s.params ?? {}).map(([k, v]) => `${k}=${Array.isArray(v) ? v.join(",") || "none" : v}`).join(", ")}</li>)}
              {Object.entries({ ...c.params, ...c.options }).map(([k, v]) => <li key={k}>{k}: {typeof v === "object" ? JSON.stringify(v) : String(v)}</li>)}
            </ul>
          </details>
        </div>
      </details>
    </aside>
  );
}
