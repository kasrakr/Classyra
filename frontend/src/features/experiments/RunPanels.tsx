import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { Link, useNavigate } from "react-router";
import { Plot, type Trace } from "@/components/charts/Plot";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Heading, Problem } from "@/features/analysis/shared";
import { Facts } from "@/features/datasets/parts";
import type { Run } from "@/features/training/api";
import { bytes } from "@/lib/format";
import { records, seconds, type ChartSpec } from "./api";

const show = (value: unknown) => (value === null || value === undefined || value === "" ? "not recorded" : typeof value === "object" ? JSON.stringify(value) : String(value));

/** Name, notes, baseline, repeat and report: what a person does with a finished record. */
export function RunActions({ run }: { run: Run }) {
  const client = useQueryClient();
  const navigate = useNavigate();
  const [name, setName] = useState(run.name ?? "");
  const [notes, setNotes] = useState(run.notes ?? "");
  const [accepted, setAccepted] = useState(false);
  const refresh = () => client.invalidateQueries({ queryKey: ["runs"] });
  const save = useMutation({ mutationFn: (body: Parameters<typeof records.updateRun>[1]) => records.updateRun(run.id, body), onSuccess: refresh });
  const plan = useMutation({ mutationFn: () => records.rerunPlan(run.id), onSuccess: () => setAccepted(false) });
  const rerun = useMutation({
    mutationFn: (kind: "rerun" | "resume") => records[kind](run.id, { name: null, accept_changes: accepted }),
    onSuccess: (r) => { void refresh(); void client.invalidateQueries({ queryKey: ["tasks"] }); navigate(`/runs/${r.run_id}`); },
  });
  const report = useMutation({
    mutationFn: () => records.report(run.id),
    onSuccess: () => { void client.invalidateQueries({ queryKey: ["reports"] }); void client.invalidateQueries({ queryKey: ["runs", run.id, "artifacts"] }); },
  });
  const ended = !["queued", "running", "cancelling"].includes(run.state);
  const p = plan.data;
  return (
    <section aria-label="Run record actions" className="grid gap-4 border-b border-input pb-6 lg:grid-cols-2">
      <div className="grid gap-2">
        <label><span className="block font-medium">Run name</span><Input value={name} maxLength={200} onChange={(e) => setName(e.target.value)} /></label>
        <label><span className="block font-medium">Notes</span><textarea className="w-full rounded-md border border-input bg-surface p-2" rows={3} maxLength={4000} value={notes} onChange={(e) => setNotes(e.target.value)} /></label>
        <div className="flex flex-wrap items-center gap-3">
          <Button size="sm" disabled={save.isPending || (name === (run.name ?? "") && notes === (run.notes ?? ""))} onClick={() => save.mutate({ name, notes })}>Save name and notes</Button>
          {run.state === "succeeded" && <Button size="sm" variant="outline" aria-pressed={run.baseline} onClick={() => save.mutate({ baseline: !run.baseline })}>{run.baseline ? "Unpin baseline" : "Pin as baseline"}</Button>}
        </div>
        <Problem error={save.error} />
      </div>
      {ended && (
        <div className="min-w-0">
          <div className="flex flex-wrap gap-3">
            <Button size="sm" variant="outline" disabled={plan.isPending} onClick={() => plan.mutate()}>{run.state !== "succeeded" && run.files.includes("checkpoint") ? "Check resume or re-run" : "Check re-run"}</Button>
            <Button size="sm" variant="outline" disabled={report.isPending} onClick={() => report.mutate()}>{report.isPending ? "Making report…" : "Make HTML and PDF report"}</Button>
          </div>
          {report.isSuccess && <p role="status" className="mt-2">Report made. It is in the file list below and under <Link className="underline" to="/reports">Reports</Link>.</p>}
          <Problem error={plan.error ?? rerun.error ?? report.error} />
          {p && (
            <div className="mt-3 border-l-2 border-input pl-3">
              <p className="font-semibold">{p.possible ? "This run can be repeated as a new run." : "This run cannot be repeated."}</p>
              {p.resume.available && p.resume.reason && <p className="text-danger">Cannot resume: {p.resume.reason}</p>}
              {p.blockers.map((b) => <p key={b} className="text-danger">{b}</p>)}
              {p.changes.length > 0 && <ul className="my-1">{p.changes.map((c) => <li key={c.item}>{c.item}: was {show(c.then)}, now {show(c.now)}</li>)}</ul>}
              {p.notes.map((n) => <p key={n}>{n}</p>)}
              {p.possible && (
                <>
                  <p className="text-muted-foreground">{p.statement}</p>
                  {p.changes.length > 0 && <label className="mt-1 flex items-center gap-2"><input type="checkbox" checked={accepted} onChange={(e) => setAccepted(e.target.checked)} />I accept these differences</label>}
                  <div className="mt-2 flex flex-wrap gap-3">
                    {p.resume.possible && <Button size="sm" disabled={rerun.isPending || (p.changes.length > 0 && !accepted)} onClick={() => rerun.mutate("resume")}>Resume from checkpoint</Button>}
                    <Button size="sm" variant={p.resume.possible ? "outline" : undefined} disabled={rerun.isPending || (p.changes.length > 0 && !accepted)} onClick={() => rerun.mutate("rerun")}>{p.resume.possible ? "Start over as a new run" : "Start the new run"}</Button>
                  </div>
                  {p.resume.possible && <p className="mt-1 text-muted-foreground">Resume starts a new run at the epoch after the last one saved, with the same settings. This record stays as it is.</p>}
                </>
              )}
            </div>
          )}
        </div>
      )}
    </section>
  );
}

function SpecChart({ spec }: { spec: ChartSpec }) {
  const data = useMemo<Trace[]>(() => spec.series.map((s, i) => ({
    name: s.name, x: spec.labels, y: s.values,
    ...(spec.kind === "bar" ? { type: "bar", ...(i ? { marker: { pattern: { shape: "/" } } } : {}) } : { type: "scatter", mode: "lines+markers", line: { dash: i ? "dash" : "solid" } }),
  })), [spec]);
  const layout = useMemo(() => ({ barmode: "group", xaxis: { type: "category" }, ...(spec.y_max ? { yaxis: { range: [0, spec.y_max * 1.02] } } : {}) }), [spec]);
  return (
    <figure className="min-w-0">
      <figcaption className="font-semibold">{spec.title}</figcaption>
      <Plot label={spec.title} data={data} layout={layout} height={240} />
    </figure>
  );
}

export function Charts({ run }: { run: Run }) {
  // The key changes when a test evaluation adds figures.
  const charts = useQuery({ queryKey: ["runs", run.id, "charts", run.state, run.test_evaluation_count], queryFn: () => records.charts(run.id) });
  // A network's loss curves are already drawn with its telemetry.
  const shown = charts.data?.filter((spec) => !(run.engine === "deep" && spec.id === "loss"));
  return (
    <section aria-label="Charts">
      <Heading>Charts</Heading>
      <Problem error={charts.error} />
      <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-2">
        {shown?.map((spec) => <SpecChart key={spec.id} spec={spec} />)}
      </div>
      {shown && !shown.length && <p className="text-muted-foreground">No charts: this run has no measured results.</p>}
    </section>
  );
}

/** Where the run came from, its parameters, and the files it left. */
export function RunDossier({ run }: { run: Run }) {
  const files = useQuery({ queryKey: ["runs", run.id, "artifacts", run.state, run.test_evaluation_count], queryFn: () => records.artifacts(run.id) });
  const origin = run.provenance;
  const params = Object.entries({ ...run.config.params, ...(run.config.training ?? {}), seed: run.seed });
  return (
    <>
      {origin && (
        <section>
          <Heading>Dataset provenance</Heading>
          {!origin.recorded_at_training && <p className="mb-2 text-warning">{run.imported ? "This run was imported. These are this computer's records of the dataset and split." : "This run is older than provenance snapshots. These are the current records."}</p>}
          <Facts items={[
            ["Dataset", `${origin.dataset.name}, version ${origin.dataset.version}, ${origin.dataset.modality}`],
            ["Fingerprint", <span key="f" className="numeric text-xs break-all">{show(origin.dataset.fingerprint)}</span>],
            ["Split", origin.split ? `${origin.split.name}, ${origin.split.strategy}, seed ${show(origin.split.seed)}` : "none"],
            ...Object.entries(origin.split?.parts ?? {}).map(([part, v]): [string, string] => [`${part} rows`, `${v.rows}, identity ${v.identity}`]),
            ["Training duration", seconds(run.duration_seconds)],
          ]} />
        </section>
      )}
      <section>
        <Heading>Parameter matrix</Heading>
        <dl className="grid grid-cols-2 border-t border-l border-border sm:grid-cols-3">
          {params.map(([k, v]) => <div key={k} className="border-r border-b border-border p-2"><dt className="text-xs text-muted-foreground">{k.replaceAll("_", " ")}</dt><dd className="numeric text-xs break-all">{show(v)}</dd></div>)}
        </dl>
        <details className="mt-2"><summary className="cursor-pointer">Software and hardware</summary>
          <Facts items={Object.entries(run.environment ?? {}).map(([k, v]): [string, string] => [k.replaceAll("_", " "), show(v)])} />
        </details>
      </section>
      <section>
        <Heading>Files</Heading>
        <Problem error={files.error} />
        <ul>
          {files.data?.map((f) => (
            <li key={f.id} className="flex flex-wrap items-baseline gap-x-3 border-b border-border py-1">
              <span className="min-w-0 break-all">{f.name}</span>
              <span className="text-xs text-muted-foreground">{f.kind.replaceAll("_", " ")}, {bytes(f.size_bytes)}</span>
              <span className="ml-auto flex gap-3">
                {f.status !== "ok" ? <span className="text-danger">{f.status === "missing" ? "Missing from disk" : "Changed since it was written"}</span> : (
                  <>
                    {(f.kind === "log" || f.kind.startsWith("report_")) && <a className="underline" href={records.artifactUrl(run.id, f.id, true)} target="_blank" rel="noreferrer">Open</a>}
                    <a className="underline" href={records.artifactUrl(run.id, f.id)} download>Download</a>
                  </>
                )}
              </span>
            </li>
          ))}
        </ul>
        <p className="mt-2 text-xs text-muted-foreground">Only load .joblib and .pt files you trust: opening one with Python can run code.</p>
      </section>
    </>
  );
}
