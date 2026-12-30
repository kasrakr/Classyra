import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useParams } from "react-router";
import { useCancelTask } from "@/api/queries";
import { QueuePanel } from "@/features/tasks/QueuePanel";
import { Page } from "@/components/shell/Page";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Telemetry } from "@/features/deep/Telemetry";
import { Charts, RunActions, RunDossier } from "@/features/experiments/RunPanels";
import { API_BASE_URL } from "@/api/client";
import { DeepRecord } from "@/features/deep/DeepRecord";
import { Heading, Problem } from "@/features/analysis/shared";
import { Facts } from "@/features/datasets/parts";
import { bytes, count, when } from "@/lib/format";
import { fixed, label, training, type Run } from "./api";
import { ReportView } from "./Report";
import { StateBadge } from "./StateBadge";

const ACTIVE = ["queued", "running", "cancelling"];
const busy = (run: Run | undefined) => !!run && (ACTIVE.includes(run.state) || ACTIVE.includes(run.evaluating?.state ?? ""));

export function RunPage() {
  const { runId = "" } = useParams();
  // Task events (TaskWatcher) refresh this as they arrive; the interval covers a dropped stream.
  const query = useQuery({ queryKey: ["runs", runId], queryFn: () => training.run(runId), refetchInterval: (q) => (busy(q.state.data) ? 1000 : false) });
  const run = query.data;
  return (
    <Page
      title={run ? `${run.name || run.model_name}, run ${run.number}` : "Run"}
      crumbs={["Experiments", run?.experiment_name ?? "Experiment", run ? `Run ${run.number}` : "Run"]}
      lead={run && `${run.dataset.name} · ${run.summary.target} (${run.summary.task})`}
    >
      <Problem error={query.error} />
      {!run ? !query.isError && <Skeleton className="h-64" /> 
      : (
        <div className="grid min-w-0 grid-cols-[minmax(0,1fr)] content-start gap-8">
          <RunActions key={run.id} run={run} />
          <Record run={run} />
          <Charts run={run} />
          <RunDossier run={run} />
        </div>
      )}
    </Page>
  );
}

function Record({ run }: { run: Run }) {
  const client = useQueryClient();
  const cancel = useCancelTask();
  const evaluate = useMutation({
    mutationFn: () => training.evaluate(run.id),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["tasks"] });
      void client.invalidateQueries({ queryKey: ["runs", run.id] });
    },
  });
  const active = ACTIVE.includes(run.state);
  const evaluating = ACTIVE.includes(run.evaluating?.state ?? "");
  const progress = run.progress;
  const search = run.metrics?.search;
  const cross = run.metrics?.cross_validation;

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-8">
      <section aria-label="Status" className="border border-border bg-surface p-4">
        <div className="flex flex-wrap items-center gap-3">
          <StateBadge state={run.state} />
          {active && progress && (
            <p aria-live="polite">
              {progress.stage}
              {progress.total ? <span className="numeric text-xs"> · {count(progress.current ?? 0)} of {count(progress.total)} {progress.unit}</span> : null}
            </p>
          )}
          {active && run.state !== "cancelling" && <Button size="sm" variant="outline" onClick={() => cancel.mutate(run.task_id)}>Cancel</Button>}
          <span className="ml-auto flex flex-wrap gap-3">
            {run.state === "succeeded" && <Link className="underline" to={`/runs/${run.id}/evaluation`}>Evaluation workspace</Link>}
            {run.state === "succeeded" && !run.imported && <Link className="underline" to={`/predict?run=${run.id}`}>Predict</Link>}
            <Link className="underline" to={`/experiments/${run.experiment_id}`}>All runs of this experiment</Link>
            <Link className="underline" to={run.engine === "deep" ? `/training/new?from=${run.id}` : `/studio?from=${run.id}`}>Run again with changes</Link>
          </span>
        </div>
        {run.engine !== "deep" && active && progress?.total ? <progress className="mt-3 w-full accent-(--signal)" max={progress.total} value={progress.current ?? 0} aria-label={progress.stage} /> : null}
        {run.error && (
          <p role="alert" className="mt-3 border-l-2 border-danger pl-3 text-danger">
            {run.error.detail}
            {run.error.trace_id && <span className="numeric block text-xs">trace {run.error.trace_id}</span>}
          </p>
        )}
        {run.imported && <p className="mt-3 border-l-2 border-input pl-3">Imported record. It has no model files, so it cannot make predictions or be scored again.</p>}
        {run.warnings.map((w) => <p key={w} className="mt-3 border-l-2 border-warning pl-3">{w}</p>)}
        <h2 className="mt-4 font-semibold">Log</h2>
        <div role="log" aria-label="Run log" tabIndex={0} className="numeric max-h-48 overflow-auto text-xs">
          <ol>
            {run.logs.map((l, i) => <li key={i} className="break-words">{new Date(l.at).toLocaleTimeString()} · {l.message}</li>)}
          </ol>
          {!run.logs.length && <p className="text-muted-foreground">{run.state === "queued" || run.state === "running" ? "Nothing yet." : "Nothing was logged."}</p>}
        </div>
      </section>
      {run.state === "queued" && <QueuePanel current={run.task_id} />}

      {run.engine === "deep" && <Telemetry run={run} />}

      {run.metrics && (
        <>
          <section aria-labelledby="final">
            <Heading><span id="final">Final evaluation on the test part</span></Heading>
            {run.test ? (
              <>
                <ReportView title="Test" report={run.test} />
                {run.test_evaluation_count > 1 && <p className="mt-2 text-warning">Evaluated {run.test_evaluation_count} times. If you changed settings after looking at test results, this score is no longer independent.</p>}
              </>
            ) : (
              <p className="max-w-prose">{run.imported ? "This imported run was not scored on the test part before it was exported." : "The test rows have not been used. Evaluate once you have chosen your model: comparing many models on the test part makes its score optimistic."}</p>
            )}
            {run.summary.parts.test > 0 && !run.imported && (
              <Button className="mt-3" variant={run.test ? "outline" : "default"} disabled={evaluating || evaluate.isPending} onClick={() => evaluate.mutate()}>
                {evaluating ? "Evaluating…" : run.test ? "Evaluate again" : "Evaluate on the test set"}
              </Button>
            )}
            <Problem error={evaluate.error} />
            {run.evaluating?.error && <p role="alert" className="mt-2 text-danger">{run.evaluating.error.detail}</p>}
          </section>

          <section aria-labelledby="validation">
            <Heading><span id="validation">While training</span></Heading>
            {run.metrics.val ? <ReportView title="Validation" report={run.metrics.val} /> : <p>This split has no validation part.</p>}
            <details className="mt-4">
              <summary className="cursor-pointer font-semibold">Scores on training rows (only to spot overfitting)</summary>
              <div className="mt-2"><ReportView title="Training" report={run.metrics.train} /></div>
            </details>
          </section>

          {cross && (
            <section>
              <Heading>Cross-validation, {cross.folds} folds of the training part</Heading>
              <Table>
                <TableHeader><TableRow><TableHead>Metric</TableHead><TableHead className="text-right">Mean</TableHead><TableHead className="text-right">Std. deviation</TableHead></TableRow></TableHeader>
                <TableBody>
                  {Object.entries(cross.summary).map(([name, v]) => (
                    <TableRow key={name}><TableCell>{label(name)}</TableCell><TableCell className="numeric text-right text-xs">{fixed(v.mean)}</TableCell><TableCell className="numeric text-right text-xs">{fixed(v.std)}</TableCell></TableRow>
                  ))}
                </TableBody>
              </Table>
            </section>
          )}
          {search && (
            <section>
              <Heading>Search</Heading>
              <p className="mb-2">{search.candidates.length} candidates ranked by {label(search.metric)} on {search.compared_on}.</p>
              <Table>
                <TableHeader><TableRow><TableHead>Parameters</TableHead><TableHead className="text-right">Score</TableHead><TableHead>Chosen</TableHead></TableRow></TableHeader>
                <TableBody>
                  {search.candidates.map((c, i) => (
                    <TableRow key={i}>
                      <TableCell className="numeric text-xs">{Object.entries(c.params).map(([k, v]) => `${k} = ${v}`).join(", ")}</TableCell>
                      <TableCell className="numeric text-right text-xs">{fixed(c.score)}{c.std !== null && ` ± ${fixed(c.std)}`}</TableCell>
                      <TableCell>{i === search.selected && <Badge variant="signal">chosen</Badge>}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </section>
          )}
        </>
      )}

      {run.engine === "deep" ? <DeepRecord run={run} /> : (
      <section>
        <Heading>Record</Heading>
        <Facts
          items={[
            ["Dataset", <Link key="d" className="underline" to={`/datasets/${run.dataset.id}`}>{run.dataset.name}</Link>],
            ["Split", run.split?.name ?? "—"],
            ["Target", `${run.summary.target} (${run.summary.task})`],
            ["Parameters", Object.entries({ ...run.config.params, ...run.metrics?.search?.candidates[run.metrics.search.selected]?.params })
              .map(([k, v]) => `${k} = ${v}`).join(", ") || "none"],
            ["Imbalance", run.config.imbalance.replaceAll("_", " ")],
            ["Seed", run.seed],
            ["Started", when(run.created_at)],
            ["Libraries", [`scikit-learn ${run.environment.scikit_learn}`,
              ...["xgboost", "lightgbm"].filter((k) => k === run.config.model_key).map((k) => `${k} ${run.environment[k]}`),
              `Python ${run.environment.python}`].join(", ")],
            ["Model file", run.artifact ? <a key="f" className="underline" href={`${API_BASE_URL}/runs/${run.id}/model`} download>{bytes(run.artifact.size_bytes)}, download</a> : "not saved"],
          ]}
        />
        {run.artifact && <p className="mt-2 text-xs text-muted-foreground">Only load model files you trust: opening one with Python can run code.</p>}
      </section>
      )}
    </div>
  );
}
