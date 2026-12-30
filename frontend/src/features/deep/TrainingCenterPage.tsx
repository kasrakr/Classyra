import { useQuery } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import { Link, useSearchParams } from "react-router";
import { useCancelTask } from "@/api/queries";
import { QueuePanel } from "@/features/tasks/QueuePanel";
import { Page } from "@/components/shell/Page";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Heading, Problem } from "@/features/analysis/shared";
import { fixed, label, training } from "@/features/training/api";
import { StateBadge } from "@/features/training/StateBadge";
import { when } from "@/lib/format";
import { Telemetry } from "./Telemetry";

const ACTIVE = ["queued", "running", "cancelling"];

export function TrainingCenterPage() {
  const [query, setQuery] = useSearchParams();
  const runs = useQuery({
    queryKey: ["runs", "deep"],
    queryFn: training.deepRuns,
    refetchInterval: (q) => (q.state.data?.some((r) => ACTIVE.includes(r.state)) ? 2000 : false),
  });
  const items = runs.data ?? [];
  // The chosen run, else one that is working now, else the newest.
  const id = query.get("run") ?? items.find((r) => ACTIVE.includes(r.state))?.id ?? items[0]?.id ?? "";
  const selected = useQuery({
    queryKey: ["runs", id],
    queryFn: () => training.run(id),
    enabled: !!id,
    refetchInterval: (q) => (q.state.data && ACTIVE.includes(q.state.data.state) ? 1000 : false),
  });
  const run = selected.data;
  const cancel = useCancelTask();
  // Follow the newest log line unless the reader has scrolled up.
  const log = useRef<HTMLDivElement>(null);
  const following = useRef(true);
  const newest = run?.logs.at(-1);
  useEffect(() => { following.current = true; }, [id]);
  useEffect(() => {
    if (log.current && following.current) log.current.scrollTop = log.current.scrollHeight;
  }, [id, newest?.at, newest?.message]);

  return (
    <Page
      title="Training Center"
      crumbs={["Training"]}
      lead="Neural network runs as they happen on this computer."
      actions={<Button asChild><Link to="/training/new">New neural network run</Link></Button>}
    >
      <Problem error={runs.error ?? selected.error} />
      {runs.isPending && <Skeleton className="h-64" />}
      {runs.data && !items.length && <p>No neural network has been trained yet. A run needs a dataset with a saved split.</p>}
      {run && (
        <section aria-labelledby="watched" className="mb-8">
          <div className="mb-3 flex flex-wrap items-center gap-3">
            <h2 id="watched" className="font-display text-xl font-semibold">{run.model_name}, run {run.number}</h2>
            <StateBadge state={run.state} />
            <span className="text-muted-foreground">{run.experiment_name}</span>
            <span className="ml-auto flex items-center gap-3">
              {["queued", "running"].includes(run.state) && <Button size="sm" variant="outline" onClick={() => cancel.mutate(run.task_id)}>Cancel</Button>}
              <Link className="underline" to={`/runs/${run.id}`}>Full record and evaluation</Link>
            </span>
          </div>
          {run.error && <p role="alert" className="mb-3 border-l-2 border-danger pl-3 text-danger">{run.error.detail}</p>}
          <Telemetry key={run.id} run={run} />
          <Heading>Log</Heading>
          <div ref={log} tabIndex={0} role="log" aria-label="Run log" onScroll={(e) => { const el = e.currentTarget; following.current = el.scrollHeight - el.scrollTop - el.clientHeight < 8; }} className="numeric max-h-48 overflow-auto text-xs">
            <ol>{run.logs.map((l, i) => <li key={i} className="break-words">{new Date(l.at).toLocaleTimeString()} · {l.message}</li>)}</ol>
          </div>
        </section>
      )}
      <div className="mb-8 empty:hidden"><QueuePanel current={id && items.find((r) => r.id === id)?.state === "queued" ? run?.task_id : undefined} /></div>
      {items.length > 0 && (
        <section>
          <Heading>Runs</Heading>
          <Table>
            <TableHeader><TableRow><TableHead>Run</TableHead><TableHead>State</TableHead><TableHead className="hidden sm:table-cell">Scores</TableHead><TableHead>Created</TableHead><TableHead><span className="sr-only">Watch</span></TableHead></TableRow></TableHeader>
            <TableBody>
              {items.map((r) => (
                <TableRow key={r.id}>
                  <TableCell><Link className="underline" to={`/runs/${r.id}`}>{r.experiment_name}, run {r.number}</Link><span className="block text-xs text-muted-foreground">{r.model_name}</span></TableCell>
                  <TableCell><StateBadge state={r.state} /></TableCell>
                  <TableCell className="numeric hidden text-xs sm:table-cell">{r.headline.map((h) => <span key={h.rows + h.name} className="block">{h.rows} {label(h.name)} {fixed(h.value)}</span>)}</TableCell>
                  <TableCell className="numeric text-xs">{when(r.created_at)}</TableCell>
                  <TableCell><Button size="sm" variant="ghost" aria-pressed={r.id === id} onClick={() => setQuery({ run: r.id })}>{r.id === id ? "Watching" : "Watch"}</Button></TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </section>
      )}
    </Page>
  );
}
