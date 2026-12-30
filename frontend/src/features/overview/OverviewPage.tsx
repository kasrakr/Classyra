import { useQuery } from "@tanstack/react-query";
import { ExternalLink } from "lucide-react";
import { Link } from "react-router";
import { useHealth, useSummary } from "@/api/queries";
import { STEPS } from "@/app/navigation";
import { Page } from "@/components/shell/Page";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { records } from "@/features/experiments/api";
import { QueuePanel } from "@/features/tasks/QueuePanel";
import { TaskList } from "@/features/tasks/TaskList";
import { fixed } from "@/features/training/api";
import { StateBadge } from "@/features/training/StateBadge";

function RecentRuns() {
  const recent = useQuery({ queryKey: ["runs", "history", "recent"], queryFn: () => records.history("limit=5") });
  if (!recent.data?.items.length) return null;
  return (
    <section aria-labelledby="recent">
      <div className="mb-2 flex items-baseline justify-between gap-3">
        <h2 id="recent" className="font-display text-xl font-semibold">Latest runs</h2>
        <Link to="/experiments" className="underline">All runs</Link>
      </div>
      <ul className="border-t border-border">
        {recent.data.items.map((r) => (
          <li key={r.id} className="flex flex-wrap items-center gap-x-4 gap-y-1 border-b border-border py-2">
            <div className="min-w-0 flex-1 basis-60">
              <Link to={`/runs/${r.id}`} className="font-medium underline underline-offset-2">{r.experiment_name}, run {r.number}</Link>
              <p className="truncate text-muted-foreground">{r.model_name} on {r.dataset}</p>
            </div>
            {r.metric !== null && <span className="numeric text-xs">validation balanced accuracy {fixed(r.metric)}</span>}
            <StateBadge state={r.state} />
          </li>
        ))}
      </ul>
    </section>
  );
}

function GettingStarted() {
  const health = useHealth();
  const connected = !health.isError && health.data?.status === "ok";
  const steps = [
    {
      title: "Check the local setup",
      badge: <Badge variant={connected ? "success" : "warning"}>{connected ? "Ready" : health.isPending ? "Checking" : "Needs attention"}</Badge>,
      body: "Backend, database and task runner run on this computer. See where your files are kept.",
      action: <Button asChild variant="outline"><Link to="/settings">Open settings</Link></Button>,
    },
    {
      title: "Import your first dataset",
      badge: <Badge variant="signal">Next</Badge>,
      body: "A CSV or Excel table, text with labels, or folders of images. Synthetic data works too.",
      action: <Button asChild variant="outline"><Link to="/datasets/import">Import a dataset</Link></Button>,
    },
    {
      title: "Get Fashionpedia ready",
      badge: <Badge>Optional</Badge>,
      body: (
        <>
          Download the official files into <span className="numeric text-xs">data/inbox/fashionpedia</span>, then validate and register them. Images have their source sites' terms.
        </>
      ),
      action: (
        <Button asChild variant="outline">
          <a href="https://github.com/cvdfoundation/fashionpedia" target="_blank" rel="noreferrer">
            Official download page<ExternalLink aria-hidden />
          </a>
        </Button>
      ),
    },
  ];
  return (
    <section aria-labelledby="start">
      <h2 id="start" className="font-display text-xl font-semibold">Getting started</h2>
      <p className="text-muted-foreground">Your library is empty. Nothing here is sample data.</p>
      <ol className="mt-4 border-t border-border">
        {steps.map((step, index) => (
          <li key={step.title} className="grid gap-x-6 gap-y-2 border-b border-border py-4 sm:grid-cols-[3rem_1fr_auto] sm:items-center">
            <span aria-hidden className="numeric text-2xl text-muted-foreground">{index + 1}</span>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="text-base font-semibold">{step.title}</h3>
                {step.badge}
              </div>
              <p className="max-w-prose text-muted-foreground">{step.body}</p>
            </div>
            <div>{step.action}</div>
          </li>
        ))}
      </ol>
    </section>
  );
}

export function OverviewPage() {
  const summary = useSummary();
  const empty = summary.data && !summary.data.datasets && !summary.data.experiments;
  return (
    <Page title="Your bench" lead="A local workbench for classification: from a dataset to an evaluated, reproducible model.">
      <div className="grid grid-cols-[minmax(0,1fr)] gap-10 xl:grid-cols-[minmax(0,1fr)_17rem]">
        <div className="grid grid-cols-[minmax(0,1fr)] content-start gap-10">
          {summary.isPending && <Skeleton className="h-64" />}
          {summary.isError && <p role="alert">Your library cannot be read while the backend is unreachable.</p>}
          {empty && <GettingStarted />}
          {summary.data && !empty && (
            <>
              <p>Your library holds {summary.data.datasets} {summary.data.datasets === 1 ? "dataset" : "datasets"} and {summary.data.experiments} {summary.data.experiments === 1 ? "experiment" : "experiments"}. <Link to="/datasets" className="underline">Open the catalog</Link>.</p>
              <RecentRuns />
            </>
          )}
          <QueuePanel />
          <section aria-labelledby="tasks">
            <h2 id="tasks" className="mb-2 font-display text-xl font-semibold">Background tasks</h2>
            <TaskList />
          </section>
        </div>
        <aside aria-labelledby="path" className="xl:border-l xl:border-border xl:pl-6">
          <h2 id="path" className="font-display text-lg font-semibold">The path of a model</h2>
          <ol className="mt-3">
            {STEPS.map((step, index) => (
              <li key={step.id} className="relative flex gap-3 pb-4 last:pb-0">
                {index < STEPS.length - 1 && <span aria-hidden className="absolute top-5 bottom-0 left-[9px] w-px bg-line" />}
                <span aria-hidden className="numeric grid size-5 shrink-0 place-items-center border border-input text-[11px]">{index + 1}</span>
                <Link to={`/workflow/${step.id}`} className="underline-offset-2 hover:underline">{step.label}</Link>
              </li>
            ))}
          </ol>
        </aside>
      </div>
    </Page>
  );
}
