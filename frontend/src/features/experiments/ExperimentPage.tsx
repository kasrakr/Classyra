import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { toast } from "sonner";
import { Page } from "@/components/shell/Page";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Problem } from "@/features/analysis/shared";
import { fixed, label, training } from "@/features/training/api";
import { StateBadge } from "@/features/training/StateBadge";
import { records } from "./api";

export function ExperimentPage() {
  const { experimentId = "" } = useParams();
  const navigate = useNavigate();
  const client = useQueryClient();
  const [confirming, setConfirming] = useState(false);
  const query = useQuery({
    queryKey: ["experiments", experimentId],
    queryFn: () => training.experiment(experimentId),
    refetchInterval: (q) => (q.state.data?.items.some((r) => ["queued", "running", "cancelling"].includes(r.state)) ? 1500 : false),
  });
  const e = query.data;
  const [objective, setObjective] = useState<string | null>(null);
  const saveObjective = () =>
    records.updateExperiment(experimentId, { objective: objective ?? "" }).then(
      () => client.invalidateQueries({ queryKey: ["experiments"] }).then(() => setObjective(null)),
      (error: Error) => toast.error("Not saved", { description: error.message }),
    );
  const remove = () =>
    training.deleteExperiment(experimentId).then(
      () => {
        void client.invalidateQueries({ queryKey: ["experiments"] });
        navigate("/experiments");
      },
      (error: Error) => toast.error("Not deleted", { description: error.message }),
    );
  return (
    <Page title={e?.name ?? "Experiment"} crumbs={["Experiments", e?.name ?? "Experiment"]} lead={e && `${e.dataset.name} · ${e.target} (${e.task_type}) · split ${e.split}`}>
      <Problem error={query.error} />
      {!e ? (
        !query.isError && <Skeleton className="h-40" />
      ) : (
        <>
          <div className="mb-6 max-w-prose">
            <label htmlFor="objective" className="block font-medium">Objective</label>
            <textarea id="objective" rows={2} maxLength={2000} className="w-full rounded-md border border-input bg-surface p-2" placeholder="What is this experiment trying to find out?"
              value={objective ?? e.objective ?? ""} onChange={(event) => setObjective(event.target.value)} />
            {objective !== null && <Button size="sm" onClick={saveObjective}>Save objective</Button>}
            {e.intent && <p className="mt-1 text-muted-foreground">Started as a {e.intent.model_family} experiment with {e.intent.model_key.replaceAll("_", " ")}.</p>}
          </div>
          <Table className="min-w-[40rem]">
            <TableHeader><TableRow><TableHead>Run</TableHead><TableHead>Model</TableHead><TableHead>State</TableHead><TableHead>Scores, by the rows they come from</TableHead><TableHead className="text-right">Seed</TableHead></TableRow></TableHeader>
            <TableBody>
              {e.items.map((r) => (
                <TableRow key={r.id}>
                  <TableCell className="whitespace-nowrap"><Link className="font-medium underline" to={`/runs/${r.id}`}>Run {r.number}</Link></TableCell>
                  <TableCell>{r.model_name}</TableCell>
                  <TableCell><StateBadge state={r.state} /></TableCell>
                  <TableCell className="numeric text-xs whitespace-normal">
                    {r.headline.filter((h) => h.name === "balanced_accuracy" || h.name === "f1_micro").map((h) => <span key={h.rows + h.name} className="block">{h.rows} {label(h.name)} {fixed(h.value)}</span>)}
                  </TableCell>
                  <TableCell className="numeric text-right text-xs">{r.seed}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
          <div className="mt-4 flex flex-wrap items-center gap-3">
            {e.items.filter((r) => r.state === "succeeded").length > 1 && (
              <Button asChild size="sm"><Link to={`/compare?runs=${e.items.filter((r) => r.state === "succeeded").slice(0, 8).map((r) => r.id).join(",")}`}>Compare finished runs</Link></Button>
            )}
            <Button asChild size="sm" variant="outline"><a href={records.exportUrl(e.id)} download>Export experiment</a></Button>
            {confirming ? (
              <>
                <span>Delete all {e.runs} runs and their model files?</span>
                <Button size="sm" onClick={remove}>Delete</Button>
                <Button size="sm" variant="ghost" onClick={() => setConfirming(false)}>Keep</Button>
              </>
            ) : (
              <Button size="sm" variant="outline" onClick={() => setConfirming(true)}>Delete experiment</Button>
            )}
          </div>
          <p className="mt-2 max-w-prose text-xs text-muted-foreground">An export holds the records, logs, split and stored predictions. It holds no dataset or model files, so whoever imports it needs the same dataset.</p>
        </>
      )}
    </Page>
  );
}
