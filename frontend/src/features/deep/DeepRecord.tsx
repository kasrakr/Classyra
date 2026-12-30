import { API_BASE_URL } from "@/api/client";
import { Link } from "react-router";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Heading } from "@/features/analysis/shared";
import { Facts } from "@/features/datasets/parts";
import { bytes, count, when } from "@/lib/format";
import type { DeepSummary, Run } from "@/features/training/api";

const FILES: Record<string, string> = { model: "best weights", checkpoint: "last checkpoint", best_checkpoint: "best epoch so far", preprocessor: "table preprocessing" };

export function DeepRecord({ run }: { run: Run }) {
  const s = run.summary as unknown as DeepSummary;
  const o = run.config.training!;
  const env = run.environment;
  const done = run.metrics?.training;
  const timing = run.metrics?.timing;
  return (
    <section>
      <Heading>Record</Heading>
      <Facts
        items={[
          ["Dataset", <Link key="d" className="underline" to={`/datasets/${run.dataset.id}`}>{run.dataset.name}</Link>],
          ["Split", run.split?.name ?? "—"],
          ["Target", `${run.summary.target} (${run.summary.task})`],
          ["Architecture", Object.entries(run.config.params).map(([k, v]) => `${k} = ${v}`).join(", ") || "none"],
          ["Size", `${count(s.parameters)} parameters, ${count(s.trainable_parameters)} trained`],
          ["Loss", `${s.loss}${s.loss_weights ? ", weighted from training counts" : ""}`],
          ["Optimizer", `${o.optimizer}, rate ${o.learning_rate}, weight decay ${o.weight_decay}, batch ${o.batch_size}`],
          ["Schedule", `${o.epochs} epochs, scheduler ${o.scheduler}${o.early_stopping ? `, stop after ${o.patience} without better ${o.monitor}` : ""}${o.grad_clip ? `, clip ${o.grad_clip}` : ""}`],
          ...(done ? [["Trained", `${done.epochs_run} epochs in ${done.seconds.toFixed(1)} s, best was epoch ${done.best_epoch}${done.stopped_early ? " (stopped early)" : ""}${done.resumed_after_epoch ? `; resumed after epoch ${done.resumed_after_epoch}` : ""}`] as [string, string]] : []),
          ...(timing?.test ?? timing?.validation ? [["Inference", `${(timing.test ?? timing.validation).ms_per_sample} ms per row on ${String(env.device).toUpperCase()}`] as [string, string]] : []),
          ["Device", env.device_name ? `${env.device_name}, ${env.torch_threads} threads` : s.device.toUpperCase()],
          ["Seed", `${run.seed}${o.deterministic ? ", deterministic algorithms requested" : ""}`],
          ["Started", when(run.created_at)],
          ["Libraries", `PyTorch ${env.torch}, torchvision ${env.torchvision}, Python ${env.python}`],
          [
            "Files",
            run.files.length ? (
              <span key="f" className="flex flex-wrap gap-3">
                {run.files.map((kind) => <a key={kind} className="underline" href={`${API_BASE_URL}/runs/${run.id}/model?kind=${kind}`} download>{FILES[kind] ?? kind}</a>)}
                {run.artifact && <span className="text-muted-foreground">({bytes(run.artifact.size_bytes)} best weights)</span>}
              </span>
            ) : "not saved",
          ],
        ]}
      />
      <p className="mt-2 text-xs text-muted-foreground">
        The same seed does not guarantee identical numbers on another device or library version.
        {run.files.includes("preprocessor") && " The preprocessing file is a Python pickle: only open files you trust."}
      </p>
      <details className="mt-4">
        <summary className="cursor-pointer font-semibold">Model summary</summary>
        <Table>
          <TableHeader><TableRow><TableHead>Layer</TableHead><TableHead>Type</TableHead><TableHead className="text-right">Parameters</TableHead></TableRow></TableHeader>
          <TableBody>
            {s.layers.map((l) => (
              <TableRow key={l.name}><TableCell className="numeric text-xs">{l.name}</TableCell><TableCell>{l.type}</TableCell><TableCell className="numeric text-right text-xs">{count(l.parameters)}</TableCell></TableRow>
            ))}
          </TableBody>
        </Table>
      </details>
      {s.label_mapping && (
        <details className="mt-3">
          <summary className="cursor-pointer font-semibold">Outputs and their classes ({s.label_mapping.length})</summary>
          <Table>
            <TableHeader><TableRow><TableHead className="text-right">Output</TableHead><TableHead>Class</TableHead><TableHead className="text-right">Dataset ID</TableHead></TableRow></TableHeader>
            <TableBody>
              {s.label_mapping.map((c) => (
                <TableRow key={c.index}><TableCell className="numeric text-right text-xs">{c.index}</TableCell><TableCell>{c.name}</TableCell><TableCell className="numeric text-right text-xs">{c.external_id ?? "—"}</TableCell></TableRow>
              ))}
            </TableBody>
          </Table>
        </details>
      )}
    </section>
  );
}
