import { useEffect, useMemo, useState } from "react";
import { Plot, type Trace } from "@/components/charts/Plot";
import { Heading } from "@/features/analysis/shared";
import { fixed, label, type Run } from "@/features/training/api";

const ACTIVE = ["queued", "running", "cancelling"];

/** What the run is doing, taken only from what the backend has reported. */
export function phaseOf(run: Run): string {
  if (run.state === "succeeded") return "Completed";
  if (run.state === "failed" || run.state === "interrupted") return "Failed";
  if (run.state === "cancelled") return "Cancelled";
  if (run.state === "cancelling") return "Cancelling";
  if (run.state === "queued") return "Queued";
  const stage = run.progress?.stage ?? "";
  if (stage.startsWith("Training")) return "Training";
  if (stage.startsWith("Validating")) return "Validating";
  if (stage.startsWith("Saving")) return "Saving";
  return "Preparing";
}

const duration = (seconds: number) => {
  const s = Math.max(0, Math.round(seconds));
  return s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${s % 60} s`;
};

function useElapsed(run: Run) {
  const [now, setNow] = useState(() => Date.now());
  const active = ACTIVE.includes(run.state);
  useEffect(() => {
    if (!active) return;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [active]);
  if (!run.started_at) return null;
  // Stored times are UTC, with or without the suffix.
  const time = (value: string) => Date.parse(/Z|[+-]\d\d:\d\d$/.test(value) ? value : `${value}Z`);
  const end = run.finished_at ? time(run.finished_at) : active ? now : null;
  return end === null ? null : duration((end - time(run.started_at)) / 1000);
}

export function Telemetry({ run }: { run: Run }) {
  const t = run.telemetry;
  const elapsed = useElapsed(run);
  const epochs = t?.epochs ?? [];
  const steps = t?.steps ?? [];
  const last = steps.at(-1);
  const current = t?.current;
  const monitor = run.config.training?.monitor ?? "val_loss";
  const metric = monitor !== "val_loss" ? monitor : run.summary.task === "multilabel" ? "f1_micro" : "balanced_accuracy";
  const latest = epochs.at(-1);

  // Keyed on how much has arrived, so an unchanged poll does not redraw.
  const loss = useMemo<Trace[]>(() => {
    const line = (name: string, key: "train_loss" | "val_loss", dash: string) => ({
      type: "scatter", mode: "lines+markers", name, x: epochs.map((e) => e.epoch), y: epochs.map((e) => e[key]), line: { dash },
    });
    return epochs.some((e) => e.val_loss !== null) ? [line("training", "train_loss", "solid"), line("validation", "val_loss", "dash")] : [line("training", "train_loss", "solid")];
  }, [epochs.length]);
  const score = useMemo<Trace[]>(
    () => [{ type: "scatter", mode: "lines+markers", name: label(metric), x: epochs.map((e) => e.epoch), y: epochs.map((e) => e.val_metrics[metric] ?? null) }],
    [epochs.length, metric],
  );
  const batches = useMemo<Trace[]>(
    () => [{ type: "scatter", mode: "lines", name: "batch loss", x: steps.map((s) => s.epoch - 1 + s.step / s.steps), y: steps.map((s) => s.loss) }],
    [steps.length, last?.epoch, last?.step],
  );

  const tiles: [string, string][] = [
    ["State", phaseOf(run)],
    ["Epoch", current ? `${current.epoch} of ${current.epochs}` : "—"],
    ["Step", last ? `${last.step} of ${last.steps}` : "—"],
    ["Batch loss", fixed(last?.loss)],
    [`Validation ${label(metric)}`, fixed(latest?.val_metrics[metric])],
    ["Validation loss", fixed(latest?.val_loss)],
    ["Device", run.summary && "device" in run.summary ? String((run.summary as { device?: string }).device).toUpperCase() : "—"],
    ["Elapsed", elapsed ?? "—"],
  ];

  return (
    <section aria-label="Training telemetry" className="grid grid-cols-[minmax(0,1fr)] gap-4">
      <dl className="grid grid-cols-2 gap-px border border-border bg-border sm:grid-cols-4">
        {tiles.map(([term, value]) => (
          <div key={term} className="bg-surface p-2">
            <dt className="text-xs text-muted-foreground">{term}</dt>
            <dd className="numeric text-lg">{value}</dd>
          </div>
        ))}
      </dl>
      {epochs.length || steps.length ? (
        <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-2">
          {epochs.length > 0 && (
            <div><Heading>Loss by epoch</Heading><Plot label="Training and validation loss by epoch" data={loss} x="Epoch" y="Loss" height={260} /></div>
          )}
          {epochs.some((e) => e.val_metrics[metric] !== undefined) && (
            <div><Heading>Validation {label(metric)}</Heading><Plot label={`Validation ${label(metric)} by epoch`} data={score} x="Epoch" height={260} /></div>
          )}
          {steps.length > 1 && (
            <div><Heading>Recent batches</Heading><Plot label="Loss of recent batches" data={batches} x="Epochs" y="Loss" height={260} /></div>
          )}
        </div>
      ) : (
        <p className="text-muted-foreground">{ACTIVE.includes(run.state) ? "No training step has finished yet." : "No training steps were recorded."}</p>
      )}
    </section>
  );
}
