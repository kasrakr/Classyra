import { fixed, label, type Metric } from "./api";

/** One ruled list, not a wall of cards. An undefined metric says why. */
export function MetricList({ metrics }: { metrics: Metric[] }) {
  return (
    <dl className="grid gap-x-8 sm:grid-cols-2">
      {metrics.map((m) => (
        <div key={m.name} className="flex flex-wrap items-baseline justify-between gap-x-3 border-b border-border py-1.5">
          <dt>{label(m.name)}</dt>
          <dd className="numeric text-right">{m.value === null ? "N/A" : fixed(m.value)}</dd>
          {m.na_reason && <dd className="basis-full text-xs text-muted-foreground">{m.na_reason}</dd>}
        </div>
      ))}
    </dl>
  );
}
