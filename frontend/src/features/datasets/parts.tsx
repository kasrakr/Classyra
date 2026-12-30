import type { ReactNode } from "react";
import type { DatasetSummary, Task } from "@/api/client";
import { Badge } from "@/components/ui/badge";
import { count } from "@/lib/format";

/** Horizontal bars with the numbers written out, so color and length are not the only carriers. */
export function Distribution({ data, total }: { data: [string, number][]; total?: number }) {
  const max = Math.max(1, ...data.map(([, n]) => n));
  const shown = data.slice(0, 30);
  return (
    <div>
      <ul className="grid gap-1" aria-label="Class distribution">
        {shown.map(([name, n]) => (
          <li key={name} className="grid grid-cols-[minmax(0,12rem)_1fr_auto] items-center gap-3">
            <span className="truncate" title={name}>{name}</span>
            <span aria-hidden className="h-3 bg-(--chart-1)" style={{ width: `${(n / max) * 100}%` }} />
            <span className="numeric text-right text-xs">
              {count(n)}
              {total ? ` · ${((n / total) * 100).toFixed(1)}%` : ""}
            </span>
          </li>
        ))}
      </ul>
      {data.length > shown.length && <p className="mt-2 text-xs text-muted-foreground">Showing the first {shown.length} of {count(data.length)} classes.</p>}
    </div>
  );
}

export function Warnings({ title, items, tone = "warning" }: { title: string; items: string[]; tone?: "warning" | "danger" }) {
  if (!items.length) return null;
  return (
    <div role={tone === "danger" ? "alert" : undefined} className={`border-l-2 pl-3 ${tone === "danger" ? "border-danger" : "border-warning"}`}>
      <p className={`font-semibold ${tone === "danger" ? "text-danger" : "text-warning"}`}>{title}</p>
      <ul>
        {items.map((item) => (
          <li key={item}>{item}</li>
        ))}
      </ul>
    </div>
  );
}

export function StatusBadge({ status }: { status: DatasetSummary["status"] }) {
  if (status === "ready") return <Badge variant="success">Ready</Badge>;
  if (status === "source_missing") return <Badge variant="danger">Source files missing</Badge>;
  return <Badge variant="warning">Files removed</Badge>;
}

export const MODALITY: Record<string, string> = { tabular: "Tabular", text: "Text", image: "Image", fashionpedia: "Fashionpedia" };

export function TaskProgress({ task }: { task: Task | undefined }) {
  if (!task) return null;
  const { stage, current, total, unit } = task.progress;
  return (
    <div aria-live="polite">
      <p>
        {stage}
        {total ? <span className="numeric text-xs"> · {count(current ?? 0)} of {count(total)} {unit}</span> : null}
      </p>
      {task.error && <p role="alert" className="text-danger">{task.error.detail}</p>}
    </div>
  );
}

export function Facts({ items }: { items: [string, ReactNode][] }) {
  return (
    <dl className="grid grid-cols-[max-content_minmax(0,1fr)] gap-x-6 gap-y-1">
      {items.map(([term, value]) => (
        <div key={term} className="contents">
          <dt className="text-muted-foreground">{term}</dt>
          <dd className="break-words">{value}</dd>
        </div>
      ))}
    </dl>
  );
}
