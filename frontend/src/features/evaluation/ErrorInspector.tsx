import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { api } from "@/api/client";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { Choice as Pick, Problem } from "@/features/analysis/shared";
import { count } from "@/lib/format";
import { cn } from "@/lib/utils";
import { Explain } from "./Explain";
import { evaluation, type Choice, type Context, type ErrorItem } from "./api";

export type CellFilter = { truth: string | null; predicted: string | null };

export function ErrorInspector({ context, choice, classes, cell, onCell }: { context: Context; choice: Choice; classes: string[]; cell: CellFilter; onCell: (c: CellFilter) => void }) {
  const [show, setShow] = useState("errors");
  const [order, setOrder] = useState("most_confident");
  const [offset, setOffset] = useState(0);
  const [chosen, setChosen] = useState(0);
  const filtered = !!(cell.truth || cell.predicted);
  const filter = { show: filtered ? "all" : show, order, offset, ...cell };
  const query = useQuery({ queryKey: ["errors", context.run_id, choice, filter], queryFn: () => evaluation.errors(context.run_id, choice, filter) });
  const data = query.data;
  const item = data?.items[Math.min(chosen, (data?.items.length ?? 1) - 1)];
  const reset = () => { setOffset(0); setChosen(0); };
  const images = context.dataset.modality !== "tabular" && context.dataset.modality !== "text";

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-4">
      <div className="flex flex-wrap items-end gap-4">
        {filtered ? (
          <p>Rows{cell.truth && ` truly “${cell.truth}”`}{cell.predicted && ` predicted “${cell.predicted}”`}. <button type="button" className="cursor-pointer underline" onClick={() => { onCell({ truth: null, predicted: null }); reset(); }}>Clear</button></p>
        ) : (
          <>
            <div className="w-44"><Pick id="show" label="Rows" value={show} onChange={(v) => { setShow(v); reset(); }} options={[{ value: "errors", label: "Mistakes" }, { value: "correct", label: "Correct" }, { value: "all", label: "All" }]} /></div>
            <div className="w-56"><Pick id="truth" label="True class" value={cell.truth ?? "*"} onChange={(v) => { onCell({ ...cell, truth: v === "*" ? null : v }); reset(); }} options={[{ value: "*", label: "Any" }, ...classes.map((c) => ({ value: c, label: c }))]} /></div>
          </>
        )}
        <div className="w-56"><Pick id="order" label="Order" value={order} onChange={(v) => { setOrder(v); reset(); }} options={[{ value: "most_confident", label: "Most confident first" }, { value: "least_confident", label: "Least confident first" }, { value: "row", label: "Dataset order" }]} /></div>
      </div>
      <Problem error={query.error} />
      {!data ? !query.isError && <Skeleton className="h-64" /> : (
        <>
          <p className="text-muted-foreground">{count(data.wrong)} of {count(data.rows)} rows are wrong. {count(data.total)} match.{data.confidence && ` Confidence here means the ${data.confidence}${data.probabilities ? "" : " (not a probability)"}.`}</p>
          {!data.items.length ? <p>No rows match.</p> : (
            <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-[minmax(0,18rem)_minmax(0,1fr)]">
              <div>
                <ul aria-label="Matching rows" className="max-h-[28rem] overflow-auto border border-border">
                  {data.items.map((row, i) => (
                    <li key={row.sample_id} className="border-b border-border last:border-0">
                      <button type="button" aria-pressed={row === item} onClick={() => setChosen(i)} className={cn("flex w-full cursor-pointer items-center gap-3 p-2 text-left", row === item && "bg-surface")}>
                        {images && <img src={api.sampleImageUrl(context.dataset.id, row.sample_id, "thumb")} alt="" className="size-10 shrink-0 object-contain" />}
                        <span className="min-w-0 flex-1">
                          <span className="block truncate">{row.predicted.join(", ") || "no label"}</span>
                          <span className="block truncate text-xs text-muted-foreground">true: {row.truth.join(", ") || "no label"}</span>
                        </span>
                        <span className="text-xs">{row.correct ? "right" : "wrong"}</span>
                      </button>
                    </li>
                  ))}
                </ul>
                <div className="mt-2 flex items-center justify-between gap-2">
                  <Button size="sm" variant="outline" disabled={!offset} onClick={() => { setOffset(offset - 20); setChosen(0); }}>Previous</Button>
                  <span className="numeric text-xs">{offset + 1}–{offset + data.items.length}</span>
                  <Button size="sm" variant="outline" disabled={offset + data.items.length >= data.total} onClick={() => { setOffset(offset + 20); setChosen(0); }}>Next</Button>
                </div>
              </div>
              {item && <Sample item={item} context={context} images={images} />}
            </div>
          )}
        </>
      )}
    </div>
  );
}

function Sample({ item, context, images }: { item: ErrorItem; context: Context; images: boolean }) {
  return (
    <section aria-label="Selected row" className="min-w-0 border border-border bg-surface p-4">
      <p className="font-semibold">{item.correct ? "Correct" : "Wrong"}: predicted {item.predicted.join(", ") || "no label"}</p>
      <p>True: {item.truth.join(", ") || "no label"}</p>
      {images && <img src={api.sampleImageUrl(context.dataset.id, item.sample_id, context.dataset.modality === "fashionpedia" ? "crop" : "source")} alt={`Sample ${item.sample_id}`} className="mt-3 max-h-72 max-w-full object-contain" />}
      {item.input?.text !== undefined && <blockquote className="mt-3 max-h-48 overflow-auto border-l-2 border-border pl-3 break-words whitespace-pre-wrap">{item.input.text}</blockquote>}
      {item.input?.values && (
        <dl className="numeric mt-3 grid max-h-48 grid-cols-[auto_minmax(0,1fr)] gap-x-4 overflow-auto text-xs">
          {Object.entries(item.input.values).map(([k, v]) => <div key={k} className="contents"><dt className="text-muted-foreground">{k}</dt><dd className="break-words">{v}</dd></div>)}
        </dl>
      )}
      {images && context.engine !== "deep"
        ? <p className="mt-3 text-xs text-muted-foreground">Heatmaps need a model with convolution layers: Small CNN, ResNet-18 or MobileNetV3.</p>
        : <div className="mt-3"><Explain key={item.sample_id} id="row" runId={context.run_id} source={{ sample_id: item.sample_id }} /></div>}
      {item.scores && (
        <div className="mt-3">
          <h4 className="font-semibold">Top model scores</h4>
          <ul>
            {item.scores.map((s) => (
              <li key={s.label} className="flex items-center gap-3">
                <span className="w-32 shrink-0 truncate">{s.label}</span>
                {s.score >= 0 && s.score <= 1 && <meter className="h-2 flex-1" min={0} max={1} value={s.score} aria-label={`score for ${s.label}`} />}
                <span className="numeric ml-auto text-xs">{s.score.toFixed(4)}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
