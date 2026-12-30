import { useMutation } from "@tanstack/react-query";
import { request } from "@/api/client";
import { Button } from "@/components/ui/button";
import { Choice, Problem } from "@/features/analysis/shared";

export type ExplainSource = { sample_id: number } | { image: { name: string; data: string } } | { row: Record<string, unknown> } | { text: string };
type Common = { label: string; score: number; predicted: string[]; classes: string[] };
type Heatmap = Common & { kind: "image"; layer: string; map_size: [number, number]; input_size: number; empty: boolean; view: string; overlay: string };
type Part = { text: string; contribution: number };
export type Shap = Common & {
  kind: "tabular" | "text"; base: number; score_kind: "probability" | "decision"; exact: boolean; orders: number; background_rows: number;
  features: { name: string; value: string | null; contribution: number }[]; parts: Part[] | null;
};

const SHOWN = 15;

/** Why the model answered so, for one input, asked for when wanted: Grad-CAM for a picture, SHAP values otherwise. Give it a `key` per input. */
export function Explain({ runId, source, id }: { runId: string; source: ExplainSource; id: string }) {
  const explain = useMutation({
    mutationFn: (label: string | null) => request<Heatmap | Shap>(`/runs/${runId}/explanations`, { method: "POST", body: { ...source, label } }),
  });
  const data = explain.data;
  const image = "image" in source;

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-3">
      {!data && (
        <Button type="button" size="sm" variant="outline" className="justify-self-start" disabled={explain.isPending} onClick={() => explain.mutate(null)}>
          {explain.isPending ? (image ? "Making the heatmap…" : "Explaining…") : image ? "Show where the model looked" : "Explain this prediction"}
        </Button>
      )}
      <Problem error={explain.error} />
      {data && (
        <>
          <div className="max-w-xs">
            <Choice id={`${id}-class`} label="Explain the score for" value={data.label} onChange={(v) => explain.mutate(v)} options={data.classes.map((c) => ({ value: c, label: data.predicted.includes(c) ? `${c} (predicted)` : c }))} />
          </div>
          {data.kind === "image" ? <HeatmapView data={data} /> : <ShapView data={data} />}
        </>
      )}
    </div>
  );
}

function HeatmapView({ data }: { data: Heatmap }) {
  return (
    <>
      <div className="flex flex-wrap gap-3">
        <figure className="w-full max-w-64">
          <img src={data.view} alt="The picture as the model sees it" className="w-full border border-border" />
          <figcaption className="text-xs text-muted-foreground">As the model sees it, {data.input_size}×{data.input_size} pixels</figcaption>
        </figure>
        <figure className="w-full max-w-64">
          <img src={data.overlay} alt={`Grad-CAM heatmap for ${data.label}`} className="w-full border border-border" />
          <figcaption className="text-xs text-muted-foreground">Grad-CAM for “{data.label}”, score {data.score.toFixed(4)}</figcaption>
        </figure>
      </div>
      {data.empty && <p className="border-l-2 border-warning pl-3">No area raised the score for “{data.label}”, so the map is empty.</p>}
      <p className="text-xs text-muted-foreground">
        Bright areas raised this score. The map has {data.map_size[0]}×{data.map_size[1]} cells, so it is coarse. It shows where the model looked, not whether that is a good reason.
      </p>
    </>
  );
}

const signed = (v: number) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(4)}`;

export function ShapView({ data }: { data: Shap }) {
  const largest = Math.max(...data.features.map((f) => Math.abs(f.contribution)), 1e-12);
  const shown = data.features.slice(0, SHOWN);
  const rest = data.features.slice(SHOWN).reduce((sum, f) => sum + f.contribution, 0);
  const unit = data.score_kind === "probability" ? "probability" : "decision value";
  return (
    <>
      <p>
        The {unit} for “{data.label}” is <span className="numeric">{data.score.toFixed(4)}</span>. {data.kind === "text" ? "An empty text" : "An average training row"} gets <span className="numeric">{data.base.toFixed(4)}</span>; the {data.kind === "text" ? "words" : "columns"} below account for the difference.
      </p>
      {data.parts && (
        <p aria-label="Text with each part shaded by its contribution" className="max-h-48 overflow-auto border border-border p-3 leading-7 break-words">
          {data.parts.map((part, i) => (
            <span key={i} title={signed(part.contribution)}>
              <span className="rounded-sm px-0.5" style={{ background: `color-mix(in srgb, var(${part.contribution > 0 ? "--chart-2" : "--chart-1"}) ${Math.round((Math.abs(part.contribution) / largest) * 55)}%, transparent)` }}>{part.text}</span>{" "}
            </span>
          ))}
        </p>
      )}
      <ul aria-label="Contributions" className="grid gap-1">
        {shown.map((f, i) => (
          <li key={i} className="grid grid-cols-[minmax(0,1fr)_8rem_5rem] items-center gap-2">
            <span className="truncate" title={f.value === null ? f.name : `${f.name} = ${f.value}`}>{f.name}{f.value !== null && <span className="text-muted-foreground"> = {f.value}</span>}</span>
            <span aria-hidden className="relative block h-3 border-x border-border">
              <span className="absolute inset-y-0 left-1/2 w-px bg-line" />
              <span className="absolute inset-y-0" style={{ background: `var(${f.contribution > 0 ? "--chart-2" : "--chart-1"})`, width: `${(Math.abs(f.contribution) / largest) * 50}%`, ...(f.contribution > 0 ? { left: "50%" } : { right: "50%" }) }} />
            </span>
            <span className="numeric text-right text-xs">{signed(f.contribution)}</span>
          </li>
        ))}
      </ul>
      {data.features.length > SHOWN && <p className="text-xs">The other {data.features.length - SHOWN} together: <span className="numeric">{signed(rest)}</span></p>}
      <p className="text-xs text-muted-foreground">
        SHAP values: plus raised the score, minus lowered it. {data.exact ? "Computed exactly" : `Estimated from ${data.orders} sampled orders, so small values are rough`}
        {data.kind === "text" ? ", by leaving words out." : `, against ${data.background_rows} training rows.`} They describe this model, not cause and effect.
      </p>
    </>
  );
}
