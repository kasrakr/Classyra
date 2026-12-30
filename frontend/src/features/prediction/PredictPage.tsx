import { useMutation, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useSearchParams } from "react-router";
import { API_BASE_URL, request } from "@/api/client";
import { Page } from "@/components/shell/Page";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Choice, Heading, Problem } from "@/features/analysis/shared";
import { evaluation, type Context } from "@/features/evaluation/api";
import { Explain, type ExplainSource } from "@/features/evaluation/Explain";
import { count, when } from "@/lib/format";

type Schema = {
  context: Context; modality: "tabular" | "text" | "image" | "fashionpedia"; task: string; classes: string[]; positive: string | null;
  columns: { name: string; type: "number" | "category"; values: string[] }[] | null;
  explain: { available: boolean; method: "grad-cam" | "shap" | null; reason: string | null } | null;
  calibration: Calibration; tuned_available: boolean; model_sha256: string; limits: { rows: number; images: number; image_bytes: number };
};
type Calibration = { evaluated: boolean; part: string | null; ece: number | null; rows: number | null };
type Score = { label: string; score: number; threshold?: number; assigned?: boolean };
type Result = {
  id: string; predicted_at: string; model: { run_id: string; run_number: number; name: string; version: string; sha256: string };
  score_kind: "probability" | "decision" | null; calibration: Calibration; thresholds: string; warnings: string[];
  items: { index: number; input: Record<string, unknown>; labels: string[]; top: Score[] | null; per_label: Score[] | null }[];
};
type Body = { rows?: Record<string, string>[]; texts?: string[]; csv?: string; images?: { name: string; data: string }[]; top_k: number; thresholds: string };

const SHOWN = 100;

const base64 = (file: File) =>
  new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",", 2)[1] ?? "");
    reader.onerror = () => reject(new Error(`${file.name} could not be read.`));
    reader.readAsDataURL(file);
  });

export function PredictPage() {
  const [params, setParams] = useSearchParams();
  const runs = useQuery({ queryKey: ["runs", "all"], queryFn: evaluation.runs });
  const finished = (runs.data ?? []).filter((r) => r.state === "succeeded" && !r.imported);
  const run = params.get("run") ?? finished[0]?.id ?? "";
  const schema = useQuery({ queryKey: ["evaluation", run, "schema"], queryFn: () => request<Schema>(`/runs/${run}/prediction-schema`), enabled: !!run });

  return (
    <Page title="Prediction Studio" crumbs={["Predict"]} lead="Run a saved model, with its own preprocessing, on new input. Nothing leaves this computer.">
      <Problem error={runs.error ?? schema.error} />
      {runs.isPending ? <Skeleton className="h-24" /> : !finished.length && !run ? <p>No finished run yet. <Link className="underline" to="/studio">Train a model first.</Link></p> : (
        <div className="mb-6 max-w-xl">
          <Choice id="run" label="Model" value={run} onChange={(v) => setParams({ run: v }, { replace: true })} options={finished.map((r) => ({ value: r.id, label: `${r.experiment_name}, run ${r.number} · ${r.model_name}` }))} />
        </div>
      )}
      {schema.data ? <Studio key={run} schema={schema.data} /> : run && !schema.isError && <Skeleton className="h-48" />}
    </Page>
  );
}

function Studio({ schema }: { schema: Schema }) {
  const images = schema.modality === "image" || schema.modality === "fashionpedia";
  const [batch, setBatch] = useState(false);
  const [values, setValues] = useState<Record<string, string>>({});
  const [text, setText] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [tuned, setTuned] = useState(false);
  const [topK, setTopK] = useState(Math.min(3, schema.classes.length));
  const run = schema.context.run_id;
  // the pictures the shown results came from: the file input may change afterwards
  const [sent, setSent] = useState<{ name: string; data: string }[]>([]);

  const predict = useMutation({
    mutationFn: async () => {
      const body: Body = { top_k: topK, thresholds: tuned ? "tuned" : "default" };
      if (images) {
        const big = files.find((f) => f.size > schema.limits.image_bytes);
        if (big) throw new Error(`${big.name} is larger than ${schema.limits.image_bytes / 1024 ** 2} MB.`);
        if (files.length > schema.limits.images) throw new Error(`Choose at most ${schema.limits.images} images.`);
        body.images = await Promise.all(files.map(async (f) => ({ name: f.name, data: await base64(f) })));
        setSent(body.images);
      } else if (batch) body.csv = await files[0].text();
      else if (schema.modality === "text") body.texts = [text];
      else body.rows = [Object.fromEntries(schema.columns!.map((c) => [c.name, values[c.name] ?? ""]))];
      return request<Result>(`/runs/${run}/predictions`, { method: "POST", body });
    },
  });
  const ready = images || batch ? files.length > 0 : schema.modality === "text" ? !!text.trim() : true;
  const input = (accept: string, multiple: boolean, label: string) => (
    <div>
      <label htmlFor="files" className="mb-1 block font-medium">{label}</label>
      <input id="files" key={accept} type="file" accept={accept} multiple={multiple} onChange={(e) => setFiles([...(e.target.files ?? [])])} className="block w-full border border-input bg-surface p-2" />
    </div>
  );

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-8 lg:grid-cols-[minmax(0,22rem)_minmax(0,1fr)]">
      <form className="grid grid-cols-[minmax(0,1fr)] gap-4 self-start" onSubmit={(e) => { e.preventDefault(); if (ready) predict.mutate(); }}>
        {!images && (
          <div role="group" aria-label="Input mode" className="flex gap-2">
            {[["One", false], ["Batch from CSV", true]].map(([name, value]) => (
              <Button key={String(name)} type="button" size="sm" variant={batch === value ? "default" : "outline"} aria-pressed={batch === value} onClick={() => { setBatch(value as boolean); setFiles([]); predict.reset(); }}>{name}</Button>
            ))}
          </div>
        )}
        {images ? input("image/png,image/jpeg,image/webp,image/bmp,image/gif", true, "Images") : batch ? (
          <>
            {input(".csv,text/csv", false, "CSV file with a header row")}
            <p className="text-muted-foreground">Up to {count(schema.limits.rows)} rows. {schema.columns ? `Columns: ${schema.columns.map((c) => c.name).join(", ")}.` : "A column named text, or the columns the model was trained on."}</p>
          </>
        ) : schema.modality === "text" ? (
          <div>
            <label htmlFor="text" className="mb-1 block font-medium">Text</label>
            <textarea id="text" rows={6} value={text} onChange={(e) => setText(e.target.value)} className="w-full rounded-md border border-input bg-surface p-3" />
          </div>
        ) : (
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-1">
            {schema.columns!.map((c) => (
              <div key={c.name} className="min-w-0">
                <label htmlFor={`col-${c.name}`} className="mb-1 block font-medium break-words">{c.name} <span className="font-normal text-muted-foreground">({c.type}, empty = missing)</span></label>
                <Input id={`col-${c.name}`} inputMode={c.type === "number" ? "decimal" : undefined} list={c.values.length ? `list-${c.name}` : undefined} value={values[c.name] ?? ""} onChange={(e) => setValues({ ...values, [c.name]: e.target.value })} />
                {c.values.length > 0 && <datalist id={`list-${c.name}`}>{c.values.map((v) => <option key={v} value={v} />)}</datalist>}
              </div>
            ))}
          </div>
        )}
        {schema.modality === "fashionpedia" && <p className="text-muted-foreground">This model learned from crops of single garments, so send pictures cropped the same way.</p>}
        {schema.task === "multiclass" && (
          <div className="w-32"><label htmlFor="topk" className="mb-1 block font-medium">Top classes</label><Input id="topk" type="number" min={1} max={Math.min(20, schema.classes.length)} value={topK} onChange={(e) => setTopK(Math.max(1, Number(e.target.value)))} /></div>
        )}
        {schema.tuned_available && (
          <label className="flex items-center gap-2"><input type="checkbox" className="accent-(--signal)" checked={tuned} onChange={(e) => setTuned(e.target.checked)} />Use thresholds tuned on validation</label>
        )}
        <Button type="submit" disabled={!ready || predict.isPending}>{predict.isPending ? "Predicting…" : "Predict"}</Button>
        <p className="text-xs text-muted-foreground">
          Model: {schema.context.model_name} v{schema.context.model_version}, run {schema.context.number}. <Link className="underline" to={`/runs/${run}/evaluation`}>Its evaluation</Link>
        </p>
      </form>
      <section aria-live="polite" className="min-w-0">
        <Problem error={predict.error} />
        {predict.data ? <Results key={predict.data.id} result={predict.data} modality={schema.modality} images={sent} explain={schema.explain} /> : !predict.error && <p className="text-muted-foreground">Results appear here.</p>}
      </section>
    </div>
  );
}

function Results({ result, modality, images, explain }: { result: Result; modality: Schema["modality"]; images: { name: string; data: string }[]; explain: Schema["explain"] }) {
  const [chosen, setChosen] = useState(result.items.length === 1 ? 1 : 0);
  const item = explain?.available ? result.items[chosen - 1] : undefined;
  let source: ExplainSource | undefined;
  if (item) {
    if (explain!.method === "grad-cam") source = images[chosen - 1] && { image: images[chosen - 1] };
    else source = modality === "text" ? { text: String(item.input.text) } : { row: item.input };
  }
  const c = result.calibration;
  const url = (format: string) => `${API_BASE_URL}/runs/${result.model.run_id}/predictions/${result.id}/download?format=${format}`;
  const shown = (s: Score) => (result.score_kind === "probability" ? s.score.toFixed(4) : s.score.toFixed(3));
  const describe = (input: Record<string, unknown>) => String(input.file ?? input.text ?? Object.entries(input).map(([k, v]) => `${k}=${v ?? ""}`).join(", "));
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-3">
      <Heading>{result.items.length === 1 ? "Prediction" : `${count(result.items.length)} predictions`}</Heading>
      <p className="text-muted-foreground">{result.model.name} v{result.model.version}, run {result.model.run_number} <span className="numeric text-xs">({result.model.sha256.slice(0, 12)})</span> · {when(result.predicted_at)}</p>
      <p className="border-l-2 border-warning pl-3">
        {result.score_kind === null ? "This model gives labels only, no scores." : result.score_kind === "decision" ? "Scores are decision values, not probabilities. They only rank." : "Scores are the model's probabilities, not corrected for calibration: do not read them as the chance of being right."}
        {result.score_kind === "probability" && (c.evaluated ? ` Measured on ${c.rows} ${c.part === "val" ? "validation" : "test"} rows, the expected calibration error was ${c.ece!.toFixed(3)}.` : " Calibration has not been measured.")}
      </p>
      {result.warnings.map((w) => <p key={w} className="border-l-2 border-warning pl-3">{w}</p>)}
      <p className="flex gap-3">Export: <a className="underline" href={url("csv")}>CSV</a><a className="underline" href={url("json")}>JSON</a></p>
      <Table>
        <TableHeader><TableRow><TableHead>#</TableHead><TableHead>Input</TableHead><TableHead>Predicted</TableHead><TableHead>Scores</TableHead></TableRow></TableHeader>
        <TableBody>
          {result.items.slice(0, SHOWN).map((item) => (
            <TableRow key={item.index}>
              <TableCell className="numeric">{item.index}</TableCell>
              <TableCell className="max-w-[16rem] truncate">
                {describe(item.input)}
                {explain?.available && result.items.length > 1 && <button type="button" aria-pressed={chosen === item.index} className="block cursor-pointer text-xs underline" onClick={() => setChosen(item.index)}>Explain</button>}
              </TableCell>
              <TableCell className="font-semibold">{item.labels.join(", ") || "no label"}</TableCell>
              <TableCell className="numeric text-xs">
                {item.top?.map((s) => <span key={s.label} className="block">{s.label} {shown(s)}</span>)}
                {item.per_label && (
                  <details open={result.items.length === 1}>
                    <summary className="cursor-pointer">{item.per_label.length} labels</summary>
                    {item.per_label.map((s) => <span key={s.label} className="block">{s.assigned ? "✓" : "–"} {s.label} {shown(s)} (threshold {s.threshold})</span>)}
                  </details>
                )}
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      {item && source && (
        <section aria-label="Explanation" className="border border-border bg-surface p-4">
          <p className="mb-2 truncate font-semibold">Row {item.index}: {describe(item.input)}</p>
          <Explain key={chosen} id="prediction" runId={result.model.run_id} source={source} />
        </section>
      )}
      {explain && !explain.available && <p className="text-muted-foreground">{explain.reason}</p>}
      {result.items.length > SHOWN && <p>The first {SHOWN} are shown. The export has all of them.</p>}
    </div>
  );
}
