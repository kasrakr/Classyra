import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { Link, useParams } from "react-router";
import { toast } from "sonner";
import type { DatasetDetail } from "@/api/client";
import { useDataset } from "@/api/queries";
import { Page } from "@/components/shell/Page";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { count } from "@/lib/format";
import { analysis, type Preview, type Split, type StepParam, type StepSetting, type StepSpec, type Table2D } from "./api";
import { DatasetNav } from "./DatasetNav";
import { Choice, Heading, Problem } from "./shared";

export function PreparePage() {
  const { datasetId = "" } = useParams();
  const dataset = useDataset(datasetId);
  const splits = useQuery({ queryKey: ["datasets", datasetId, "splits"], queryFn: () => analysis.splits(datasetId) });
  const modality = dataset.data ? (dataset.data.source === "fashionpedia" ? "image" : dataset.data.modality) : null;
  const specs = useQuery({ queryKey: ["steps", modality], queryFn: () => analysis.steps(modality!), enabled: !!modality, staleTime: Infinity });
  return (
    <Page title="Preprocessing" crumbs={["Datasets", dataset.data?.name ?? "Dataset", "Preprocessing"]} lead="Every learned value comes from the training part. Validation and test only receive what was learned.">
      <DatasetNav datasetId={datasetId} />
      <Problem error={dataset.error ?? splits.error ?? specs.error} />
      {splits.data && !splits.data.length ? (
        <p>Preprocessing is fitted on a training part, so <Link className="underline" to={`/datasets/${datasetId}/split`}>save a split first</Link>.</p>
      ) : !dataset.data || !splits.data || !specs.data ? (
        !dataset.isError && <Skeleton className="h-64" />
      ) : (
        <Editor dataset={dataset.data} modality={modality!} splits={splits.data} specs={specs.data} />
      )}
    </Page>
  );
}

const initial = (specs: StepSpec[]): StepSetting[] =>
  specs.map((s) => ({ id: s.id, enabled: s.enabled || s.required, params: Object.fromEntries(s.params.map((p) => [p.name, p.default])) }));

function Editor({ dataset, modality, splits, specs }: { dataset: DatasetDetail; modality: string; splits: Split[]; specs: StepSpec[] }) {
  const client = useQueryClient();
  const [splitId, setSplitId] = useState(splits[0].id);
  const [steps, setSteps] = useState(() => initial(specs));
  const [name, setName] = useState("");
  const [loaded, setLoaded] = useState("");
  const [offset, setOffset] = useState(0);
  const configs = useQuery({ queryKey: ["configs"], queryFn: analysis.configs });
  const usable = configs.data?.filter((c) => c.modality === modality) ?? [];
  const preview = useMutation({ mutationFn: (from: number) => analysis.preview(dataset.id, splitId, steps, from) });
  const save = useMutation({
    mutationFn: () => analysis.saveConfig(name, modality, steps),
    onSuccess: (config) => {
      setLoaded(config.id);
      toast.success(`Saved “${config.name}”`);
      void client.invalidateQueries({ queryKey: ["configs"] });
    },
  });
  // Any change makes the shown results out of date, so they are cleared.
  const change = (next: StepSetting[]) => {
    setSteps(next);
    preview.reset();
  };
  const run = (from = 0) => {
    setOffset(from);
    preview.mutate(from);
  };
  const update = (id: string, patch: Partial<StepSetting>) => change(steps.map((s) => (s.id === id ? { ...s, ...patch } : s)));
  const invalid = steps.some((s) => s.enabled && Object.values(s.params).some((v) => typeof v === "number" && Number.isNaN(v)));

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-8">
      <div className="grid gap-3 border border-border bg-surface p-4 sm:grid-cols-2 lg:grid-cols-4">
        <Choice id="split" label="Split" value={splitId} onChange={(v) => { setSplitId(v); preview.reset(); }} options={splits.map((s) => ({ value: s.id, label: s.name }))} />
        <Choice
          id="config"
          label="Load a saved configuration"
          value={loaded}
          onChange={(id) => {
            const config = usable.find((c) => c.id === id)!;
            setLoaded(id);
            setName(config.name);
            change(config.steps);
          }}
          options={usable.map((c) => ({ value: c.id, label: c.name }))}
        />
        <label className="font-medium">Configuration name<Input maxLength={120} value={name} onChange={(e) => setName(e.target.value)} /></label>
        <div className="flex items-end gap-2">
          <Button variant="outline" disabled={!name.trim() || save.isPending || invalid} onClick={() => save.mutate()}>Save</Button>
          {loaded && (
            <Button variant="ghost" onClick={() => analysis.deleteConfig(loaded).then(() => { setLoaded(""); void client.invalidateQueries({ queryKey: ["configs"] }); }, (e: Error) => toast.error("Not deleted", { description: e.message }))}>
              Delete
            </Button>
          )}
        </div>
      </div>
      <Problem error={save.error} />

      <section aria-labelledby="pipeline">
        <Heading><span id="pipeline">Pipeline, in the order it runs</span></Heading>
        <ol className="border-l border-input pl-5">
          {specs.map((spec, index) => {
            const step = steps.find((s) => s.id === spec.id)!;
            return (
              <li key={spec.id} className="relative border-b border-border py-4">
                <span aria-hidden className={`numeric absolute top-4 -left-8 grid size-6 place-items-center border text-[11px] ${step.enabled ? "border-signal bg-signal text-on-signal" : "border-input bg-canvas"}`}>{index + 1}</span>
                <div className="flex flex-wrap items-center gap-3">
                  <label className="flex items-center gap-2 font-semibold">
                    <input type="checkbox" className="accent-(--signal)" checked={step.enabled} disabled={spec.required} onChange={(e) => update(spec.id, { enabled: e.target.checked })} />
                    {spec.name}
                  </label>
                  {spec.learns && <Badge variant="signal">learned from training</Badge>}
                  {!step.enabled && <Badge>off</Badge>}
                </div>
                <p className="text-muted-foreground">{spec.help}</p>
                {step.enabled && (
                  <div className="mt-2 flex flex-wrap items-end gap-3">
                    {(spec.id === "input" && dataset.source !== "fashionpedia" ? [] : spec.params).map((p) => (
                      <Field key={p.name} id={`${spec.id}-${p.name}`} param={p} value={step.params[p.name]} columns={dataset.columns.map((c) => c.name).filter((c) => !dataset.label_fields.some((f) => f.name === c))} onChange={(v) => update(spec.id, { params: { ...step.params, [p.name]: v } })} />
                    ))}
                  </div>
                )}
                {preview.data && (
                  <div className="mt-2 border-l-2 border-signal pl-3">
                    <p>{step.enabled ? (preview.data.summaries[spec.id] ?? "Applied.") : "Off."}</p>
                    {step.enabled && preview.data.notes[spec.id]?.slice(0, 12).map((n) => <p key={n} className={n.startsWith("Possible identifiers") ? "text-warning" : "text-xs text-muted-foreground"}>{n}</p>)}
                  </div>
                )}
              </li>
            );
          })}
        </ol>
      </section>

      <div className="flex flex-wrap items-center gap-3">
        <Button onClick={() => run(0)} disabled={preview.isPending || invalid}>{preview.isPending ? "Fitting on training data…" : "Fit on training data and preview"}</Button>
        {invalid && <span className="text-danger">A number is missing.</span>}
      </div>
      <Problem error={preview.error} />
      {preview.data && <Results data={preview.data} onMore={modality === "tabular" ? undefined : () => run(offset + 4)} />}
    </div>
  );
}

function Field({ id, param, value, columns, onChange }: { id: string; param: StepParam; value: unknown; columns: string[]; onChange: (v: unknown) => void }) {
  if (param.type === "select") return <div className="w-64"><Choice id={id} label={param.label} value={String(value)} onChange={onChange} options={param.options!} /></div>;
  if (param.type === "boolean") {
    return (
      <label className="flex items-center gap-2 py-1.5">
        <input type="checkbox" className="accent-(--signal)" checked={value === true} onChange={(e) => onChange(e.target.checked)} />
        {param.label}
      </label>
    );
  }
  if (param.type === "number") {
    return (
      <label className="w-56 font-medium">
        {param.label}
        <Input type="number" min={param.min} max={param.max} step={param.integer ? 1 : "any"} value={Number.isNaN(value) ? "" : String(value)} onChange={(e) => onChange(e.target.value === "" ? NaN : Number(e.target.value))} />
      </label>
    );
  }
  const chosen = value as string[];
  return (
    <fieldset className="w-full">
      <legend className="font-medium">{param.label}</legend>
      <div className="flex max-h-40 flex-wrap gap-x-5 gap-y-1 overflow-auto">
        {columns.map((c) => (
          <label key={c} className="flex items-center gap-1.5">
            <input type="checkbox" className="accent-(--signal)" checked={chosen.includes(c)} onChange={(e) => onChange(e.target.checked ? [...chosen, c] : chosen.filter((x) => x !== c))} />
            {c}
          </label>
        ))}
      </div>
    </fieldset>
  );
}

function Grid({ title, data }: { title: string; data: Table2D }) {
  return (
    <div className="min-w-0">
      <h3 className="font-semibold">{title}</h3>
      <Table>
        <TableHeader><TableRow>{data.columns.map((c, i) => <TableHead key={i}>{c}</TableHead>)}</TableRow></TableHeader>
        <TableBody>
          {data.rows.map((row, i) => (
            <TableRow key={i}>{row.map((v, j) => <TableCell key={j} className="numeric max-w-48 truncate text-xs">{v ?? <span className="text-warning">missing</span>}</TableCell>)}</TableRow>
          ))}
        </TableBody>
      </Table>
    </div>
  );
}

function Results({ data, onMore }: { data: Preview; onMore?: () => void }) {
  const classes = useMemo(() => Object.keys(data.classes.before).slice(0, 50), [data]);
  const changed = classes.some((c) => data.classes.before[c] !== data.classes.after[c]);
  return (
    <section aria-labelledby="results" className="grid grid-cols-[minmax(0,1fr)] gap-5">
      <div>
        <Heading><span id="results">Result</span></Heading>
        <p>
          Fitted on {count(data.fitted_on.samples)} training samples. {count(data.parts.val)} validation and {count(data.parts.test)} test samples were not used.
          {data.features_in !== null && ` Features: ${count(data.features_in)} → ${count(data.features_out)}.`}
        </p>
      </div>
      {data.before && data.after && (
        <>
          <Grid title="Training rows before" data={data.before} />
          <Grid title="The same rows after" data={data.after} />
        </>
      )}
      {data.vocabulary && <p><strong>Start of the vocabulary:</strong> <span className="numeric text-xs break-words">{data.vocabulary.join(" · ")}</span></p>}
      {data.transforms && (
        <div className="grid gap-4 sm:grid-cols-2">
          {(["training", "evaluation"] as const).map((mode) => (
            <div key={mode}>
              <h3 className="font-semibold">{mode === "training" ? "Transforms in training" : "Validation and test (deterministic)"}</h3>
              <ol className="numeric list-decimal pl-5 text-xs">{data.transforms![mode].map((t) => <li key={t}>{t}</li>)}</ol>
            </div>
          ))}
        </div>
      )}
      {data.examples && (
        <div>
          <div className="mb-2 flex items-center justify-between">
            <h3 className="font-semibold">Training examples, before and after</h3>
            {onMore && <Button size="sm" variant="outline" onClick={onMore}>Show others</Button>}
          </div>
          <ul className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
            {data.examples.map((ex, i) => (
              <li key={i} className="min-w-0 border border-border p-3">
                <p className="font-medium break-words">{ex.label}</p>
                {ex.before ? (
                  <>
                    <div className="mt-2 flex flex-wrap items-start gap-3">
                      <figure><img src={ex.before} alt="Before" className="max-h-40 max-w-40 border border-border" /><figcaption className="numeric text-xs">before {ex.original_size?.join("×")}</figcaption></figure>
                      <figure><img src={ex.after} alt="After resize" className="size-40 border border-border" /><figcaption className="text-xs">after (before normalization)</figcaption></figure>
                    </div>
                    {!!ex.augmented?.length && (
                      <figure className="mt-2">
                        <div className="flex gap-2">{ex.augmented.map((src, j) => <img key={j} src={src} alt={`Augmented variant ${j + 1}`} className="size-20 border border-border" />)}</div>
                        <figcaption className="text-xs">random training variants</figcaption>
                      </figure>
                    )}
                  </>
                ) : (
                  <dl className="mt-1 grid gap-1">
                    <dt className="text-xs text-muted-foreground">Raw</dt><dd className="break-words">{ex.raw}</dd>
                    <dt className="text-xs text-muted-foreground">Normalized</dt><dd className="break-words">{ex.normalized}</dd>
                    <dt className="text-xs text-muted-foreground">Tokens</dt><dd className="numeric text-xs break-words">{ex.tokens?.join(" | ")}</dd>
                    <dt className="text-xs text-muted-foreground">Heaviest terms</dt><dd className="numeric text-xs break-words">{ex.terms?.map(([t, w]) => `${t} ${w}`).join(" · ") || "no known term"}</dd>
                  </dl>
                )}
              </li>
            ))}
          </ul>
        </div>
      )}
      <div>
        <h3 className="font-semibold">Training class balance</h3>
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Class</TableHead><TableHead className="text-right">Rows</TableHead>
              {changed && <TableHead className="text-right">After resampling</TableHead>}
              {data.classes.weights && <TableHead className="text-right">Weight</TableHead>}
            </TableRow>
          </TableHeader>
          <TableBody>
            {classes.map((c) => (
              <TableRow key={c}>
                <TableCell>{c}</TableCell>
                <TableCell className="numeric text-right text-xs">{count(data.classes.before[c])}</TableCell>
                {changed && <TableCell className="numeric text-right text-xs">{count(data.classes.after[c])}</TableCell>}
                {data.classes.weights && <TableCell className="numeric text-right text-xs">{data.classes.weights[c] ?? "—"}</TableCell>}
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
    </section>
  );
}
