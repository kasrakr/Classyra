import { labelled, RunLabelFields, type RunLabel } from "@/features/experiments/RunLabel";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState, type ReactNode } from "react";
import { Link, useNavigate, useSearchParams } from "react-router";
import type { DatasetDetail } from "@/api/client";
import { useDataset, useDatasets } from "@/api/queries";
import { Page } from "@/components/shell/Page";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { analysis, type Config, type Split, type StepParam, type StepSetting, type StepSpec } from "@/features/analysis/api";
import { Choice, Problem } from "@/features/analysis/shared";
import { count } from "@/lib/format";
import { training, type Check, type ParamValue, type Registry, type Run, type RunBody } from "./api";

export function StudioPage() {
  const [query, setQuery] = useSearchParams();
  const from = query.get("from");
  const previous = useQuery({ queryKey: ["runs", from], queryFn: () => training.run(from!), enabled: !!from });
  const datasets = useDatasets();
  const datasetId = previous.data?.config.dataset_id ?? query.get("dataset") ?? "";
  const dataset = useDataset(datasetId);
  const splits = useQuery({ queryKey: ["datasets", datasetId, "splits"], queryFn: () => analysis.splits(datasetId), enabled: !!datasetId });
  const registry = useQuery({ queryKey: ["models"], queryFn: training.registry, staleTime: Infinity });
  const modality = datasetId && dataset.data ? (dataset.data.source === "fashionpedia" ? "image" : dataset.data.modality) : null;
  const specs = useQuery({ queryKey: ["steps", modality], queryFn: () => analysis.steps(modality!), enabled: !!modality, staleTime: Infinity });
  const configs = useQuery({ queryKey: ["configs"], queryFn: analysis.configs });
  const items = datasets.data?.items ?? [];
  const ready = datasetId && dataset.data && splits.data && registry.data && specs.data && configs.data && (!from || previous.data);

  return (
    <Page title="Model Studio" crumbs={["Model Studio"]} lead="Set up one training run, review what it will do, then start it." actions={<Link className="underline" to={query.get("dataset") ? `/training/new?dataset=${query.get("dataset")}` : "/training/new"}>Train a neural network instead</Link>}>
      <Problem error={datasets.error ?? previous.error ?? (datasetId ? dataset.error : null) ?? splits.error ?? registry.error} />
      <div className="mb-5 max-w-md">
        <Choice
          id="dataset"
          label="Dataset"
          value={datasetId}
          onChange={(id) => setQuery({ dataset: id })}
          options={items.map((d) => ({ value: d.id, label: d.name }))}
        />
        {datasets.data && !items.length && <p className="mt-1">No dataset yet. <Link className="underline" to="/datasets/import">Import one first</Link>.</p>}
      </div>
      {datasetId && splits.data && !splits.data.length && (
        <p>Training needs a saved split, which also fixes the target. <Link className="underline" to={`/datasets/${datasetId}/split`}>Create a split</Link>.</p>
      )}
      {datasetId && !(splits.data && !splits.data.length) && !ready && !dataset.isError && <Skeleton className="h-64" />}
      {ready && splits.data.length > 0 && (
        <Workbench
          key={`${datasetId}:${from ?? ""}`}
          dataset={dataset.data}
          modality={modality!}
          splits={splits.data}
          registry={registry.data}
          specs={specs.data}
          configs={configs.data.filter((c) => c.modality === modality)}
          previous={previous.data}
        />
      )}
    </Page>
  );
}

export const defaultsOf = (model: { params: StepParam[] }) => Object.fromEntries(model.params.map((p) => [p.name, p.default as ParamValue]));
export const defaultSteps = (specs: StepSpec[]): StepSetting[] =>
  specs.map((s) => ({ id: s.id, enabled: s.enabled || s.required, params: Object.fromEntries(s.params.map((p) => [p.name, p.default])) }));

export const taskOf = (split: Split) => (split.summary.multilabel ? "multilabel" : split.summary.classes.length === 2 ? "binary" : "multiclass");

export function Section({ number, title, children }: { number: number; title: string; children: ReactNode }) {
  return (
    <section aria-labelledby={`step-${number}`} className="border-t border-input pt-3">
      <h2 id={`step-${number}`} className="mb-3 flex items-center gap-2 font-display text-lg font-semibold">
        <span aria-hidden className="numeric grid size-6 place-items-center border border-input text-[11px]">{number}</span>
        {title}
      </h2>
      {children}
    </section>
  );
}

function Workbench({ dataset, modality, splits, registry, specs, configs, previous }: {
  dataset: DatasetDetail; modality: string; splits: Split[]; registry: Registry; specs: StepSpec[]; configs: Config[]; previous?: Run;
}) {
  const navigate = useNavigate();
  const client = useQueryClient();
  const old = previous?.config;
  const [splitId, setSplitId] = useState(() => (splits.some((s) => s.id === old?.split_id) ? old!.split_id : splits[0].id));
  const [configId, setConfigId] = useState(old ? "previous" : "default");
  const [modelKey, setModelKey] = useState(old?.model_key ?? "logistic_regression");
  const [params, setParams] = useState<Record<string, ParamValue>>(() => old?.params ?? defaultsOf(registry.models.find((m) => m.key === "logistic_regression")!));
  const [form, setForm] = useState({
    imbalance: old?.imbalance ?? "none",
    seed: String(old?.seed ?? 42),
    representation: old?.representation ?? "hog_color",
    scaling: old?.feature_scaling ?? "standard",
    rowLimit: String(old?.row_limit ?? 0),
    cross: old?.cross_validate ?? false,
    searching: !!old?.search,
    kind: old?.search?.kind ?? "grid",
    iterations: String(old?.search?.n_iter ?? 10),
    metric: old?.search?.metric ?? "",
    space: Object.fromEntries(Object.entries(old?.search?.space ?? {}).map(([k, v]) => [k, v.join(", ")])) as Record<string, string>,
    positive: old?.positive_class ?? "",
    experiment: previous?.experiment_name ?? "",
  });
  const split = splits.find((s) => s.id === splitId)!;
  const task = taskOf(split);
  const model = registry.models.find((m) => m.key === modelKey)!;
  const steps = configId === "previous" ? old!.steps : (configs.find((c) => c.id === configId)?.steps ?? defaultSteps(specs));
  const multilabel = task === "multilabel";
  const metrics = multilabel ? ["f1_micro", "f1_macro"] : ["balanced_accuracy", "f1_macro", "accuracy"];
  const metric = metrics.includes(form.metric) ? form.metric : metrics[0];

  const space = Object.fromEntries(
    model.params.flatMap((p) => {
      const values = (form.space[p.name] ?? "").split(",").map((v) => v.trim()).filter(Boolean);
      return values.length ? [[p.name, values.map((v): ParamValue => (p.type === "number" ? Number(v) : v))]] : [];
    }),
  );
  const body: RunBody = {
    dataset_id: dataset.id,
    split_id: splitId,
    model_key: modelKey,
    params,
    // The imbalance choice of this run replaces the one in the preprocessing configuration.
    steps: steps.filter((s) => s.id !== "imbalance"),
    imbalance: form.imbalance,
    seed: Number(form.seed),
    positive_class: task === "binary" && form.positive ? form.positive : null,
    representation: modality === "image" ? form.representation : null,
    feature_scaling: modality === "image" ? form.scaling : null,
    row_limit: Number(form.rowLimit) || 0,
    cross_validate: form.cross && split.summary.folds.length > 0 && !form.searching,
    search: form.searching ? { kind: form.kind, space, n_iter: Number(form.iterations), metric } : null,
    experiment_name: form.experiment.trim() || null,
    parent_run_id: previous?.id ?? null,
  };
  const [runLabel, setRunLabel] = useState<RunLabel>({ name: "", notes: "" });
  const signature = JSON.stringify(body);
  const review = useMutation({ mutationFn: async (sent: RunBody) => ({ result: await training.check(sent), signature: JSON.stringify(sent) }) });
  const start = useMutation({
    mutationFn: () => training.start({ ...body, ...labelled(runLabel) }),
    onSuccess: ({ run_id }) => {
      void client.invalidateQueries({ queryKey: ["tasks"] });
      void client.invalidateQueries({ queryKey: ["experiments"] });
      navigate(`/runs/${run_id}`);
    },
  });
  // A review only counts for exactly what was reviewed.
  const reviewed = review.data?.signature === signature ? review.data.result : null;
  const set = (patch: Partial<typeof form>) => setForm({ ...form, ...patch });
  const invalid = Object.values(params).some((v) => typeof v === "number" && Number.isNaN(v)) || form.seed.trim() === "";

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-8 xl:grid-cols-[minmax(0,1fr)_22rem]">
      <div className="grid grid-cols-[minmax(0,1fr)] content-start gap-6">
        <Section number={1} title="Target">
          <div className="grid gap-3 sm:grid-cols-2">
            <Choice id="split" label="Split" value={splitId} onChange={setSplitId} options={splits.map((s) => ({ value: s.id, label: s.name }))} />
            {task === "binary" && (
              <Choice id="positive" label="Positive class" value={form.positive || split.summary.classes[1]} onChange={(positive) => set({ positive })} options={split.summary.classes.map((c) => ({ value: c, label: c }))} />
            )}
          </div>
          <p className="mt-2">
            <strong>{split.summary.field}</strong>: {task} classification, {split.summary.classes.length} classes.{" "}
            <span className="numeric text-xs">
              train {count(split.summary.parts.train.samples)} · validation {count(split.summary.parts.val.samples)} · test {count(split.summary.parts.test.samples)}
            </span>{" "}
            <Link className="underline" to={`/datasets/${dataset.id}/split`}>New split</Link>
          </p>
        </Section>

        <Section number={2} title="Preprocessing">
          <div className="max-w-md">
            <Choice
              id="config"
              label="Configuration"
              value={configId}
              onChange={setConfigId}
              options={[
                ...(old ? [{ value: "previous", label: `Same as run ${previous!.number}` }] : []),
                { value: "default", label: "Default settings" },
                ...configs.map((c) => ({ value: c.id, label: c.name })),
              ]}
            />
          </div>
          <p className="mt-2 text-muted-foreground">
            {specs.filter((s) => s.id !== "imbalance" && steps.find((x) => x.id === s.id)?.enabled !== false && (s.required || steps.find((x) => x.id === s.id)?.enabled)).map((s) => s.name).join(" → ")}.{" "}
            <Link className="underline" to={`/datasets/${dataset.id}/prepare`}>Edit and save configurations</Link>
          </p>
          {modality === "image" && (
            <div className="mt-3 grid gap-3 sm:grid-cols-2">
              <div>
                <Choice id="representation" label="What the model sees" value={form.representation} onChange={(representation) => set({ representation })} options={Object.entries(registry.representations).map(([value, label]) => ({ value, label }))} />
                <p className="mt-1 text-xs text-muted-foreground">These models learn from these numbers, not from the picture itself.</p>
              </div>
              <Choice id="scaling" label="Feature scaling" value={form.scaling} onChange={(scaling) => set({ scaling })} options={[{ value: "standard", label: "Standard" }, { value: "minmax", label: "Min-max" }, { value: "none", label: "None" }]} />
            </div>
          )}
        </Section>

        <Section number={3} title="Model">
          <div className="max-w-md">
            <Choice
              id="model"
              label="Classifier"
              value={modelKey}
              onChange={(key) => {
                setModelKey(key);
                setParams(defaultsOf(registry.models.find((m) => m.key === key)!));
                set({ space: {} });
              }}
              options={registry.models.map((m) => ({ value: m.key, label: m.name }))}
            />
          </div>
          <div className="mt-3 grid gap-x-4 gap-y-3 sm:grid-cols-2 lg:grid-cols-3">
            {model.params.map((p) => (
              <Parameter key={p.name} param={p} value={params[p.name]} onChange={(v) => setParams({ ...params, [p.name]: v })} />
            ))}
          </div>
        </Section>

        <Section number={4} title="Validation and imbalance">
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            <Choice
              id="imbalance"
              label="Class imbalance"
              value={form.imbalance}
              onChange={(imbalance) => set({ imbalance })}
              options={[
                { value: "none", label: "Leave as it is" },
                { value: "class_weight", label: "Weight classes", disabled: !model.weighting || (multilabel && model.weighting !== "class_weight") },
                { value: "oversample", label: "Oversample training rows", disabled: multilabel },
                { value: "undersample", label: "Undersample training rows", disabled: multilabel },
              ]}
            />
            <label className="font-medium">Random seed<Input type="number" min={0} value={form.seed} onChange={(e) => set({ seed: e.target.value })} /></label>
            <label className="font-medium">Training row limit (0 = all)<Input type="number" min={0} value={form.rowLimit} onChange={(e) => set({ rowLimit: e.target.value })} /></label>
          </div>
          <div className="mt-3 grid gap-2">
            <label className="flex items-center gap-2">
              <input type="checkbox" className="accent-(--signal)" checked={form.cross && !form.searching} disabled={!split.summary.folds.length || form.searching} onChange={(e) => set({ cross: e.target.checked })} />
              Cross-validate on the training part
              <span className="text-muted-foreground">{split.summary.folds.length ? `(${split.summary.folds.length} folds)` : "(this split has no folds)"}</span>
            </label>
            <label className="flex items-center gap-2">
              <input type="checkbox" className="accent-(--signal)" checked={form.searching} onChange={(e) => set({ searching: e.target.checked })} />
              Search parameter values
            </label>
          </div>
          {form.searching && (
            <fieldset className="mt-3 border border-border p-3">
              <legend className="px-1 font-semibold">Search</legend>
              <p className="mb-2 text-muted-foreground">
                List values separated by commas. Candidates are compared on {split.summary.folds.length ? "cross-validation folds" : "the validation part"}, never on test rows.
              </p>
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                <Choice id="kind" label="Method" value={form.kind} onChange={(kind) => set({ kind })} options={[{ value: "grid", label: "Every combination" }, { value: "random", label: "A random sample" }]} />
                <Choice id="metric" label="Ranked by" value={metric} onChange={(m) => set({ metric: m })} options={metrics.map((m) => ({ value: m, label: m.replaceAll("_", " ") }))} />
                {form.kind === "random" && <label className="font-medium">Candidates<Input type="number" min={1} max={60} value={form.iterations} onChange={(e) => set({ iterations: e.target.value })} /></label>}
                {model.params.filter((p) => p.type !== "boolean").map((p) => (
                  <label key={p.name} className="font-medium">
                    Values: {p.label}
                    <Input placeholder={p.type === "select" ? p.options!.map((o) => o.value).join(", ") : String(p.default)} value={form.space[p.name] ?? ""} onChange={(e) => set({ space: { ...form.space, [p.name]: e.target.value } })} />
                  </label>
                ))}
              </div>
            </fieldset>
          )}
          <label className="mt-3 block max-w-md font-medium">
            Experiment name (optional)
            <Input maxLength={200} placeholder={`${dataset.name} · ${split.summary.field}`} value={form.experiment} onChange={(e) => set({ experiment: e.target.value })} />
          </label>
          <RunLabelFields value={runLabel} onChange={setRunLabel} />
        </Section>
      </div>

      <aside aria-label="Compatibility and compute" className="content-start self-start border border-border bg-surface p-4 xl:sticky xl:top-4">
        <h2 className="font-display text-lg font-semibold">{model.name}</h2>
        <p className="text-muted-foreground">{model.representation}</p>
        <ul className="mt-2 flex flex-wrap gap-1.5">
          <li><Badge>{model.probabilities === "yes" ? "probabilities" : model.probabilities === "no" ? "no probabilities" : "probabilities depend on settings"}</Badge></li>
          {multilabel && <li><Badge>{model.multilabel === "native" ? "native multilabel" : "one model per label"}</Badge></li>}
          {!model.weighting && <li><Badge variant="warning">no class weights</Badge></li>}
        </ul>
        {model.constraints.length > 0 && <ul className="mt-2 list-disc pl-4 text-xs text-muted-foreground">{model.constraints.map((c) => <li key={c}>{c}</li>)}</ul>}
        <h3 className="mt-4 border-t border-border pt-3 font-semibold">5 · Review</h3>
        <Button className="mt-2" variant="outline" disabled={invalid || review.isPending} onClick={() => review.mutate(body)}>
          {review.isPending ? "Checking…" : "Review this run"}
        </Button>
        <Problem error={review.error ?? start.error} />
        <div aria-live="polite">
          {reviewed && <Reviewed check={reviewed} />}
          {review.data && !reviewed && <p className="mt-2 text-warning">Settings changed. Review again.</p>}
        </div>
        <Button className="mt-3 w-full" disabled={!reviewed?.ok || start.isPending} onClick={() => start.mutate()}>
          {start.isPending ? "Starting…" : "Start training"}
        </Button>
      </aside>
    </div>
  );
}

function Reviewed({ check }: { check: Check }) {
  const s = check.summary;
  return (
    <div className="mt-3 grid gap-2">
      {check.problems.map((p) => <p key={p} role="alert" className="border-l-2 border-danger pl-3 text-danger">{p}</p>)}
      {check.warnings.map((w) => <p key={w} className="border-l-2 border-warning pl-3">{w}</p>)}
      {s && check.ok && (
        <dl className="grid grid-cols-[max-content_minmax(0,1fr)] gap-x-4 gap-y-1">
          {(
            [
              ["Task", `${s.task}, ${s.classes} classes`],
              ["Training rows", count(s.parts.train)],
              ["Features", s.features === null ? "decided while fitting" : count(s.features)],
              ["Model fits", `${s.fits}${s.candidates > 1 ? ` (${s.candidates} candidates)` : ""}`],
              ["Dense size", s.dense_bytes === null ? "—" : s.dense_bytes < 1024 ** 2 ? "under 1 MB" : `about ${(s.dense_bytes / 1024 ** 2).toFixed(1)} MB at most`],
              ["Runs on", `CPU, ${s.cpu_count} cores available`],
              ["Test rows", "held out until you evaluate"],
            ] as const
          ).map(([term, value]) => (
            <div key={term} className="contents">
              <dt className="text-muted-foreground">{term}</dt>
              <dd className="numeric text-xs">{value}</dd>
            </div>
          ))}
        </dl>
      )}
    </div>
  );
}

export function Parameter({ param, value, onChange }: { param: StepParam; value: ParamValue; onChange: (v: ParamValue) => void }) {
  if (param.type === "select") return <Choice id={`p-${param.name}`} label={param.label} value={String(value)} onChange={onChange} options={param.options!} />;
  if (param.type === "boolean") {
    return (
      <label className="flex items-center gap-2 self-end py-1.5">
        <input type="checkbox" className="accent-(--signal)" checked={value === true} onChange={(e) => onChange(e.target.checked)} />
        {param.label}
      </label>
    );
  }
  return (
    <label className="font-medium">
      {param.label}
      <Input type="number" min={param.min} max={param.max} step={param.integer ? 1 : "any"} value={Number.isNaN(value) ? "" : String(value)} onChange={(e) => onChange(e.target.value === "" ? NaN : Number(e.target.value))} />
    </label>
  );
}
