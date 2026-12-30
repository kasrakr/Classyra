import { labelled, RunLabelFields, type RunLabel } from "@/features/experiments/RunLabel";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router";
import type { DatasetDetail } from "@/api/client";
import { useDataset, useDatasets } from "@/api/queries";
import { Page } from "@/components/shell/Page";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { analysis, type Config, type Split, type StepSetting, type StepSpec } from "@/features/analysis/api";
import { Choice, Problem } from "@/features/analysis/shared";
import { training, type Check, type DeepOptions, type DeepSummary, type ParamValue, type Run, type RunBody, type TrainingOptions } from "@/features/training/api";
import { defaultsOf, defaultSteps, Parameter, Section, taskOf } from "@/features/training/StudioPage";
import { count } from "@/lib/format";

export function DeepSetupPage() {
  const [query, setQuery] = useSearchParams();
  const from = query.get("from");
  const previous = useQuery({ queryKey: ["runs", from], queryFn: () => training.run(from!), enabled: !!from });
  const datasets = useDatasets();
  const datasetId = previous.data?.config.dataset_id ?? query.get("dataset") ?? "";
  const dataset = useDataset(datasetId);
  const splits = useQuery({ queryKey: ["datasets", datasetId, "splits"], queryFn: () => analysis.splits(datasetId), enabled: !!datasetId });
  const options = useQuery({ queryKey: ["deep-options"], queryFn: training.deepOptions, staleTime: Infinity });
  const modality = datasetId && dataset.data ? (dataset.data.source === "fashionpedia" ? "image" : dataset.data.modality) : null;
  const specs = useQuery({ queryKey: ["steps", modality], queryFn: () => analysis.steps(modality!), enabled: !!modality, staleTime: Infinity });
  const configs = useQuery({ queryKey: ["configs"], queryFn: analysis.configs });
  const items = datasets.data?.items ?? [];
  const ready = datasetId && dataset.data && splits.data && options.data && specs.data && configs.data && (!from || previous.data);

  return (
    <Page title="Neural network setup" crumbs={["Training", "New run"]} lead="Choose the data and network, review what will be built, then start."
      actions={<Link className="underline" to={datasetId ? `/studio?dataset=${datasetId}` : "/studio"}>Use a classical model instead</Link>}>
      <Problem error={datasets.error ?? previous.error ?? (datasetId ? dataset.error : null) ?? splits.error ?? options.error} />
      <div className="mb-5 max-w-md">
        <Choice id="dataset" label="Dataset" value={datasetId} onChange={(id) => setQuery({ dataset: id })} options={items.map((d) => ({ value: d.id, label: d.name }))} />
        {datasets.data && !items.length && <p className="mt-1">No dataset yet. <Link className="underline" to="/datasets/import">Import one first</Link>.</p>}
      </div>
      {datasetId && splits.data && !splits.data.length && (
        <p>Training needs a saved split, which also fixes the target. <Link className="underline" to={`/datasets/${datasetId}/split`}>Create a split</Link>.</p>
      )}
      {datasetId && !(splits.data && !splits.data.length) && !ready && !dataset.isError && <Skeleton className="h-64" />}
      {ready && splits.data.length > 0 && (
        <Setup key={`${datasetId}:${from ?? ""}`} dataset={dataset.data} modality={modality!} splits={splits.data} options={options.data}
          specs={specs.data} configs={configs.data.filter((c) => c.modality === modality)} previous={previous.data} />
      )}
    </Page>
  );
}

const DEFAULTS: TrainingOptions = {
  epochs: 10, batch_size: 32, optimizer: "adamw", learning_rate: 0.001, weight_decay: 0.01, momentum: 0.9, scheduler: "none",
  early_stopping: true, patience: 5, monitor: "val_loss", grad_clip: 0, mixed_precision: false, device: "auto", deterministic: true,
};
type NumberKey = "epochs" | "batch_size" | "learning_rate" | "weight_decay" | "momentum" | "patience" | "grad_clip";

function Setup({ dataset, modality, splits, options, specs, configs, previous }: {
  dataset: DatasetDetail; modality: string; splits: Split[]; options: DeepOptions; specs: StepSpec[]; configs: Config[]; previous?: Run;
}) {
  const navigate = useNavigate();
  const client = useQueryClient();
  const old = previous?.config;
  const architectures = options.architectures.filter((a) => a.modality === modality);
  const [splitId, setSplitId] = useState(() => (splits.some((s) => s.id === old?.split_id) ? old!.split_id : splits[0].id));
  const [configId, setConfigId] = useState(old ? "previous" : "default");
  const [modelKey, setModelKey] = useState(old?.model_key ?? architectures[0].key);
  const [params, setParams] = useState<Record<string, ParamValue>>(() => old?.params ?? defaultsOf(architectures[0]));
  const split = splits.find((s) => s.id === splitId)!;
  const task = taskOf(split);
  const hasValidation = split.summary.parts.val.samples > 0;
  // A GPU is preselected when there is one; "auto" keeps machines without one working.
  const [t, setT] = useState<TrainingOptions>(() => ({
    ...DEFAULTS, device: options.devices.some((d) => d.key === "cuda") ? "cuda" : "auto", ...old?.training,
  }));
  // Number fields keep what was typed, so that "0." can be typed on the way to "0.01".
  const [typed, setTyped] = useState<Partial<Record<NumberKey, string>>>({});
  const [form, setForm] = useState({
    imbalance: old?.imbalance ?? "none", seed: String(old?.seed ?? 42), rowLimit: String(old?.row_limit ?? 0),
    size: "", augment: null as boolean | null, positive: old?.positive_class ?? "", experiment: previous?.experiment_name ?? "",
  });
  const set = (patch: Partial<typeof form>) => setForm({ ...form, ...patch });
  const model = architectures.find((a) => a.key === modelKey)!;
  const base = configId === "previous" ? old!.steps : (configs.find((c) => c.id === configId)?.steps ?? defaultSteps(specs));
  const stepOf = (id: string) => base.find((s) => s.id === id);
  const baseSize = configId === "default" ? 128 : Number(stepOf("resize")?.params?.size ?? 224);
  const augment = form.augment ?? !!stepOf("augment")?.enabled;
  const steps: StepSetting[] = base
    .filter((s) => s.id !== "imbalance")
    .map((s) => {
      if (modality !== "image") return s;
      if (s.id === "resize") return { ...s, params: { ...s.params, size: Number(form.size) || baseSize } };
      if (s.id === "augment") return { ...s, enabled: augment };
      return s;
    });
  const multilabel = task === "multilabel";
  const monitors = multilabel ? ["val_loss", "f1_micro", "f1_macro", "mean_average_precision"] : ["val_loss", "balanced_accuracy", "f1_macro", "accuracy"];
  const training_: TrainingOptions = {
    ...t,
    early_stopping: t.early_stopping && hasValidation,
    monitor: monitors.includes(t.monitor) ? t.monitor : "val_loss",
  };
  const body: RunBody = {
    dataset_id: dataset.id, split_id: splitId, model_key: modelKey, params, steps, imbalance: form.imbalance, seed: Number(form.seed),
    positive_class: task === "binary" && form.positive ? form.positive : null, representation: null, feature_scaling: null,
    row_limit: Number(form.rowLimit) || 0, cross_validate: false, search: null, experiment_name: form.experiment.trim() || null,
    parent_run_id: previous?.id ?? null, training: training_,
  };
  const [runLabel, setRunLabel] = useState<RunLabel>({ name: "", notes: "" });
  const signature = JSON.stringify(body);
  const review = useMutation({ mutationFn: async (sent: RunBody) => ({ result: await training.check(sent), signature: JSON.stringify(sent) }) });
  const start = useMutation({
    mutationFn: () => training.start({ ...body, ...labelled(runLabel) }),
    onSuccess: ({ run_id }) => {
      void client.invalidateQueries({ queryKey: ["tasks"] });
      void client.invalidateQueries({ queryKey: ["experiments"] });
      void client.invalidateQueries({ queryKey: ["runs"] });
      navigate(`/training?run=${run_id}`);
    },
  });
  const reviewed = review.data?.signature === signature ? review.data.result : null;
  const invalid = [...Object.values(params), ...Object.values(training_)].some((v) => typeof v === "number" && Number.isNaN(v)) || form.seed.trim() === "";

  const numeric = (key: NumberKey, text: string) => (
    <label className="font-medium">
      {text}
      <Input type="number" step="any" min={0} value={typed[key] ?? String(t[key])}
        onChange={(e) => {
          setTyped({ ...typed, [key]: e.target.value });
          setT({ ...t, [key]: e.target.value === "" ? NaN : Number(e.target.value) });
        }} />
    </label>
  );
  const check = (checked: boolean, onChange: (v: boolean) => void, text: string, disabled = false) => (
    <label className="flex items-center gap-2">
      <input type="checkbox" className="accent-(--signal)" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      {text}
    </label>
  );

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-8 xl:grid-cols-[minmax(0,1fr)_22rem]">
      <div className="grid grid-cols-[minmax(0,1fr)] content-start gap-6">
        <Section number={1} title="Data">
          <div className="grid gap-3 sm:grid-cols-2">
            <Choice id="split" label="Split" value={splitId} onChange={setSplitId} options={splits.map((s) => ({ value: s.id, label: s.name }))} />
            <Choice id="config" label="Preprocessing" value={configId} onChange={setConfigId}
              options={[...(old ? [{ value: "previous", label: `Same as run ${previous!.number}` }] : []), { value: "default", label: "Default settings" }, ...configs.map((c) => ({ value: c.id, label: c.name }))]} />
            {task === "binary" && (
              <Choice id="positive" label="Positive class" value={form.positive || split.summary.classes[1]} onChange={(positive) => set({ positive })} options={split.summary.classes.map((c) => ({ value: c, label: c }))} />
            )}
          </div>
          <p className="mt-2">
            <strong>{split.summary.field}</strong>: {task} classification, {split.summary.classes.length} classes.{" "}
            <span className="numeric text-xs">train {count(split.summary.parts.train.samples)} · validation {count(split.summary.parts.val.samples)} · test {count(split.summary.parts.test.samples)}</span>
          </p>
          {modality === "image" && (
            <div className="mt-3 grid items-end gap-3 sm:grid-cols-2">
              <label className="font-medium">Image side in pixels<Input type="number" min={16} max={1024} placeholder={String(baseSize)} value={form.size} onChange={(e) => set({ size: e.target.value })} /></label>
              {check(augment, (v) => set({ augment: v }), "Augment training images")}
            </div>
          )}
          {modality === "text" && <p className="mt-2 text-muted-foreground">Networks read word sequences. The vocabulary settings of the preprocessing apply; TF-IDF weighting does not.</p>}
        </Section>

        <Section number={2} title="Network">
          <div className="max-w-md">
            <Choice id="model" label="Architecture" value={modelKey}
              onChange={(key) => { setModelKey(key); setParams(defaultsOf(architectures.find((a) => a.key === key)!)); }}
              options={architectures.map((a) => ({ value: a.key, label: a.name }))} />
          </div>
          <div className="mt-3 grid gap-x-4 gap-y-3 sm:grid-cols-2 lg:grid-cols-3">
            {model.params.map((p) => <Parameter key={p.name} param={p} value={params[p.name]} onChange={(v) => setParams({ ...params, [p.name]: v })} />)}
          </div>
        </Section>

        <Section number={3} title="Optimization">
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {numeric("epochs", "Epochs")}
            {numeric("batch_size", "Batch size")}
            <Choice id="optimizer" label="Optimizer" value={t.optimizer} onChange={(optimizer) => setT({ ...t, optimizer })} options={[{ value: "adamw", label: "AdamW" }, { value: "adam", label: "Adam" }, { value: "sgd", label: "SGD with momentum" }]} />
            {numeric("learning_rate", "Learning rate")}
            {numeric("weight_decay", "Weight decay")}
            {t.optimizer === "sgd" && numeric("momentum", "Momentum")}
            <Choice id="scheduler" label="Learning-rate schedule" value={t.scheduler} onChange={(scheduler) => setT({ ...t, scheduler })} options={[{ value: "none", label: "Constant" }, { value: "cosine", label: "Cosine decay" }, { value: "step", label: "Step down twice" }, { value: "plateau", label: "Halve on plateau" }]} />
            {numeric("grad_clip", "Gradient clipping (0 = off)")}
            <Choice id="imbalance" label="Class imbalance" value={form.imbalance} onChange={(imbalance) => set({ imbalance })}
              options={[{ value: "none", label: "Leave as it is" }, { value: "class_weight", label: "Weight the loss" }, { value: "oversample", label: "Oversample training rows", disabled: multilabel }, { value: "undersample", label: "Undersample training rows", disabled: multilabel }]} />
          </div>
        </Section>

        <Section number={4} title="Stopping, device and reproducibility">
          <div className="grid gap-2">{check(training_.early_stopping, (early_stopping) => setT({ ...t, early_stopping }), hasValidation ? "Stop early when validation stops improving" : "Early stopping needs a validation part", !hasValidation)}</div>
          <div className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {hasValidation && <Choice id="monitor" label="Best model is judged by" value={training_.monitor} onChange={(monitor) => setT({ ...t, monitor })} options={monitors.map((m) => ({ value: m, label: m === "val_loss" ? "validation loss" : `validation ${m.replaceAll("_", " ")}` }))} />}
            {training_.early_stopping && numeric("patience", "Patience in epochs")}
            <Choice id="device" label="Device" value={t.device} onChange={(device) => setT({ ...t, device })} options={[{ value: "auto", label: `Automatic (${options.devices.at(-1)!.name})` }, ...options.devices.map((d) => ({ value: d.key, label: d.name }))]} />
            <label className="font-medium">Random seed<Input type="number" min={0} value={form.seed} onChange={(e) => set({ seed: e.target.value })} /></label>
            <label className="font-medium">Training row limit (0 = all)<Input type="number" min={0} value={form.rowLimit} onChange={(e) => set({ rowLimit: e.target.value })} /></label>
          </div>
          <div className="mt-3 grid gap-2">
            {check(t.deterministic, (deterministic) => setT({ ...t, deterministic }), "Ask PyTorch for deterministic algorithms")}
            {options.devices.some((d) => d.key === "cuda") && check(t.mixed_precision, (mixed_precision) => setT({ ...t, mixed_precision }), "Mixed precision (GPU)")}
          </div>
          <label className="mt-3 block max-w-md font-medium">
            Experiment name (optional)
            <Input maxLength={200} placeholder={`${dataset.name} · ${split.summary.field}`} value={form.experiment} onChange={(e) => set({ experiment: e.target.value })} />
          </label>
          <RunLabelFields value={runLabel} onChange={setRunLabel} />
        </Section>
      </div>

      <aside aria-label="Model and compute" className="content-start self-start border border-border bg-surface p-4 xl:sticky xl:top-4">
        <h2 className="font-display text-lg font-semibold">{model.name}</h2>
        <p className="text-muted-foreground">{model.input_structure}. Loss: {model.losses[task]}.</p>
        {model.constraints.length > 0 && <ul className="mt-2 list-disc pl-4 text-xs text-muted-foreground">{model.constraints.map((c) => <li key={c}>{c}</li>)}</ul>}
        <h3 className="mt-4 border-t border-border pt-3 font-semibold">5 · Review</h3>
        <Button className="mt-2" variant="outline" disabled={invalid || review.isPending} onClick={() => review.mutate(body)}>{review.isPending ? "Building…" : "Review this run"}</Button>
        <Problem error={review.error ?? start.error} />
        <div aria-live="polite">
          {reviewed && <Reviewed check={reviewed} />}
          {review.data && !reviewed && <p className="mt-2 text-warning">Settings changed. Review again.</p>}
        </div>
        <Button className="mt-3 w-full" disabled={!reviewed?.ok || start.isPending} onClick={() => start.mutate()}>{start.isPending ? "Starting…" : "Start training"}</Button>
      </aside>
    </div>
  );
}

function Reviewed({ check }: { check: Check }) {
  const s = check.summary as (Check["summary"] & DeepSummary) | null;
  return (
    <div className="mt-3 grid gap-2">
      {check.problems.map((p) => <p key={p} role="alert" className="border-l-2 border-danger pl-3 text-danger">{p}</p>)}
      {check.warnings.map((w) => <p key={w} className="border-l-2 border-warning pl-3">{w}</p>)}
      {s && check.ok && (
        <dl className="grid grid-cols-[max-content_minmax(0,1fr)] gap-x-4 gap-y-1">
          {([
            ["Task", `${s.task}, ${s.classes} classes`],
            ["Training rows", count(s.parts.train)],
            ["Parameters", count(s.parameters)],
            ["Outputs", String(s.outputs)],
            ["Steps per epoch", count(s.steps_per_epoch)],
            ["Runs on", s.device === "cpu" ? `CPU, ${s.cpu_count} cores available` : "GPU (CUDA)"],
            ["Test rows", "held out until you evaluate"],
          ] as const).map(([term, value]) => (
            <div key={term} className="contents"><dt className="text-muted-foreground">{term}</dt><dd className="numeric text-xs">{value}</dd></div>
          ))}
        </dl>
      )}
    </div>
  );
}
