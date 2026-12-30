import { request } from "@/api/client";
import type { StepParam, StepSetting } from "@/features/analysis/api";

export type ParamValue = string | number | boolean;
export type ModelInfo = {
  key: string; name: string; version: string; modalities: string[]; tasks: string[]; representation: string;
  multilabel: "native" | "one_vs_rest"; weighting: string | null; probabilities: "yes" | "no" | "depends";
  constraints: string[]; params: StepParam[];
};
export type Registry = { models: ModelInfo[]; representations: Record<string, string> };
export type RunBody = {
  dataset_id: string; split_id: string; model_key: string; params: Record<string, ParamValue>; steps: StepSetting[];
  imbalance: string; seed: number; positive_class: string | null; representation: string | null; feature_scaling: string | null;
  row_limit: number; cross_validate: boolean;
  search: { kind: string; space: Record<string, ParamValue[]>; n_iter: number; metric: string } | null;
  experiment_name: string | null; parent_run_id: string | null;
  run_name?: string | null; notes?: string | null; objective?: string | null;
  training?: TrainingOptions | null;
};
export type TrainingOptions = {
  epochs: number; batch_size: number; optimizer: string; learning_rate: number; weight_decay: number; momentum: number;
  scheduler: string; early_stopping: boolean; patience: number; monitor: string; grad_clip: number;
  mixed_precision: boolean; device: string; deterministic: boolean;
};
export type Architecture = {
  key: string; name: string; modality: string; tasks: string[]; version: string; input_structure: string;
  losses: Record<string, string>; constraints: string[]; params: StepParam[];
};
export type DeepOptions = { architectures: Architecture[]; devices: { key: string; name: string }[] };
export type DeepSummary = {
  engine: "deep"; loss: string; outputs: number; device: string; parameters: number; trainable_parameters: number;
  steps_per_epoch: number; input: Record<string, number>; layers: { name: string; type: string; parameters: number }[];
  loss_weights?: number[] | null; label_mapping?: { index: number; name: string; external_id: number | null }[];
};
export type StepEvent = { kind: "step" | "phase"; phase: string; epoch: number; epochs: number; step?: number; steps?: number; loss?: number; lr?: number; elapsed?: number };
export type EpochEvent = { epoch: number; train_loss: number; val_loss: number | null; val_metrics: Record<string, number>; lr: number; elapsed: number; best: boolean };
export type Telemetry = { epochs: EpochEvent[]; steps: (StepEvent & { step: number; steps: number; loss: number })[]; current: StepEvent | null };
export type Check = {
  ok: boolean; problems: string[]; warnings: string[];
  summary: null | {
    model: string; modality: string; task: string; target: string; classes: number; parts: Record<"train" | "val" | "test", number>;
    engine?: "deep"; folds: number; candidates: number; fits: number; features: number | null; dense_bytes: number | null; cpu_count: number;
    imbalance: string; seed: number; params: Record<string, ParamValue>; representation?: string;
    columns?: { numeric: string[]; categorical: string[] };
  };
};
export type Metric = { name: string; value: number | null; na_reason: string | null };
export type Report = {
  samples: number; metrics: Metric[]; classes: string[]; confusion: number[][] | null; labels_without_positives?: number;
  per_class: { name: string; support: number; precision: number | null; recall: number | null; f1: number | null }[];
};
export type Headline = { rows: string; name: string; value: number };
export type RunRow = {
  id: string; number: number; experiment_id: string; experiment_name: string; model_key: string; model_name: string;
  state: string; seed: number; created_at: string; finished_at: string | null; headline: Headline[];
  name?: string | null; baseline?: boolean; imported?: boolean;
};
export type Run = RunRow & {
  engine: "deep" | "classical"; telemetry: Telemetry | null; files: string[]; started_at: string | null;
  task_id: string; progress: { stage: string; current: number | null; total: number | null; unit: string | null } | null;
  error: { detail: string; trace_id?: string } | null; logs: { at: string; message: string }[];
  dataset: { id: string; name: string }; split: { id: string; name: string } | null; parent_run_id: string | null;
  config: RunBody; summary: NonNullable<Check["summary"]>; warnings: string[]; environment: Record<string, ParamValue>;
  metrics: null | {
    train: Report; val?: Report;
    history?: EpochEvent[];
    training?: { best_epoch: number; epochs_run: number; stopped_early: boolean; seconds: number; mixed_precision: boolean; resumed_after_epoch?: number };
    timing?: Record<string, { samples: number; seconds: number; ms_per_sample: number }>;
    cross_validation?: { folds: number; summary: Record<string, { mean: number; std: number }> };
    search?: { kind: string; metric: string; compared_on: string; selected: number; candidates: { params: Record<string, ParamValue>; score: number | null; std: number | null }[] };
  };
  test: Report | null; test_evaluation_count: number; evaluating: { state: string; error: { detail: string } | null } | null;
  artifact: { sha256: string; size_bytes: number } | null;
  notes?: string | null; duration_seconds: number | null; provenance?: Provenance;
};
export type Provenance = {
  recorded_at_training: boolean;
  dataset: { id: string; name: string; modality: string; version: number; fingerprint: string | null };
  split: null | { name: string; strategy: string; seed: number | null; parts: Record<string, { rows: number; identity: string }> };
};
export type Experiment = {
  id: string; name: string; created_at: string; dataset: { id: string; name: string }; split: string | null;
  target: string | null; task_type: string | null; runs: number;
  objective?: string | null; intent?: { model_family: string; model_key: string; params: Record<string, ParamValue> } | null;
};

export const training = {
  registry: () => request<Registry>("/models"),
  check: (body: RunBody) => request<Check>("/runs/check", { method: "POST", body }),
  start: (body: RunBody) => request<{ run_id: string; task_id: string }>("/runs", { method: "POST", body }),
  run: (id: string) => request<Run>(`/runs/${id}`),
  evaluate: (id: string) => request<{ task_id: string }>(`/runs/${id}/evaluate`, { method: "POST", body: {} }),
  deepOptions: () => request<DeepOptions>("/deep/options"),
  deepRuns: () => request<RunRow[]>("/runs?engine=deep"),
  experiments: () => request<Experiment[]>("/experiments"),
  experiment: (id: string) => request<Experiment & { items: RunRow[] }>(`/experiments/${id}`),
  deleteExperiment: (id: string) => request<void>(`/experiments/${id}`, { method: "DELETE" }),
};

export const label = (name: string) => name.replaceAll("_", " ").replace("f1", "F1").replace("roc auc", "ROC AUC").replace("ovr", "one-vs-rest").replace("mcc", "MCC");
export const fixed = (value: number | null | undefined) => (value === null || value === undefined ? "—" : value.toFixed(4));
