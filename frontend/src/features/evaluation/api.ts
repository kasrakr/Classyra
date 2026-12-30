import { request } from "@/api/client";
import type { StepSetting } from "@/features/analysis/api";
import type { EpochEvent, Metric, Report, RunRow } from "@/features/training/api";

export type Part = "val" | "test";
export type ThresholdMode = "default" | "tuned" | "custom";
export type Context = {
  run_id: string; number: number; experiment_id: string; experiment_name: string; model_key: string; model_name: string; model_version: string;
  engine: "deep" | "classical"; dataset: { id: string; name: string; modality: string }; dataset_fingerprint: string; split_fingerprint: string;
  split: { name: string; strategy: string; ratios: number[] | null; seed: number | null; group_column: string | null } | null;
  target: string; task: "binary" | "multiclass" | "multilabel"; preprocessing: StepSetting[]; params: Record<string, unknown>;
  options: Record<string, unknown>; seed: number; finished_at: string | null; test_evaluation_count: number;
};
export type TestSet = { rows: number; identity: string; scored: boolean };
export type Curve = { name: string; x: number[]; y: number[]; area: number; baseline?: number };
export type Calibration = { bins: { mean_probability: number; observed: number; count: number }[]; ece: number; of: string };
export type ClassScore = Report["per_class"][number] & { predicted?: number; roc_auc?: number | null; average_precision?: number | null };
export type FullReport = Omit<Report, "per_class"> & { per_class: ClassScore[]; calibration?: Calibration | null };
export type Evaluation = {
  context: Context; part: Part; classes: string[]; positive: string | null;
  parts: { val: boolean; test: boolean; test_rows: number };
  history: EpochEvent[] | null;
  importance: null | { metric: string; baseline: number; rows: number; repeats: number; items: { name: string; mean: number; std: number }[] };
  learning_curve: null | { metric: string; points: { rows: number; train: number | null; val: number | null; reason: string | null }[] };
  report: FullReport | null; samples: boolean; reason: string | null;
  thresholds: null | { mode: ThresholdMode; available: boolean; values: number[] | null; source: string; notes: string[] };
  curves: null | { roc: Curve[]; pr: Curve[]; reason: string | null; note: string | null };
  distribution: null | { classes: string[]; true: number[]; predicted: number[]; scores: null | { title: string; edges: number[]; groups: { name: string; counts: number[] }[] } };
  sweep: null | { thresholds: number[]; precision: (number | null)[]; recall: (number | null)[]; f1: (number | null)[] };
  test_set: TestSet | null;
};
export type ErrorItem = {
  sample_id: number; truth: string[]; predicted: string[]; correct: boolean;
  scores: { label: string; score: number }[] | null; input: { text?: string; values?: Record<string, string> } | null;
};
export type Errors = { items: ErrorItem[]; total: number; rows: number; wrong: number; probabilities: boolean; confidence: string | null };
export type Comparison = {
  part: Part; comparable: boolean; mismatches: string[]; preprocessing_differs: string[];
  baseline_run_id?: string | null; cautions?: string[];
  runs: (Context & { classes: string[]; positive: string | null; test_set: TestSet; metrics: Metric[] | null; deltas?: Record<string, number> | null; differs_from_baseline?: string[] })[];
};
export type Choice = { part: Part; thresholds: ThresholdMode; threshold: number };

const query = (c: Choice) => `part=${c.part}&thresholds=${c.thresholds}${c.thresholds === "custom" ? `&threshold=${c.threshold}` : ""}`;

export const evaluation = {
  view: (run: string, c: Choice) => request<Evaluation>(`/runs/${run}/evaluation?${query(c)}`),
  errors: (run: string, c: Choice, filter: { show: string; order: string; offset: number; truth: string | null; predicted: string | null }) => {
    const extra = new URLSearchParams({ show: filter.show, order: filter.order, offset: String(filter.offset), limit: "20" });
    if (filter.truth) extra.set("true_class", filter.truth);
    if (filter.predicted) extra.set("predicted_class", filter.predicted);
    return request<Errors>(`/runs/${run}/errors?${query(c)}&${extra}`);
  },
  analyse: (run: string, what: "predictions" | "importance" | "learning_curve") => request<{ task_id: string }>(`/runs/${run}/analyses`, { method: "POST", body: { what } }),
  compare: (run_ids: string[], part: Part, baseline_run_id: string | null = null) => request<Comparison>("/comparisons", { method: "POST", body: { run_ids, part, baseline_run_id } }),
  runs: () => request<RunRow[]>("/runs"),
};

/** Metrics where a smaller number is the better one. */
export const LOWER_IS_BETTER = ["log_loss", "brier_score", "expected_calibration_error", "hamming_loss"];
