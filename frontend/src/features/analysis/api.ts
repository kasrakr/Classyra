import { request } from "@/api/client";

export type Param = { name: string; label: string; default: number; min: number; max: number; integer: boolean };
export type Distribution = { key: string; name: string; discrete: boolean; note: string; params: Param[] };
export type Moments = { mean: number | null; variance: number | null; std: number | null };
export type Curve = {
  key: string; name: string; discrete: boolean; params: Record<string, number>; note: string;
  x: number[]; density: (number | null)[]; cdf: number[]; moments: Moments; notes: string[];
};
export type Histogram = { x: number[]; y: number[]; width: number; discrete?: boolean };
export type Sampled = { size: number; seed: number; mean: number; std: number | null; min: number; max: number; histogram: Histogram; preview: number[] };
export type Variable = { name: string; kind: "numeric" | "categorical" };
export type Description = {
  kind: "numeric" | "categorical"; count: number; missing: number; unique: number;
  frequencies?: { value: string; count: number }[]; other?: number;
  mean?: number; std?: number | null; min?: number; max?: number; skewness?: number | null; kurtosis?: number | null;
  quantiles?: { q: number; value: number }[]; histogram?: Histogram; notes?: string[];
  kde?: { available: boolean; reason?: string; note?: string; x?: number[]; y?: number[] };
  fits?: { key: string; name: string; unsuitable: string | null }[];
};
export type Fit = {
  key: string; name: string; params: Record<string, number>; method: string; log_likelihood: number | null; aic: number | null;
  n: number; discrete: boolean; curve: Curve;
  qq: { available: boolean; reason?: string; theoretical?: number[]; sample?: number[]; line?: number[] };
};
export type GofResult = {
  test: string; name: string; status: "ok" | "not_applicable"; statistic: number | null; p_value: number | null;
  method: string | null; notes: string[]; reason: string | null;
  bins: { label: string; observed: number; expected: number }[] | null;
};
export type Gof = { distribution: string; n: number; estimated: boolean; caveat: string; results: GofResult[] };

export type Part = "train" | "val" | "test";
export type Split = {
  id: string; name: string; fingerprint: string; created_at: string;
  config: { strategy: string; ratios: number[]; seed: number; folds: number; group_column: string | null };
  summary: {
    total: number; field: string; multilabel: boolean; grouped_by: string | null; classes: string[];
    parts: Record<Part, { samples: number; groups: number; labels: number[] }>;
    folds: number[]; warnings: string[]; groups_divided: number;
  };
};

export type StepParam = {
  name: string; label: string; type: "select" | "number" | "boolean" | "columns"; default: unknown;
  options?: { value: string; label: string }[]; min?: number; max?: number; integer?: boolean;
};
export type StepSpec = { id: string; name: string; help: string; params: StepParam[]; enabled: boolean; required: boolean; learns: boolean };
export type StepSetting = { id: string; enabled: boolean; params: Record<string, unknown> };
export type Config = { id: string; name: string; modality: string; steps: StepSetting[]; updated_at: string };
export type Table2D = { columns: string[]; rows: (string | null)[][] };
export type Preview = {
  summaries: Record<string, string>; notes: Record<string, string[]>; features_in: number | null; features_out: number;
  fitted_on: { part: string; samples: number }; parts: Record<Part, number>;
  classes: { before: Record<string, number>; after: Record<string, number>; weights: Record<string, number> | null };
  before?: Table2D; after?: Table2D;
  vocabulary?: string[];
  normalization?: { method: string; mean: number[]; std: number[] };
  transforms?: { training: string[]; evaluation: string[] };
  examples?: {
    label: string; raw?: string; normalized?: string; tokens?: string[]; terms?: [string, number][];
    before?: string; after?: string; augmented?: string[]; original_size?: number[];
  }[];
};

const post = <T,>(path: string, body: unknown) => request<T>(path, { method: "POST", body });
type Rows = { variable: string; split_id: string | null; part: Part };

export const analysis = {
  distributions: () => request<Distribution[]>("/analysis/distributions"),
  curves: (items: { key: string; params: Record<string, number> }[]) => post<{ curves: Curve[] }>("/analysis/distributions/curves", { items }),
  interval: (key: string, params: Record<string, number>, low: number | null, high: number | null) =>
    post<{ probability: number }>("/analysis/distributions/interval", { key, params, low, high }),
  sample: (key: string, params: Record<string, number>, size: number, seed: number) =>
    post<Sampled>("/analysis/distributions/sample", { key, params, size, seed }),
  variables: (id: string) => request<Variable[]>(`/datasets/${id}/variables`),
  describe: (id: string, rows: Rows) => post<Description>(`/datasets/${id}/statistics`, rows),
  fit: (id: string, rows: Rows, key: string, trials: number | null) => post<Fit>(`/datasets/${id}/fit`, { ...rows, key, trials }),
  gof: (id: string, rows: Rows, key: string, trials: number | null, params: Record<string, number> | null) =>
    post<Gof>(`/datasets/${id}/gof`, { ...rows, key, trials, params }),
  splits: (id: string) => request<Split[]>(`/datasets/${id}/splits`),
  createSplit: (id: string, body: unknown) => post<Split>(`/datasets/${id}/splits`, body),
  deleteSplit: (id: string) => request<void>(`/splits/${id}`, { method: "DELETE" }),
  steps: (modality: string) => request<StepSpec[]>(`/preprocessing/steps/${modality}`),
  configs: () => request<Config[]>("/preprocessing/configs"),
  saveConfig: (name: string, modality: string, steps: StepSetting[]) =>
    request<Config>("/preprocessing/configs", { method: "PUT", body: { name, modality, steps } }),
  deleteConfig: (id: string) => request<void>(`/preprocessing/configs/${id}`, { method: "DELETE" }),
  preview: (id: string, split_id: string, steps: StepSetting[], offset: number) =>
    post<Preview>(`/datasets/${id}/preprocessing/preview`, { split_id, steps, offset }),
};
