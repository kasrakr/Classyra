import { API_BASE_URL, request } from "@/api/client";

export type LedgerRow = {
  id: string; number: number; name: string | null; notes: string | null; baseline: boolean; experiment_id: string; experiment_name: string;
  state: string; failure: string | null; task_type: string | null; target: string | null; modality: string; dataset_id: string; dataset: string;
  model_key: string; model_name: string; seed: number; parent_run_id: string | null; created_at: string; duration_seconds: number | null; metric: number | null;
};
export type Option = { value: string; label: string };
export type Ledger = { items: LedgerRow[]; total: number; all: number; options: Record<"state" | "task_type" | "modality" | "dataset_id" | "model_key", Option[]> };
export type ChartSpec = { id: string; title: string; kind: "bar" | "line"; labels: string[]; y_max: number | null; series: { name: string; values: (number | null)[] }[] };
export type Artifact = { id: string; kind: string; name: string; size_bytes: number; sha256: string; status: "ok" | "missing" | "changed"; created_at: string };
export type RerunPlan = { possible: boolean; blockers: string[]; changes: { item: string; then: unknown; now: unknown }[]; notes: string[]; statement: string;
  resume: { available: boolean; possible: boolean; reason: string | null };
};
export type ReportRow = {
  id: string; run_id: string; format: "html" | "pdf"; experiment_name: string; run_number: number; run_name: string | null; model_name: string;
  size_bytes: number; created_at: string; available: boolean;
};

export const records = {
  history: (query: string) => request<Ledger>(`/history?${query}`),
  updateRun: (id: string, body: { name?: string; notes?: string; baseline?: boolean }) => request<void>(`/runs/${id}`, { method: "PATCH", body }),
  updateExperiment: (id: string, body: { name?: string; objective?: string }) => request<void>(`/experiments/${id}`, { method: "PATCH", body }),
  charts: (id: string) => request<ChartSpec[]>(`/runs/${id}/charts`),
  artifacts: (id: string) => request<Artifact[]>(`/runs/${id}/artifacts`),
  artifactUrl: (run: string, artifact: string, inline = false) => `${API_BASE_URL}/runs/${run}/artifacts/${artifact}${inline ? "?inline=true" : ""}`,
  rerunPlan: (id: string) => request<RerunPlan>(`/runs/${id}/rerun`),
  rerun: (id: string, body: { name: string | null; accept_changes: boolean }) => request<{ run_id: string; task_id: string }>(`/runs/${id}/rerun`, { method: "POST", body }),
  resume: (id: string, body: { name: string | null; accept_changes: boolean }) => request<{ run_id: string; task_id: string }>(`/runs/${id}/resume`, { method: "POST", body }),
  exportUrl: (experiment: string) => `${API_BASE_URL}/experiments/${experiment}/export`,
  importExperiment: (archive: Blob) => request<{ experiment_id: string; name: string; runs: number }>("/experiments/import", { method: "POST", body: archive }),
  report: (id: string) => request<unknown>(`/runs/${id}/reports`, { method: "POST", body: { formats: ["html", "pdf"] } }),
  reports: () => request<ReportRow[]>("/reports"),
};

export const seconds = (value: number | null) =>
  value === null ? "—" : value < 60 ? `${value.toFixed(1)} s` : value < 3600 ? `${Math.floor(value / 60)} min ${Math.round(value % 60)} s` : `${(value / 3600).toFixed(1)} h`;
