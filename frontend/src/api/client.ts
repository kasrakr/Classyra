import type { components } from "./types.gen";

type Schemas = components["schemas"];
export type Health = Schemas["Health"];
export type SettingsView = Schemas["SettingsView"];
export type LibrarySummary = Schemas["LibrarySummary"];
export type Task = Schemas["Task"];
export type Queue = Schemas["Queue"];
export type Priority = Task["priority"];
export type TaskState = Schemas["TaskState"];
export type TaskPage = Schemas["Page_Task_"];
export type TestTaskCreate = Partial<Schemas["TestTaskCreate"]>;
type Problem = Schemas["Problem"];
export type Modality = Schemas["ImportSession"]["modality"];
export type ImportSession = Schemas["ImportSession"];
export type ImportDetail = Schemas["ImportDetail"];
export type ImportReport = Schemas["ImportReport"];
export type ImportConfig = Required<Schemas["ImportConfig"]>;
export type PreviewResult = Schemas["PreviewResult"];
export type DatasetSummary = Schemas["DatasetSummary"];
export type DatasetDetail = Schemas["DatasetDetail"];
export type LabelField = Schemas["LabelField"];
export type SampleRow = Schemas["SampleRow"];
export type SampleDetail = Schemas["SampleDetail"];
export type FashionpediaStatus = Schemas["FashionpediaStatus"];
export type SyntheticRequest = Schemas["SyntheticRequest"];

/** The only place the local API address is configured. */
export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000/api/v1").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
  ) {
    super(message);
  }
}

export async function request<T>(path: string, init: { method?: "GET" | "POST" | "PUT" | "PATCH" | "DELETE"; body?: unknown; signal?: AbortSignal } = {}): Promise<T> {
  const headers: Record<string, string> = {};
  if (init.method && init.method !== "GET") headers["X-Classyra-Client"] = "web";
  const file = init.body instanceof Blob; // a file is sent as it is
  if (init.body !== undefined) headers["Content-Type"] = file ? "application/zip" : "application/json";
  let response: Response;
  try {
    response = await fetch(API_BASE_URL + path, {
      method: init.method ?? "GET",
      headers,
      body: init.body === undefined ? undefined : file ? (init.body as Blob) : JSON.stringify(init.body),
      signal: init.signal,
    });
  } catch (error) {
    if (init.signal?.aborted) throw error;
    throw new ApiError(0, "unreachable", "The local backend did not answer.");
  }
  if (!response.ok) {
    const problem = (await response.json().catch(() => null)) as Problem | null;
    throw new ApiError(response.status, problem?.code ?? "http_error", problem?.detail ?? response.statusText);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

export const api = {
  health: (signal?: AbortSignal) => request<Health>("/health", { signal }),
  settings: (signal?: AbortSignal) => request<SettingsView>("/settings", { signal }),
  summary: (signal?: AbortSignal) => request<LibrarySummary>("/library/summary", { signal }),
  tasks: (state: "active" | "all", limit: number, signal?: AbortSignal) =>
    request<TaskPage>(`/tasks?state=${state}&limit=${limit}`, { signal }),
  task: (id: string, signal?: AbortSignal) => request<Task>(`/tasks/${id}`, { signal }),
  createTestTask: (body: TestTaskCreate) => request<Schemas["TaskRef"]>("/tasks/test", { method: "POST", body }),
  queue: (signal?: AbortSignal) => request<Queue>("/tasks/queue", { signal }),
  setPriority: (id: string, priority: Priority) => request<Task>(`/tasks/${id}/priority`, { method: "PUT", body: { priority } }),
  cancelTask: (id: string) => request<Task>(`/tasks/${id}/cancel`, { method: "POST" }),
  imports: (signal?: AbortSignal) => request<ImportSession[]>("/imports", { signal }),
  createImport: (modality: Modality, files: { name: string; size_bytes: number }[]) =>
    request<ImportSession>("/imports", { method: "POST", body: { modality, files } }),
  importDetail: (id: string, signal?: AbortSignal) => request<ImportDetail>(`/imports/${id}`, { signal }),
  inspectImport: (id: string, sheet: string | null) =>
    request<Schemas["TaskRef"]>(`/imports/${id}/inspect`, { method: "POST", body: { sheet } }),
  previewImport: (id: string, config: ImportConfig, signal?: AbortSignal) =>
    request<PreviewResult>(`/imports/${id}/preview`, { method: "POST", body: { config }, signal }),
  registerImport: (id: string, name: string, description: string, config: ImportConfig) =>
    request<Schemas["TaskRef"]>(`/imports/${id}/register`, { method: "POST", body: { name, description, config } }),
  discardImport: (id: string) => request<void>(`/imports/${id}`, { method: "DELETE" }),
  importImageUrl: (id: string, index: number) => `${API_BASE_URL}/imports/${id}/images/${index}`,
  datasets: (signal?: AbortSignal) => request<Schemas["Page_DatasetSummary_"]>("/datasets?limit=200", { signal }),
  dataset: (id: string, signal?: AbortSignal) => request<DatasetDetail>(`/datasets/${id}`, { signal }),
  renameDataset: (id: string, name: string, description: string) =>
    request<DatasetDetail>(`/datasets/${id}`, { method: "PATCH", body: { name, description } }),
  removeDataset: (id: string, confirm: string, what: "record" | "files") =>
    request<void>(`/datasets/${id}${what === "files" ? "/files" : ""}?confirm=${encodeURIComponent(confirm)}`, { method: "DELETE" }),
  samples: (id: string, offset: number, limit: number, classId: number | null, signal?: AbortSignal) =>
    request<Schemas["Page_SampleRow_"]>(
      `/datasets/${id}/samples?limit=${limit}&offset=${offset}${classId === null ? "" : `&class_id=${classId}`}`,
      { signal },
    ),
  sample: (id: string, sampleId: number, signal?: AbortSignal) => request<SampleDetail>(`/datasets/${id}/samples/${sampleId}`, { signal }),
  sampleImageUrl: (id: string, sampleId: number, variant: "thumb" | "source" | "crop" | "mask") =>
    `${API_BASE_URL}/datasets/${id}/samples/${sampleId}/image?variant=${variant}`,
  fashionpedia: (signal?: AbortSignal) => request<FashionpediaStatus>("/fashionpedia/status", { signal }),
  createSynthetic: (body: SyntheticRequest) => request<Schemas["TaskRef"]>("/datasets/synthetic", { method: "POST", body }),
  taskEventsUrl: (id: string) => `${API_BASE_URL}/tasks/${id}/events`,
};

/** XMLHttpRequest because fetch cannot report upload progress. `onBytes` gets the bytes sent so far. */
export function uploadFile(importId: string, fileId: number, file: Blob, onBytes: (sent: number) => void, signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("PUT", `${API_BASE_URL}/imports/${importId}/files/${fileId}`);
    request.setRequestHeader("X-Classyra-Client", "web");
    request.upload.onprogress = (event) => onBytes(event.loaded);
    request.onload = () => {
      if (request.status < 300) {
        onBytes(file.size);
        return resolve();
      }
      let problem: Partial<Problem> = {};
      try {
        problem = JSON.parse(request.responseText);
      } catch {
        // Not a problem+json body; the status text is used.
      }
      reject(new ApiError(request.status, problem.code ?? "http_error", problem.detail ?? "The transfer failed."));
    };
    request.onerror = () => reject(new ApiError(0, "unreachable", "The local backend stopped answering during the transfer."));
    request.onabort = () => reject(new DOMException("Cancelled", "AbortError"));
    signal.addEventListener("abort", () => request.abort(), { once: true });
    request.send(file);
  });
}
