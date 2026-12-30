import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { api, type TestTaskCreate } from "./client";

export const useHealth = () =>
  useQuery({ queryKey: ["health"], queryFn: ({ signal }) => api.health(signal), refetchInterval: 5000, retry: false });
export const useSettings = () => useQuery({ queryKey: ["settings"], queryFn: ({ signal }) => api.settings(signal) });
export const useSummary = () => useQuery({ queryKey: ["summary"], queryFn: ({ signal }) => api.summary(signal) });

const RECENT = 8;
export const useRecentTasks = () =>
  useQuery({ queryKey: ["tasks", "recent"], queryFn: ({ signal }) => api.tasks("all", RECENT, signal), refetchInterval: 10_000 });
export const useActiveTasks = () =>
  useQuery({
    queryKey: ["tasks", "active"],
    queryFn: ({ signal }) => api.tasks("active", 100, signal),
    refetchInterval: (query) => (query.state.data?.total ? 3000 : 10_000),
  });

export function useCreateTestTask() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: TestTaskCreate) => api.createTestTask(body),
    onSuccess: () => client.invalidateQueries({ queryKey: ["tasks"] }),
    onError: (error) => toast.error("Could not start the test task", { description: error.message }),
  });
}

export function useCancelTask() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => api.cancelTask(id),
    onSettled: () => client.invalidateQueries({ queryKey: ["tasks"] }),
    onError: (error) => toast.error("Could not cancel", { description: error.message }),
  });
}

export const useDatasets = () => useQuery({ queryKey: ["datasets"], queryFn: ({ signal }) => api.datasets(signal) });
export const useDataset = (id: string) => useQuery({ queryKey: ["datasets", id], queryFn: ({ signal }) => api.dataset(id, signal) });
export const useImports = () => useQuery({ queryKey: ["imports"], queryFn: ({ signal }) => api.imports(signal) });
export const useFashionpedia = () =>
  useQuery({ queryKey: ["fashionpedia"], queryFn: ({ signal }) => api.fashionpedia(signal), refetchInterval: 5000 });

/** Polls one task until it ends. */
export const useTask = (id: string | null) =>
  useQuery({
    queryKey: ["task", id],
    queryFn: ({ signal }) => api.task(id!, signal),
    enabled: !!id,
    refetchInterval: (query) => (["queued", "running", "cancelling"].includes(query.state.data?.state ?? "queued") ? 500 : false),
  });
