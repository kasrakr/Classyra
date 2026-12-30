import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { api } from "@/api/client";
import { evaluation } from "./api";
import { training } from "@/features/training/api";

/** Starts extra work on a run and follows its task until the backend says it ended. */
export function useAnalysis(runId: string) {
  const client = useQueryClient();
  const [taskId, setTaskId] = useState<string | null>(null);
  const start = useMutation({
    mutationFn: (what: "predictions" | "importance" | "learning_curve" | "test") => (what === "test" ? training.evaluate(runId) : evaluation.analyse(runId, what)),
    onSuccess: (r) => {
      setTaskId(r.task_id);
      void client.invalidateQueries({ queryKey: ["tasks"] });
    },
  });
  const task = useQuery({
    queryKey: ["task", taskId],
    queryFn: () => api.task(taskId!),
    enabled: !!taskId,
    refetchInterval: (q) => (q.state.data && ["succeeded", "failed", "cancelled", "interrupted"].includes(q.state.data.state) ? false : 700),
  });
  const state = task.data?.state;
  useEffect(() => {
    if (state !== "succeeded") return;
    void client.invalidateQueries({ queryKey: ["evaluation", runId] });
    void client.invalidateQueries({ queryKey: ["errors", runId] });
  }, [state, client, runId]);
  const busy = start.isPending || (!!taskId && (!state || ["queued", "running", "cancelling"].includes(state)));
  const failed = state === "failed" ? new Error(task.data?.error?.detail ?? "The task failed.") : null;
  return { run: start.mutate, busy, stage: busy ? task.data?.progress?.stage : null, error: start.error ?? failed };
}
