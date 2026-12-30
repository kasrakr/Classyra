import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import { toast } from "sonner";
import { useActiveTasks } from "@/api/queries";
import { api, type Task, type TaskState } from "@/api/client";
import { taskName } from "./labels";

const FINISHED: TaskState[] = ["succeeded", "failed", "cancelled", "interrupted"];

/**
 * Follows every active task over server-sent events and announces how it ended.
 * Active tasks are re-read from the backend, so a page refresh picks them up again.
 */
export function TaskWatcher() {
  const client = useQueryClient();
  const active = useActiveTasks().data?.items;
  const streams = useRef(new Map<string, EventSource>());
  const refreshed = useRef(0);

  useEffect(() => {
    const announce = (task: Task) => {
      const options = { id: task.id, description: task.error?.detail };
      if (task.state === "succeeded") toast.success(`${taskName(task.kind)} succeeded`, options);
      else if (task.state === "cancelled") toast(`${taskName(task.kind)} cancelled`, options);
      else toast.error(`${taskName(task.kind)} ${task.state}`, options);
    };
    const open = (id: string) => {
      const source = new EventSource(api.taskEventsUrl(id));
      streams.current.set(id, source);
      source.onmessage = (message) => {
        const event = JSON.parse(message.data) as { type: string; data: { state?: TaskState } };
        // Training sends many events a second. Restarting a request on each one would mean none ever finishes,
        // so refreshes are spaced out and never interrupt one already on its way.
        if (Date.now() - refreshed.current >= 700) {
          refreshed.current = Date.now();
          void client.invalidateQueries({ queryKey: ["tasks"] }, { cancelRefetch: false });
          void client.invalidateQueries({ queryKey: ["runs"] }, { cancelRefetch: false });
        }
        if (event.type === "state" && event.data.state && FINISHED.includes(event.data.state)) {
          source.close();
          void client.invalidateQueries({ queryKey: ["tasks"] });
          for (const key of ["datasets", "imports", "summary", "fashionpedia", "experiments", "runs"]) void client.invalidateQueries({ queryKey: [key] });
          void api.task(id).then(announce, () => undefined);
        }
      };
    };
    for (const task of active ?? []) if (!streams.current.has(task.id)) open(task.id);
  }, [active, client]);

  useEffect(() => {
    const open = streams.current;
    return () => {
      open.forEach((source) => source.close());
      open.clear();
    };
  }, []);

  return null;
}
