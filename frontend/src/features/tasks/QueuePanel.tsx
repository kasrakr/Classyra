import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router";
import { toast } from "sonner";
import { api, type Priority, type Queue } from "@/api/client";
import { useCancelTask } from "@/api/queries";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { taskName } from "./labels";

const PRIORITIES: [Priority, string][] = [["high", "High"], ["normal", "Normal"], ["low", "Low"]];

/** Waiting tasks in the order they will start. Nothing is shown while nothing waits. `current` marks the task of the page. */
export function QueuePanel({ current }: { current?: string }) {
  const client = useQueryClient();
  const queue = useQuery({
    queryKey: ["tasks", "queue"],
    queryFn: ({ signal }) => api.queue(signal),
    refetchInterval: (q) => (q.state.data && (q.state.data.queued.length || q.state.data.running.length) ? 1500 : 10_000),
  });
  const prioritize = useMutation({
    mutationFn: ({ id, priority }: { id: string; priority: Priority }) => api.setPriority(id, priority),
    onSettled: () => client.invalidateQueries({ queryKey: ["tasks"] }),
    onError: (error) => toast.error("Could not change the priority", { description: error.message }),
  });
  const cancel = useCancelTask();
  if (!queue.data?.queued.length) return null;
  return <QueueList queue={queue.data} current={current} onPriority={(id, priority) => prioritize.mutate({ id, priority })} onCancel={(id) => cancel.mutate(id)} />;
}

export function QueueList({ queue, current, onPriority, onCancel }: { queue: Queue; current?: string; onPriority: (id: string, priority: Priority) => void; onCancel: (id: string) => void }) {
  const name = (entry: Queue["queued"][number]) => (entry.label ? `${taskName(entry.task.kind)}: ${entry.label}` : taskName(entry.task.kind));
  return (
    <section aria-label="Queue">
      <h2 className="mb-1 font-display text-xl font-semibold">Queue</h2>
      <p className="mb-2 text-muted-foreground">
        {queue.workers === 1 ? "One task runs at a time." : `Up to ${queue.workers} tasks run at a time.`} The next one is taken from the top: higher priority first, then the one that has waited longest.
      </p>
      <ol className="grid gap-1">
        {queue.queued.map((entry, i) => (
          <li key={entry.task.id} aria-current={entry.task.id === current ? "true" : undefined} className="flex flex-wrap items-center gap-2 border border-border bg-surface p-2 aria-[current]:border-signal">
            <span className="numeric w-6 text-right">{i + 1}.</span>
            <span className="min-w-0 flex-1 truncate" title={name(entry)}>
              {entry.run_id && entry.task.id !== current ? <Link className="underline" to={`/runs/${entry.run_id}`}>{name(entry)}</Link> : name(entry)}
            </span>
            <Select value={entry.task.priority} onValueChange={(v) => onPriority(entry.task.id, v as Priority)}>
              <SelectTrigger className="w-28" aria-label={`Priority of ${name(entry)}, position ${i + 1}`}><SelectValue /></SelectTrigger>
              <SelectContent>{PRIORITIES.map(([value, label]) => <SelectItem key={value} value={value}>{label}</SelectItem>)}</SelectContent>
            </Select>
            <Button size="sm" variant="outline" onClick={() => onCancel(entry.task.id)}>Cancel</Button>
          </li>
        ))}
      </ol>
    </section>
  );
}
