import { Ban, Check, Clock, LoaderCircle, TriangleAlert, Unplug, type LucideIcon } from "lucide-react";
import type { Task, TaskState } from "@/api/client";
import { useCancelTask, useRecentTasks } from "@/api/queries";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { taskName } from "./labels";

const STATES: Record<TaskState, [string, "neutral" | "signal" | "success" | "warning" | "danger", LucideIcon]> = {
  queued: ["Queued", "neutral", Clock],
  running: ["Running", "signal", LoaderCircle],
  cancelling: ["Cancelling", "warning", LoaderCircle],
  succeeded: ["Succeeded", "success", Check],
  failed: ["Failed", "danger", TriangleAlert],
  cancelled: ["Cancelled", "neutral", Ban],
  interrupted: ["Interrupted", "warning", Unplug],
};

function Progress({ task }: { task: Task }) {
  const { stage, current, total, unit } = task.progress;
  const running = task.state === "running" || task.state === "cancelling";
  const finished = !running && task.state !== "queued";
  return (
    <div className="min-w-36">
      {/* The state badge already says how a finished task ended. */}
      {!finished && <div>{stage}</div>}
      {/* A bar only when the total is known. */}
      {total ? (
        <div className="mt-1 flex items-center gap-2">
          <progress className="h-1 w-24 appearance-none bg-hairline [&::-moz-progress-bar]:bg-signal [&::-webkit-progress-bar]:bg-hairline [&::-webkit-progress-value]:bg-signal" max={total} value={current ?? 0} aria-label={`${taskName(task.kind)} progress`} />
          <span className="numeric text-xs text-muted-foreground">{current ?? 0}/{total} {unit}</span>
        </div>
      ) : running ? (
        <div className="text-xs text-muted-foreground">No step count yet</div>
      ) : null}
      {task.error && <div className="mt-1 text-xs text-danger">{task.error.detail}</div>}
    </div>
  );
}

export function TaskList() {
  const tasks = useRecentTasks();
  const cancel = useCancelTask();
  if (tasks.isPending) return <Skeleton className="h-24" />;
  if (tasks.isError) return <p className="text-muted-foreground">Tasks cannot be read while the backend is unreachable.</p>;
  if (!tasks.data.items.length) return <p className="text-muted-foreground">No background tasks have run yet.</p>;
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>Task</TableHead>
          <TableHead>State</TableHead>
          <TableHead>Progress</TableHead>
          <TableHead>Started</TableHead>
          <TableHead><span className="sr-only">Actions</span></TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {tasks.data.items.map((task) => {
          const [label, variant, Icon] = STATES[task.state];
          return (
            <TableRow key={task.id}>
              <TableCell>{taskName(task.kind)}</TableCell>
              <TableCell>
                <Badge variant={variant}><Icon aria-hidden />{label}</Badge>
              </TableCell>
              <TableCell><Progress task={task} /></TableCell>
              <TableCell className="numeric text-xs whitespace-nowrap">{new Date(task.created_at).toLocaleTimeString()}</TableCell>
              <TableCell className="text-right">
                {(task.state === "queued" || task.state === "running") && (
                  <Button variant="outline" size="sm" disabled={cancel.isPending} onClick={() => cancel.mutate(task.id)}>Cancel</Button>
                )}
              </TableCell>
            </TableRow>
          );
        })}
      </TableBody>
    </Table>
  );
}
