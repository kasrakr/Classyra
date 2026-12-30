import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import { useActiveTasks, useHealth } from "@/api/queries";
import { API_BASE_URL } from "@/api/client";
import { cn } from "@/lib/utils";

function Signal({ ok, children }: { ok: boolean; children: string }) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <span aria-hidden className={cn("size-2", ok ? "bg-success" : "border border-danger")} />
      {children}
    </span>
  );
}

export function StatusBar() {
  const health = useHealth();
  const active = useActiveTasks();
  const data = health.isError ? undefined : health.data;
  // After the backend was away, everything read before or during the outage is read again.
  const client = useQueryClient();
  const lost = useRef(false);
  useEffect(() => {
    if (health.isError) lost.current = true;
    else if (health.isSuccess && lost.current) {
      lost.current = false;
      void client.invalidateQueries();
    }
  }, [client, health.isError, health.isSuccess, health.dataUpdatedAt]);
  return (
    <footer className="sticky bottom-0 border-t border-border bg-surface text-xs">
      <div role="status" className="flex flex-wrap items-center gap-x-5 gap-y-1 px-4 py-2 md:px-8">
      {health.isPending ? (
        <span>Checking the local backend…</span>
      ) : !data ? (
        <>
          <Signal ok={false}>Backend unreachable</Signal>
          <span className="text-muted-foreground">Start it, then this updates by itself. Expected at <span className="numeric">{API_BASE_URL}</span></span>
        </>
      ) : (
        <>
          <Signal ok={data.status === "ok"}>{data.status === "ok" ? "Backend connected" : "Backend degraded"}</Signal>
          <Signal ok={data.worker}>{data.worker ? "Task runner ready" : "Task runner stopped"}</Signal>
          <Signal ok={data.database}>{data.database ? "Database ready" : "Database problem"}</Signal>
          {!data.data_dir_writable && <Signal ok={false}>Data folder not writable</Signal>}
          {!!active.data?.total && <span>{active.data.total} task{active.data.total > 1 ? "s" : ""} active</span>}
          <span className="numeric ml-auto text-muted-foreground">v{data.version}</span>
        </>
      )}
      </div>
    </footer>
  );
}
