import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useRef } from "react";
import { useNavigate } from "react-router";
import { Button } from "@/components/ui/button";
import { Problem } from "@/features/analysis/shared";
import { records } from "./api";

/** Adds an experiment archive exported by Classyra. The matching dataset must already be imported. */
export function ImportExperiment() {
  const input = useRef<HTMLInputElement>(null);
  const navigate = useNavigate();
  const client = useQueryClient();
  const load = useMutation({
    mutationFn: records.importExperiment,
    onSuccess: (r) => {
      void client.invalidateQueries({ queryKey: ["runs"] });
      void client.invalidateQueries({ queryKey: ["experiments"] });
      navigate(`/experiments/${r.experiment_id}`);
    },
  });
  return (
    <span className="inline-flex flex-col items-start gap-1">
      <input ref={input} type="file" accept=".zip" className="sr-only" tabIndex={-1} aria-label="Experiment archive" onChange={(e) => { const file = e.target.files?.[0]; if (file) load.mutate(file); e.target.value = ""; }} />
      <Button size="sm" variant="outline" disabled={load.isPending} onClick={() => input.current?.click()}>{load.isPending ? "Importing…" : "Import experiment"}</Button>
      <Problem error={load.error} />
    </span>
  );
}
