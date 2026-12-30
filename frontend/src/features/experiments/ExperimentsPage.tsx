import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { FlaskConical } from "lucide-react";
import { Fragment, useEffect, useRef, useState, type KeyboardEvent } from "react";
import { Link, useNavigate, useSearchParams } from "react-router";
import { Page } from "@/components/shell/Page";
import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/ui/empty-state";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { Problem } from "@/features/analysis/shared";
import { fixed, label } from "@/features/training/api";
import { StateBadge } from "@/features/training/StateBadge";
import { cn } from "@/lib/utils";
import { records, seconds, type LedgerRow } from "./api";
import { ImportExperiment } from "./ImportExperiment";

const METRICS = ["balanced_accuracy", "accuracy", "f1_macro", "f1_micro", "roc_auc", "roc_auc_ovr_macro", "mean_average_precision"];
const SORTS = [["created_at", "Date"], ["metric", "Metric"], ["duration_seconds", "Duration"], ["model_name", "Model"], ["dataset", "Dataset"], ["state", "State"]];
const DOT: Record<string, string> = { succeeded: "bg-success", failed: "bg-danger", interrupted: "bg-danger", cancelled: "bg-warning", running: "bg-signal", queued: "bg-line", cancelling: "bg-warning" };
const PAGE = 100;
const day = (iso: string) => new Date(iso).toLocaleDateString("en-GB", { dateStyle: "full" });

export function ExperimentsPage() {
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  const [selected, setSelected] = useState<string[]>([]);
  const [cursor, setCursor] = useState(0);
  const search = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLOListElement>(null);
  const get = (key: string, otherwise = "") => params.get(key) ?? otherwise;
  const set = (key: string, value: string) => {
    const next = new URLSearchParams(params);
    if (value) next.set(key, value);
    else next.delete(key);
    if (key !== "offset") next.delete("offset"); // a new filter or order starts at the first page
    setParams(next, { replace: true });
    setCursor(0);
  };
  const ledger = useQuery({
    queryKey: ["runs", "history", params.toString()],
    queryFn: () => records.history(`${params}&limit=${PAGE}`),
    placeholderData: keepPreviousData,
    refetchInterval: (q) => (q.state.data?.items.some((r) => ["queued", "running", "cancelling"].includes(r.state)) ? 1500 : false),
  });
  const rows = ledger.data?.items ?? [];
  const metric = get("metric", "balanced_accuracy");
  const offset = Number(get("offset")) || 0;
  const sort = get("sort", "created_at");

  useEffect(() => {
    const slash = (e: globalThis.KeyboardEvent) => {
      if (e.key === "/" && !(e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement)) {
        e.preventDefault();
        search.current?.focus();
      }
    };
    window.addEventListener("keydown", slash);
    return () => window.removeEventListener("keydown", slash);
  }, []);

  const toggle = (id: string) => setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : s.length < 8 ? [...s, id] : s));
  const compare = () => selected.length >= 2 && navigate(`/compare?runs=${selected.join(",")}`);
  const move = (to: number) => {
    const next = Math.max(0, Math.min(rows.length - 1, to));
    setCursor(next);
    list.current?.querySelectorAll<HTMLElement>("[data-row]")[next]?.focus();
  };
  const keys = (e: KeyboardEvent, row: LedgerRow, index: number) => {
    if (e.target !== e.currentTarget) return; // links and checkboxes keep their own keys
    const act: Record<string, () => unknown> = {
      ArrowDown: () => move(index + 1), j: () => move(index + 1), ArrowUp: () => move(index - 1), k: () => move(index - 1),
      " ": () => toggle(row.id), x: () => toggle(row.id), Enter: () => navigate(`/runs/${row.id}`), c: compare,
    };
    if (act[e.key]) {
      e.preventDefault();
      act[e.key]();
    }
  };
  const pick = (key: keyof NonNullable<typeof ledger.data>["options"], name: string) => (
    <label className="min-w-0">
      <span className="block text-xs text-muted-foreground">{name}</span>
      <select className="h-8 w-full rounded-md border border-input bg-surface px-2" value={get(key)} onChange={(e) => set(key, e.target.value)}>
        <option value="">Any</option>
        {ledger.data?.options[key].map((o) => <option key={o.value} value={o.value}>{o.label.replaceAll("_", " ")}</option>)}
      </select>
    </label>
  );
  const field = (key: string, name: string, type: string, extra = {}) => (
    <label className="min-w-0">
      <span className="block text-xs text-muted-foreground">{name}</span>
      <Input className="h-8" type={type} value={get(key)} onChange={(e) => set(key, e.target.value)} {...extra} />
    </label>
  );

  return (
    <Page title="Experiment Observatory" crumbs={["Experiments"]} lead="Every run since the first, with what it was trained on and how it ended.">
      <Problem error={ledger.error} />
      {!ledger.data ? (
        !ledger.isError && <Skeleton className="h-64" />
      ) : !ledger.data.all ? (
        <EmptyState icon={FlaskConical} title="No runs yet" action={<div className="flex flex-wrap items-start gap-3"><Button asChild size="sm"><Link to="/studio">Set up a training run</Link></Button><ImportExperiment /></div>}>
          Every training run is recorded here from the moment it starts, including the ones that fail.
        </EmptyState>
      ) : (
        <>
          <search className="grid grid-cols-2 gap-2 border-b border-input pb-4 md:grid-cols-4 lg:grid-cols-6" aria-label="Filter runs">
            <label className="col-span-2 min-w-0">
              <span className="block text-xs text-muted-foreground">Search names, notes and failures (press /)</span>
              <Input ref={search} className="h-8" type="search" value={get("q")} onChange={(e) => set("q", e.target.value)} />
            </label>
            {pick("state", "State")}
            {pick("task_type", "Task")}
            {pick("modality", "Modality")}
            {pick("dataset_id", "Dataset")}
            {pick("model_key", "Model")}
            {field("since", "From date (UTC)", "date")}
            {field("until", "To date (UTC)", "date")}
            <label>
              <span className="block text-xs text-muted-foreground">Metric</span>
              <select className="h-8 w-full rounded-md border border-input bg-surface px-2" value={metric} onChange={(e) => set("metric", e.target.value)}>
                {METRICS.map((m) => <option key={m} value={m}>{label(m)}</option>)}
              </select>
            </label>
            <label>
              <span className="block text-xs text-muted-foreground">Measured on</span>
              <select className="h-8 w-full rounded-md border border-input bg-surface px-2" value={get("part", "val")} onChange={(e) => set("part", e.target.value)}>
                <option value="val">Validation rows</option>
                <option value="test">Test rows</option>
              </select>
            </label>
            {field("minimum", "At least", "number", { step: 0.01, min: 0, max: 1 })}
          </search>

          <div className="sticky top-0 z-10 flex flex-wrap items-center gap-3 border-b border-border bg-canvas py-2">
            <p aria-live="polite">{ledger.data.total} of {ledger.data.all} runs</p>
            <label className="flex items-center gap-1">Sort by
              <select className="h-7 rounded-md border border-input bg-surface px-1" value={sort} onChange={(e) => set("sort", e.target.value)}>
                {SORTS.map(([v, n]) => <option key={v} value={v}>{n}</option>)}
              </select>
            </label>
            <Button size="sm" variant="ghost" onClick={() => set("descending", get("descending") === "false" ? "" : "false")}>
              {get("descending") === "false" ? "Ascending" : "Descending"}
            </Button>
            {params.size > 0 && <Button size="sm" variant="ghost" onClick={() => setParams({}, { replace: true })}>Clear filters</Button>}
            <ImportExperiment />
            <span className="ml-auto flex items-center gap-2">
              <span>{selected.length} selected</span>
              {selected.length > 0 && <Button size="sm" variant="ghost" onClick={() => setSelected([])}>Clear selection</Button>}
              <Button size="sm" disabled={selected.length < 2} onClick={compare}>Compare selected</Button>
            </span>
          </div>
          <p className="py-2 text-xs text-muted-foreground">In the list: arrows or J and K move, Space selects, Enter opens, C compares.</p>

          {!rows.length && <p className="py-6">No run matches these filters.</p>}
          <ol ref={list} aria-label="Run ledger">
            {rows.map((r, i) => (
              <Fragment key={r.id}>
                {sort === "created_at" && (i === 0 || day(rows[i - 1].created_at) !== day(r.created_at)) && (
                  <li className="pt-4 pb-1 font-display font-semibold">{day(r.created_at)}</li>
                )}
                <li
                  data-row tabIndex={i === Math.min(cursor, rows.length - 1) ? 0 : -1} onKeyDown={(e) => keys(e, r, i)} onFocus={() => setCursor(i)}
                  className={cn("grid grid-cols-[auto_auto_minmax(0,1fr)] items-start gap-x-3 border-b border-border py-2 md:grid-cols-[auto_auto_minmax(0,2fr)_minmax(0,1.4fr)_11rem_5rem]", selected.includes(r.id) && "bg-surface")}
                >
                  <input type="checkbox" className="mt-1 accent-(--signal)" aria-label={`Select ${r.experiment_name}, run ${r.number}`} checked={selected.includes(r.id)} onChange={() => toggle(r.id)} />
                  <span aria-hidden className={cn("mt-1.5 size-2.5 rounded-full", DOT[r.state])} />
                  <div className="min-w-0">
                    <Link className="font-medium underline underline-offset-2" to={`/runs/${r.id}`}>{r.name || `Run ${r.number}`}</Link>
                    {r.baseline && <span className="ml-2 text-xs text-signal">pinned baseline</span>}
                    <p className="truncate text-muted-foreground">
                      <Link to={`/experiments/${r.experiment_id}`} className="hover:underline">{r.experiment_name}</Link>, run {r.number}
                    </p>
                    {r.failure && <p className="line-clamp-2 text-danger" title={r.failure}>{r.failure}</p>}
                  </div>
                  <div className="col-start-3 min-w-0 md:col-start-auto">
                    <p>{r.model_name}</p>
                    <p className="truncate text-muted-foreground">{r.dataset}, {r.target} ({r.task_type})</p>
                  </div>
                  <div className="col-start-3 md:col-start-auto">
                    <StateBadge state={r.state} />
                    {r.metric !== null && (
                      <div className="mt-1">
                        <span className="numeric text-xs">{fixed(r.metric)}</span>
                        <div aria-hidden className="h-1 w-full bg-hairline"><div className="h-1 bg-(--chart-1)" style={{ width: `${Math.max(0, Math.min(1, r.metric)) * 100}%` }} /></div>
                      </div>
                    )}
                  </div>
                  <span className="numeric col-start-3 text-xs md:col-start-auto md:text-right">{seconds(r.duration_seconds)}</span>
                </li>
              </Fragment>
            ))}
          </ol>
          {ledger.data.total > PAGE && (
            <nav aria-label="Ledger pages" className="flex items-center gap-3 pt-3">
              <Button size="sm" variant="outline" disabled={offset === 0} onClick={() => set("offset", offset > PAGE ? String(offset - PAGE) : "")}>Previous</Button>
              <span className="numeric text-xs">{rows.length ? offset + 1 : 0}–{offset + rows.length} of {ledger.data.total}</span>
              <Button size="sm" variant="outline" disabled={offset + PAGE >= ledger.data.total} onClick={() => set("offset", String(offset + PAGE))}>Next</Button>
            </nav>
          )}
        </>
      )}
    </Page>
  );
}
