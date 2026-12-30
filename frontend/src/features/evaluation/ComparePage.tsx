import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useMemo } from "react";
import { Link, useSearchParams } from "react-router";
import { Plot, type Trace } from "@/components/charts/Plot";
import { Page } from "@/components/shell/Page";
import { Button } from "@/components/ui/button";
import { records } from "@/features/experiments/api";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Choice, Heading, Problem } from "@/features/analysis/shared";
import { fixed, label } from "@/features/training/api";
import { evaluation, LOWER_IS_BETTER, type Comparison, type Part } from "./api";

const KEY = ["accuracy", "balanced_accuracy", "f1_macro", "f1_micro", "f1_positive", "roc_auc", "roc_auc_ovr_macro", "mean_average_precision"];

export function ComparePage() {
  const [params, setParams] = useSearchParams();
  const chosen = (params.get("runs") ?? "").split(",").filter(Boolean);
  const part: Part = params.get("part") === "test" ? "test" : "val";
  const wantedBaseline = params.get("baseline");
  const set = (runs: string[], p: Part = part, base = wantedBaseline) => setParams({ runs: runs.join(","), part: p, ...(base && runs.includes(base) ? { baseline: base } : {}) }, { replace: true });
  const pin = (id: string) => records.updateRun(id, { baseline: true }).then(() => { set(chosen, part, id); void client.invalidateQueries({ queryKey: ["evaluation", "compare"] }); });
  const all = useQuery({ queryKey: ["runs", "all"], queryFn: evaluation.runs });
  const finished = (all.data ?? []).filter((r) => r.state === "succeeded");
  const client = useQueryClient();
  const baseline = wantedBaseline && chosen.includes(wantedBaseline) ? wantedBaseline : null;
  const comparison = useQuery({ queryKey: ["evaluation", "compare", chosen, part, baseline], queryFn: () => evaluation.compare(chosen, part, baseline), enabled: chosen.length >= 2 && chosen.length <= 8 });

  return (
    <Page title="Compare runs" crumbs={["Experiments", "Compare"]} lead="Scores are only ranked when the runs were measured under the same conditions.">
      <Problem error={all.error ?? comparison.error} />
      <div className="mb-4 w-56"><Choice id="part" label="Rows" value={part} onChange={(v) => set(chosen, v as Part)} options={[{ value: "val", label: "Validation part" }, { value: "test", label: "Test part" }]} /></div>
      <fieldset className="mb-6">
        <legend className="mb-1 font-semibold">Runs (2 to 8)</legend>
        {all.isPending ? <Skeleton className="h-24" /> : !finished.length ? <p>No finished runs yet.</p> : (
          <div className="max-h-48 overflow-auto border border-border p-2">
            {finished.map((r) => (
              <label key={r.id} className="flex items-center gap-2 py-1">
                <input type="checkbox" className="accent-(--signal)" checked={chosen.includes(r.id)} disabled={!chosen.includes(r.id) && chosen.length >= 8}
                  onChange={(e) => set(e.target.checked ? [...chosen, r.id] : chosen.filter((id) => id !== r.id))} />
                <span>{r.experiment_name}, run {r.number} <span className="text-muted-foreground">· {r.model_name}</span></span>
              </label>
            ))}
          </div>
        )}
      </fieldset>
      {chosen.length < 2 ? <p>Choose at least two runs.</p> : !comparison.data ? !comparison.isError && <Skeleton className="h-48" /> : <Result data={comparison.data} onPin={pin} />}
    </Page>
  );
}

function Result({ data, onPin }: { data: Comparison; onPin: (id: string) => void }) {
  const names = [...new Set(data.runs.flatMap((r) => r.metrics?.map((m) => m.name) ?? []))];
  const value = (i: number, name: string) => data.runs[i].metrics?.find((m) => m.name === name);
  const title = (i: number) => `Run ${data.runs[i].number} · ${data.runs[i].model_name}`;
  const chart = useMemo<Trace[]>(() => {
    const shown = KEY.filter((n) => data.runs.every((r) => r.metrics?.some((m) => m.name === n && m.value !== null)));
    return data.runs.map((r, i) => ({ type: "bar", name: `Run ${r.number} · ${r.model_name} (${i + 1})`, x: shown.map(label), y: shown.map((n) => r.metrics!.find((m) => m.name === n)!.value), ...(i % 2 ? { marker: { pattern: { shape: "/" } } } : {}) }));
  }, [data]);
  const context: [string, (i: number) => string][] = [
    ["Experiment", (i) => data.runs[i].experiment_name],
    ["Dataset", (i) => `${data.runs[i].dataset.name} · ${data.runs[i].dataset_fingerprint.slice(0, 12)}`],
    ["Target", (i) => `${data.runs[i].target} (${data.runs[i].task})`],
    ["Split", (i) => (data.runs[i].split ? `${data.runs[i].split!.name}, ${data.runs[i].split!.strategy}, seed ${data.runs[i].split!.seed ?? "—"}` : "—")],
    ["Rows scored", (i) => `${data.runs[i].test_set.rows} · id ${data.runs[i].test_set.identity}`],
    ["Preprocessing", (i) => data.runs[i].preprocessing.filter((s) => data.preprocessing_differs.includes(s.id)).map((s) => `${s.id}: ${s.enabled === false ? "off" : Object.values(s.params ?? {}).join(", ")}`).join("; ") || (data.preprocessing_differs.length ? "—" : "the same in all runs")],
  ];
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-6">
      {data.comparable ? (
        <p role="status" className="border-l-2 border-success pl-3">Same dataset, target, split and scored rows. The best value in each row is marked. Differences of a few rows may be chance.</p>
      ) : (
        <div role="alert" className="border-l-2 border-warning pl-3">
          <p className="font-semibold">These runs are not directly comparable. No value is ranked.</p>
          <ul>{data.mismatches.map((m) => <li key={m}>{m}</li>)}</ul>
        </div>
      )}
      {!!data.cautions?.length && (
        <div className="border-l-2 border-warning pl-3">
          <p className="font-semibold">Read differences in score with these in mind</p>
          <ul>{data.cautions.map((c) => <li key={c}>{c}</li>)}</ul>
        </div>
      )}
      <section>
        <Heading>Baseline</Heading>
        <div className="flex flex-wrap gap-2">
          {data.runs.map((r, i) => <Button key={r.run_id} size="sm" variant={data.baseline_run_id === r.run_id ? "default" : "outline"} aria-pressed={data.baseline_run_id === r.run_id} onClick={() => onPin(r.run_id)}>{title(i)}</Button>)}
        </div>
        <p className="mt-1 text-muted-foreground">{data.baseline_run_id ? "Differences to the pinned run are shown under each value, only where the two are directly comparable." : "Pin a run to see the others as differences from it."}</p>
        {data.runs.map((r, i) => r.differs_from_baseline?.length ? <p key={r.run_id} className="text-warning">No differences are shown for {title(i)}. It does not match the baseline in: {r.differs_from_baseline.join(", ")}.</p> : null)}
      </section>
      <section>
        <Heading>Conditions</Heading>
        <Table className="min-w-[36rem]">
          <TableHeader><TableRow><TableHead><span className="sr-only">Condition</span></TableHead>{data.runs.map((r, i) => <TableHead key={r.run_id}><Link className="underline" to={`/runs/${r.run_id}/evaluation?part=${data.part}`}>{title(i)}</Link></TableHead>)}</TableRow></TableHeader>
          <TableBody>{context.map(([name, get]) => <TableRow key={name}><th scope="row" className="py-2 pr-4 text-left font-medium">{name}</th>{data.runs.map((r, i) => <TableCell key={r.run_id} className="numeric text-xs break-words">{get(i)}</TableCell>)}</TableRow>)}</TableBody>
        </Table>
      </section>
      {data.comparable && chart.length > 0 && <section><Heading>Key scores</Heading><Plot label="Key scores by run" data={chart} y="Score" layout={{ barmode: "group", yaxis: { range: [0, 1.02] } }} /></section>}
      {!!names.length && (
        <section>
          <Heading>Metrics</Heading>
          <Table className="min-w-[36rem]">
            <TableHeader><TableRow><TableHead>Metric</TableHead>{data.runs.map((r, i) => <TableHead key={r.run_id} className="text-right">{title(i)}</TableHead>)}</TableRow></TableHeader>
            <TableBody>
              {names.map((name) => {
                const present = data.runs.map((_, i) => value(i, name)?.value).filter((v): v is number => typeof v === "number");
                const best = data.comparable && name !== "majority_class_accuracy" && new Set(present).size > 1 ? (LOWER_IS_BETTER.includes(name) ? Math.min(...present) : Math.max(...present)) : null;
                return (
                  <TableRow key={name}>
                    <th scope="row" className="py-2 pr-4 text-left font-normal">{label(name)}{LOWER_IS_BETTER.includes(name) && <span className="text-xs text-muted-foreground"> (lower is better)</span>}</th>
                    {data.runs.map((r, i) => {
                      const m = value(i, name);
                      return <TableCell key={r.run_id} className="numeric text-right text-xs">{m?.value === null || !m ? <span title={m?.na_reason ?? undefined}>N/A</span> : best === m.value ? <strong>{fixed(m.value)} ◆<span className="sr-only"> best</span></strong> : fixed(m.value)}{r.deltas?.[name] !== undefined && <span className="block text-muted-foreground">{r.deltas[name] > 0 ? "+" : ""}{fixed(r.deltas[name])} vs baseline</span>}</TableCell>;
                    })}
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        </section>
      )}
    </div>
  );
}
