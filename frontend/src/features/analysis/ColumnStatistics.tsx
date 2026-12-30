import { useMutation, useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { Plot } from "@/components/charts/Plot";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { count } from "@/lib/format";
import { analysis, type Description, type Fit, type Part, type Split } from "./api";
import { Choice, Heading, num, Problem } from "./shared";

export const PARTS = { train: "Training", val: "Validation", test: "Test" } as const;

export function ColumnStatistics({ datasetId, splits }: { datasetId: string; splits: Split[] }) {
  const variables = useQuery({ queryKey: ["datasets", datasetId, "variables"], queryFn: () => analysis.variables(datasetId) });
  const [chosen, setChosen] = useState<string | null>(null);
  // The newest split's training part is the default, so that exploring does not look at test rows.
  const [splitId, setSplitId] = useState<string>(splits[0]?.id ?? "all");
  const [part, setPart] = useState<Part>("train");
  const variable = chosen ?? variables.data?.find((v) => v.kind === "numeric")?.name ?? variables.data?.[0]?.name ?? null;
  const rows = { variable: variable ?? "", split_id: splitId === "all" ? null : splitId, part };
  const described = useQuery({
    queryKey: ["datasets", datasetId, "statistics", rows],
    queryFn: () => analysis.describe(datasetId, rows),
    enabled: !!variable,
    retry: false,
  });

  if (variables.isPending) return <Skeleton className="h-64" />;
  if (variables.isError) return <Problem error={variables.error} />;
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-6">
      <div className="grid gap-3 sm:grid-cols-3">
        <Choice id="variable" label="Column" value={variable ?? ""} onChange={setChosen} options={variables.data.map((v) => ({ value: v.name, label: `${v.name} (${v.kind})` }))} />
        <Choice id="rows" label="Rows" value={splitId} onChange={setSplitId} options={[...splits.map((s) => ({ value: s.id, label: `Split: ${s.name}` })), { value: "all", label: "All rows" }]} />
        {splitId !== "all" && <Choice id="part" label="Part" value={part} onChange={(v) => setPart(v as Part)} options={(Object.keys(PARTS) as Part[]).map((p) => ({ value: p, label: PARTS[p] }))} />}
      </div>
      {(splitId === "all" || part === "test") && (
        <p className="border-l-2 border-warning pl-3">
          These rows include test data. Do not let what you see here decide preprocessing or model settings
          {splits.length === 0 && ": save a split first, then look at its training part"}.
        </p>
      )}
      <Problem error={described.error} />
      {described.isFetching && !described.data && <Skeleton className="h-64" />}
      {described.data && variable && (
        <Described key={JSON.stringify(rows)} datasetId={datasetId} rows={rows} data={described.data} />
      )}
    </div>
  );
}

type Rows = { variable: string; split_id: string | null; part: Part };

function Described({ datasetId, rows, data }: { datasetId: string; rows: Rows; data: Description }) {
  const [showKde, setShowKde] = useState(false);
  const traces = useMemo(() => {
    if (data.kind === "categorical") {
      return [{ type: "bar", orientation: "h", y: data.frequencies!.map((f) => f.value).reverse(), x: data.frequencies!.map((f) => f.count).reverse(), name: rows.variable }];
    }
    const h = data.histogram;
    if (!h) return [];
    const bars = { type: "bar", x: h.x, y: h.y, width: h.discrete ? undefined : h.width, name: "count" };
    if (!showKde || !data.kde?.available) return [bars];
    // Scale the density to counts so that both share one axis.
    return [bars, { type: "scatter", mode: "lines", x: data.kde.x, y: data.kde.y!.map((v) => v * data.count * h.width), name: "KDE" }];
  }, [data, showKde, rows.variable]);

  const counts = (
    <p className="numeric text-xs">
      {count(data.count)} values · {count(data.missing)} missing · {count(data.unique)} distinct
    </p>
  );

  if (data.kind === "categorical") {
    return (
      <section>
        <Heading>Category frequencies</Heading>
        {counts}
        <Plot label={`Frequencies of ${rows.variable}`} data={traces} x="count" height={Math.max(220, data.frequencies!.length * 24 + 60)} layout={CATEGORY_AXIS} />
        {!!data.other && <p className="text-muted-foreground">{count(data.other)} more values are in categories beyond the 30 most frequent.</p>}
      </section>
    );
  }
  const stats: [string, number | null | undefined][] = [
    ["Mean", data.mean], ["Std. deviation", data.std], ["Skewness", data.skewness], ["Excess kurtosis", data.kurtosis], ["Minimum", data.min],
    ...(data.quantiles?.map((q): [string, number] => [q.q === 0.5 ? "Median" : `${q.q * 100}% quantile`, q.value]) ?? []),
    ["Maximum", data.max],
  ];
  return (
    <>
      <section className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-[minmax(0,1fr)_16rem]">
        <div>
          <Heading>Histogram</Heading>
          {counts}
          <Plot label={`Histogram of ${rows.variable}`} data={traces} x={rows.variable} y="count" />
          <label className="flex items-center gap-2">
            <input type="checkbox" className="accent-(--signal)" disabled={!data.kde?.available} checked={showKde} onChange={(e) => setShowKde(e.target.checked)} />
            Kernel density estimate
          </label>
          <p className="text-xs text-muted-foreground">{data.kde?.available ? showKde && data.kde.note : data.kde?.reason}</p>
          {data.notes?.map((n) => <p key={n} className="text-warning">{n}</p>)}
        </div>
        <Table>
          <TableHeader><TableRow><TableHead>Statistic</TableHead><TableHead className="text-right">Value</TableHead></TableRow></TableHeader>
          <TableBody>
            {stats.map(([name, value]) => (
              <TableRow key={name}><TableCell>{name}</TableCell><TableCell className="numeric text-right text-xs">{num(value, 5)}</TableCell></TableRow>
            ))}
          </TableBody>
        </Table>
      </section>
      {!!data.fits?.length && data.count > 0 && <Fitting datasetId={datasetId} rows={rows} data={data} />}
    </>
  );
}

const CATEGORY_AXIS = { yaxis: { type: "category", automargin: true } };

function Fitting({ datasetId, rows, data }: { datasetId: string; rows: Rows; data: Description }) {
  const fits = data.fits!;
  const [key, setKey] = useState(fits.find((f) => !f.unsuitable)?.key ?? "normal");
  const [trials, setTrials] = useState("");
  const needsTrials = key === "binomial";
  const n = needsTrials && trials ? Number(trials) : null;
  const selected = fits.find((f) => f.key === key)!;
  const fit = useMutation({ mutationFn: () => analysis.fit(datasetId, rows, key, n) });
  const clear = () => {
    fit.reset();
    test.reset();
  };
  const [given, setGiven] = useState<Record<string, string> | null>(null);
  const test = useMutation({
    mutationFn: () => analysis.gof(datasetId, rows, key, n, given ? Object.fromEntries(Object.entries(given).map(([k, v]) => [k, Number(v)])) : null),
  });
  const catalog = useQuery({ queryKey: ["distributions"], queryFn: analysis.distributions, staleTime: Infinity });
  const spec = catalog.data?.find((d) => d.key === key);

  return (
    <>
      <section>
        <Heading>1. Fit a distribution <span className="text-sm font-normal text-muted-foreground">(estimates parameters; judges nothing)</span></Heading>
        <div className="flex flex-wrap items-end gap-3">
          <div className="w-64">
            <Choice id="family" label="Family" value={key} onChange={(v) => { setKey(v); setGiven(null); clear(); }} options={fits.map((f) => ({ value: f.key, label: f.unsuitable ? `${f.name} — not suitable` : f.name }))} />
          </div>
          {needsTrials && <label className="font-medium">Trials n<Input type="number" min={1} max={1000} value={trials} onChange={(e) => { setTrials(e.target.value); clear(); }} /></label>}
          <Button onClick={() => fit.mutate()} disabled={fit.isPending || (!!selected.unsuitable && !needsTrials)}>{fit.isPending ? "Fitting…" : "Fit parameters"}</Button>
        </div>
        {selected.unsuitable && <p className="mt-2 text-warning">{selected.unsuitable}</p>}
        <Problem error={fit.error} />
        {fit.data && <FitResult fit={fit.data} data={data} variable={rows.variable} />}
      </section>
      <section>
        <Heading>2. Test goodness of fit <span className="text-sm font-normal text-muted-foreground">(a separate question)</span></Heading>
        <fieldset className="mb-2 grid gap-1">
          <legend className="sr-only">Where the parameters come from</legend>
          <label className="flex items-center gap-2">
            <input type="radio" name="source" className="accent-(--signal)" checked={given === null} onChange={() => { setGiven(null); test.reset(); }} />
            Estimate the parameters from these values
          </label>
          <label className="flex items-center gap-2">
            <input type="radio" name="source" className="accent-(--signal)" checked={given !== null} onChange={() => { setGiven(Object.fromEntries((spec?.params ?? []).map((p) => [p.name, String(p.default)]))); test.reset(); }} />
            Use parameters I fixed in advance (not chosen by looking at this data)
          </label>
        </fieldset>
        {given && (
          <div className="mb-3 flex flex-wrap gap-3">
            {spec?.params.map((p) => (
              <label key={p.name} className="font-medium">{p.label}<Input type="number" step="any" value={given[p.name] ?? ""} onChange={(e) => { setGiven({ ...given, [p.name]: e.target.value }); test.reset(); }} /></label>
            ))}
          </div>
        )}
        <Button onClick={() => test.mutate()} disabled={test.isPending}>{test.isPending ? "Testing…" : "Run tests"}</Button>
        <Problem error={test.error} />
        {test.data && (
          <div className="mt-3" aria-live="polite">
            <p className="mb-2 border-l-2 border-warning pl-3">{test.data.caveat}</p>
            <Table className="min-w-[40rem]">
              <TableHeader><TableRow><TableHead>Test</TableHead><TableHead>Statistic</TableHead><TableHead>p-value</TableHead><TableHead>How it was obtained</TableHead></TableRow></TableHeader>
              <TableBody>
                {test.data.results.map((r) => (
                  <TableRow key={r.test}>
                    <TableCell className="align-top font-medium">{r.name}</TableCell>
                    {r.status === "ok" ? (
                      <>
                        <TableCell className="numeric align-top text-xs">{num(r.statistic)}</TableCell>
                        <TableCell className="numeric align-top text-xs">{r.p_value! < 0.001 ? "< 0.001" : num(r.p_value, 3)}</TableCell>
                        <TableCell className="max-w-md whitespace-normal">
                          {r.method}
                          {r.notes.map((note) => <div key={note} className="text-xs text-muted-foreground">{note}</div>)}
                          {r.bins && (
                            <details className="text-xs">
                              <summary className="cursor-pointer">Bins: observed and expected</summary>
                              <ul className="numeric">{r.bins.map((b) => <li key={b.label}>{b.label}: {b.observed} / {b.expected.toFixed(1)}</li>)}</ul>
                            </details>
                          )}
                        </TableCell>
                      </>
                    ) : (
                      <TableCell colSpan={3} className="whitespace-normal"><strong className="text-warning">Not run.</strong> {r.reason}</TableCell>
                    )}
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        )}
      </section>
    </>
  );
}

function FitResult({ fit, data, variable }: { fit: Fit; data: Description; variable: string }) {
  const [overlay, qq] = useMemo(() => {
    const h = data.histogram!;
    const scale = fit.discrete ? data.count : data.count * h.width;
    const overlay = [
      { type: "bar", x: h.x, y: h.y, width: h.discrete ? undefined : h.width, name: "data" },
      { type: "scatter", mode: fit.discrete ? "markers" : "lines", x: fit.curve.x, y: fit.curve.density.map((v) => (v === null ? null : v * (fit.discrete && !h.discrete ? data.count * h.width : scale))), name: `fitted ${fit.name}` },
    ];
    const q = fit.qq.available
      ? [
          { type: "scatter", mode: "markers", x: fit.qq.theoretical, y: fit.qq.sample, name: "quantiles" },
          { type: "scatter", mode: "lines", x: fit.qq.line, y: fit.qq.line, name: "equal", line: { dash: "dash" } },
        ]
      : null;
    return [overlay, q];
  }, [fit, data]);
  return (
    <div className="mt-3">
      <p className="numeric text-xs">
        {Object.entries(fit.params).map(([k, v]) => `${k} = ${num(v, 5)}`).join(" · ")} · log-likelihood {num(fit.log_likelihood)} · AIC {num(fit.aic)}
      </p>
      <p className="text-xs text-muted-foreground">{fit.method}. AIC only ranks families fitted to the same rows; a low value does not mean a good fit.</p>
      <div className="grid grid-cols-[minmax(0,1fr)] gap-4 xl:grid-cols-2">
        <Plot label={`${variable} with the fitted ${fit.name}`} data={overlay} x={variable} y="count" />
        {qq ? <Plot label={`Q-Q plot against the fitted ${fit.name}`} data={qq} x={`${fit.name} quantile`} y="data quantile" layout={NO_LEGEND} /> : <p className="self-center text-muted-foreground">{fit.qq.reason}</p>}
      </div>
    </div>
  );
}

const NO_LEGEND = { showlegend: false };
