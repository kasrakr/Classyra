import { keepPreviousData, useMutation, useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { Plot } from "@/components/charts/Plot";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { analysis, type Distribution } from "./api";
import { Choice, Heading, num, Problem } from "./shared";

type Item = { key: string; values: Record<string, string> };

const defaults = (spec: Distribution) => Object.fromEntries(spec.params.map((p) => [p.name, String(p.default)]));
const numbers = (values: Record<string, string>) => Object.fromEntries(Object.entries(values).map(([k, v]) => [k, v.trim() === "" ? NaN : Number(v)]));

export function Distributions() {
  const catalog = useQuery({ queryKey: ["distributions"], queryFn: analysis.distributions, staleTime: Infinity });
  if (catalog.isPending) return <Skeleton className="h-64" />;
  if (catalog.isError) return <Problem error={catalog.error} />;
  return <Explorer catalog={catalog.data} />;
}

function Explorer({ catalog }: { catalog: Distribution[] }) {
  const spec = (key: string) => catalog.find((d) => d.key === key)!;
  const [items, setItems] = useState<Item[]>([{ key: "normal", values: defaults(spec("normal")) }]);
  const discrete = spec(items[0].key).discrete;
  const request = items.map((i) => ({ key: i.key, params: numbers(i.values) }));
  const complete = request.every((r) => Object.values(r.params).every(Number.isFinite));
  const curves = useQuery({
    queryKey: ["curves", request],
    queryFn: () => analysis.curves(request),
    enabled: complete,
    placeholderData: keepPreviousData,
    retry: false,
  });
  const data = curves.data?.curves;

  const [densityData, cdfData] = useMemo(() => {
    const traces = (field: "density" | "cdf") =>
      (data ?? []).map((c, i) => ({
        x: c.x,
        y: c[field],
        name: `${i + 1}. ${c.name}`,
        type: field === "density" && c.discrete ? "bar" : "scatter",
        mode: "lines",
        line: { shape: c.discrete ? "hv" : "linear", dash: ["solid", "dash", "dot", "dashdot"][i] },
        opacity: field === "density" && c.discrete && data!.length > 1 ? 0.7 : 1,
      }));
    return [traces("density"), traces("cdf")];
  }, [data]);

  const set = (index: number, next: Item) => setItems(items.map((item, i) => (i === index ? next : item)));

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[17rem_minmax(0,1fr)]">
      <div className="grid content-start gap-4">
        {items.map((item, index) => (
          <fieldset key={index} className="grid gap-2 border border-border bg-surface p-3">
            <legend className="px-1 font-semibold">{items.length > 1 ? `Distribution ${index + 1}` : "Distribution"}</legend>
            <Choice
              id={`dist-${index}`}
              label="Family"
              value={item.key}
              onChange={(key) => set(index, { key, values: defaults(spec(key)) })}
              // Only the first may switch between discrete and continuous.
              options={catalog.filter((d) => index === 0 && items.length === 1 ? true : d.discrete === discrete).map((d) => ({ value: d.key, label: `${d.name} (${d.discrete ? "discrete" : "continuous"})` }))}
            />
            {spec(item.key).params.map((p) => (
              <label key={p.name} className="font-medium">
                {p.label}
                <Input type="number" min={p.min} max={p.max} step={p.integer ? 1 : "any"} value={item.values[p.name]} onChange={(e) => set(index, { ...item, values: { ...item.values, [p.name]: e.target.value } })} />
              </label>
            ))}
            <p className="text-xs text-muted-foreground">{spec(item.key).note}</p>
            {index > 0 && <Button size="sm" variant="ghost" onClick={() => setItems(items.filter((_, i) => i !== index))}>Remove</Button>}
          </fieldset>
        ))}
        <Button variant="outline" disabled={items.length >= 4} onClick={() => setItems([...items, { key: items[0].key, values: { ...items[0].values } }])}>
          Add a distribution to compare
        </Button>
      </div>

      <div className="grid grid-cols-[minmax(0,1fr)] content-start gap-6">
        <Problem error={curves.error} />
        {!complete && <p>Fill in every parameter.</p>}
        {data && (
          <>
            <div className="grid grid-cols-[minmax(0,1fr)] gap-4 xl:grid-cols-2">
              <section>
                <Heading>{discrete ? "Probability mass (PMF)" : "Density (PDF)"}</Heading>
                <Plot label={`${discrete ? "PMF" : "PDF"} of ${data.map((c) => c.name).join(" and ")}`} data={densityData} x="x" y={discrete ? "P(X = x)" : "f(x)"} />
              </section>
              <section>
                <Heading>Cumulative (CDF)</Heading>
                <Plot label="Cumulative distribution function" data={cdfData} x="x" y="P(X ≤ x)" />
              </section>
            </div>
            <Table>
              <TableHeader><TableRow><TableHead>Distribution</TableHead><TableHead>Mean</TableHead><TableHead>Variance</TableHead><TableHead>Std. deviation</TableHead></TableRow></TableHeader>
              <TableBody>
                {data.map((c, i) => (
                  <TableRow key={i}>
                    <TableCell>{i + 1}. {c.name}{c.notes.map((n) => <div key={n} className="text-xs text-warning">{n}</div>)}</TableCell>
                    {(["mean", "variance", "std"] as const).map((k) => <TableCell key={k} className="numeric text-xs">{num(c.moments[k])}</TableCell>)}
                  </TableRow>
                ))}
              </TableBody>
            </Table>
            <Interval items={request} names={data.map((c) => c.name)} discrete={discrete} />
            <Sampling item={request[0]} discrete={discrete} name={data[0].name} />
          </>
        )}
      </div>
    </div>
  );
}

type Request = { key: string; params: Record<string, number> };

function Interval({ items, names, discrete }: { items: Request[]; names: string[]; discrete: boolean }) {
  const [low, setLow] = useState("0");
  const [high, setHigh] = useState("1");
  const value = (s: string) => (s.trim() === "" ? null : Number(s));
  const run = useMutation({ mutationFn: () => Promise.all(items.map((i) => analysis.interval(i.key, i.params, value(low), value(high)))) });
  return (
    <section>
      <Heading>Interval probability</Heading>
      <form className="flex flex-wrap items-end gap-3" onSubmit={(e) => { e.preventDefault(); run.mutate(); }}>
        <label className="font-medium">Lower bound<Input type="number" step="any" value={low} onChange={(e) => { setLow(e.target.value); run.reset(); }} /></label>
        <label className="font-medium">Upper bound<Input type="number" step="any" value={high} onChange={(e) => { setHigh(e.target.value); run.reset(); }} /></label>
        <Button type="submit">Calculate</Button>
      </form>
      <p className="mt-1 text-xs text-muted-foreground">Leave a bound empty for no limit.{discrete && " Both ends are included."}</p>
      <Problem error={run.error} />
      <ul aria-live="polite" className="mt-2">
        {run.data?.map((r, i) => (
          <li key={i}>
            {i + 1}. {names[i]}: <span className="numeric">P({low || "−∞"} ≤ X ≤ {high || "∞"}) = {r.probability.toFixed(6)}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}

function Sampling({ item, discrete, name }: { item: Request; discrete: boolean; name: string }) {
  const [size, setSize] = useState("1000");
  const [seed, setSeed] = useState("0");
  const run = useMutation({ mutationFn: () => analysis.sample(item.key, item.params, Number(size), Number(seed)) });
  const traces = useMemo(
    () => (run.data ? [{ type: "bar", x: run.data.histogram.x, y: run.data.histogram.y, width: discrete ? undefined : run.data.histogram.width, name: "sample" }] : []),
    [run.data, discrete],
  );
  return (
    <section>
      <Heading>Sampling{" "}<span className="text-sm font-normal text-muted-foreground">from the first distribution</span></Heading>
      <form className="flex flex-wrap items-end gap-3" onSubmit={(e) => { e.preventDefault(); run.mutate(); }}>
        <label className="font-medium">Sample size<Input type="number" min={1} max={100000} required value={size} onChange={(e) => setSize(e.target.value)} /></label>
        <label className="font-medium">Seed<Input type="number" min={0} required value={seed} onChange={(e) => setSeed(e.target.value)} /></label>
        <Button type="submit">Draw sample</Button>
      </form>
      <Problem error={run.error} />
      {run.data && (
        <div className="mt-3">
          <p className="numeric text-xs">n = {run.data.size} · mean {num(run.data.mean)} · sd {num(run.data.std)} · min {num(run.data.min)} · max {num(run.data.max)}</p>
          <p className="numeric mt-1 text-xs break-words text-muted-foreground">First values: {run.data.preview.map((v) => num(v, 3)).join(", ")}</p>
          <Plot label={`Histogram of ${run.data.size} draws from ${name}`} data={traces} x="value" y={discrete ? "share" : "share per unit"} height={240} />
        </div>
      )}
    </section>
  );
}
