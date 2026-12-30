import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useMemo, useState, type FormEvent } from "react";
import { Link, useParams } from "react-router";
import { toast } from "sonner";
import type { DatasetDetail } from "@/api/client";
import { useDataset } from "@/api/queries";
import { Plot } from "@/components/charts/Plot";
import { Page } from "@/components/shell/Page";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { count, when } from "@/lib/format";
import { analysis, type Part, type Split } from "./api";
import { PARTS } from "./ColumnStatistics";
import { DatasetNav } from "./DatasetNav";
import { Choice, Heading, Problem } from "./shared";

export function SplitPage() {
  const { datasetId = "" } = useParams();
  const dataset = useDataset(datasetId);
  const splits = useQuery({ queryKey: ["datasets", datasetId, "splits"], queryFn: () => analysis.splits(datasetId) });
  const [selected, setSelected] = useState<string | null>(null);
  const client = useQueryClient();
  const refresh = () => client.invalidateQueries({ queryKey: ["datasets", datasetId, "splits"] });
  const shown = splits.data?.find((s) => s.id === selected) ?? splits.data?.[0];

  return (
    <Page title="Task and split" crumbs={["Datasets", dataset.data?.name ?? "Dataset", "Split"]} lead="Decide what to predict and which rows are held back, before anything is learned from the data.">
      <DatasetNav datasetId={datasetId} />
      <Problem error={dataset.error ?? splits.error} />
      {!dataset.data || !splits.data ? (
        !dataset.isError && <Skeleton className="h-64" />
      ) : (
        <div className="grid grid-cols-[minmax(0,1fr)] gap-8">
          <NewSplit dataset={dataset.data} onCreated={(id) => { setSelected(id); void refresh(); }} />
          {!splits.data.length && <p>No split is saved yet. Preprocessing needs one.</p>}
          {shown && (
            <>
              <div className="max-w-md">
                <Choice id="saved" label="Saved splits" value={shown.id} onChange={setSelected} options={splits.data.map((s) => ({ value: s.id, label: `${s.name} · ${when(s.created_at)}` }))} />
              </div>
              <Summary split={shown} datasetId={datasetId} />
              <div>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => analysis.deleteSplit(shown.id).then(() => { setSelected(null); void refresh(); }, (e: Error) => toast.error("Not deleted", { description: e.message }))}
                >
                  Delete this split
                </Button>
              </div>
            </>
          )}
        </div>
      )}
    </Page>
  );
}

function NewSplit({ dataset, onCreated }: { dataset: DatasetDetail; onCreated: (id: string) => void }) {
  const fashionpedia = dataset.source === "fashionpedia";
  const tabular = dataset.modality !== "image";
  const predefined = fashionpedia || dataset.modality === "image";
  const [form, setForm] = useState({
    name: "Split 1",
    field: fashionpedia && dataset.task_type === "multilabel" ? "attributes" : dataset.label_fields[0]?.name ?? "",
    strategy: fashionpedia ? "predefined" : "stratified",
    train: "70", val: "15", test: "15", seed: "42", group_column: "none", folds: "0", keep_duplicates: true,
  });
  const set = (patch: Partial<typeof form>) => setForm({ ...form, ...patch });
  const total = Number(form.train) + Number(form.val) + Number(form.test);
  const create = useMutation({
    mutationFn: () =>
      analysis.createSplit(dataset.id, {
        name: form.name,
        field: form.field,
        strategy: form.strategy,
        ratios: [form.train, form.val, form.test].map((v) => Number(v) / 100),
        seed: Number(form.seed),
        folds: Number(form.folds),
        group_column: form.group_column === "none" ? null : form.group_column,
        keep_duplicates: form.keep_duplicates,
      }),
    onSuccess: (split) => onCreated(split.id),
  });
  const field = dataset.label_fields.find((f) => f.name === form.field);
  const task = field?.kind === "multi" ? "multilabel" : field?.classes.length === 2 ? "binary" : "multiclass";
  const strategies = [
    { value: "random", label: "Random", disabled: fashionpedia },
    { value: "stratified", label: "Stratified (keep class shares)", disabled: fashionpedia },
    { value: "group", label: "Group (keep groups together)" },
    { value: "stratified_group", label: "Stratified group" },
    ...(predefined ? [{ value: "predefined", label: fashionpedia ? "Official validation as test" : "The folders' own split" }] : []),
  ];

  return (
    <form className="grid gap-4 border border-border bg-surface p-4" onSubmit={(e: FormEvent) => { e.preventDefault(); create.mutate(); }}>
      <h2 className="font-display text-lg font-semibold">New split</h2>
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <label className="font-medium">Name<Input required maxLength={120} value={form.name} onChange={(e) => set({ name: e.target.value })} /></label>
        <div>
          <Choice id="field" label="Target" value={form.field} onChange={(field) => set({ field })} options={dataset.label_fields.map((f) => ({ value: f.name, label: f.name }))} />
          <p className="text-xs text-muted-foreground">{task} task, {field?.classes.length ?? 0} classes</p>
        </div>
        <Choice id="strategy" label="Strategy" value={form.strategy} onChange={(strategy) => set({ strategy })} options={strategies} />
        {tabular && (
          <Choice id="group" label="Group column" value={form.group_column} onChange={(group_column) => set({ group_column })} options={[{ value: "none", label: "None" }, ...dataset.columns.map((c) => ({ value: c.name, label: c.name }))]} />
        )}
        {(["train", "val", "test"] as const).map((part) => (
          <label key={part} className="font-medium">{PARTS[part]} %<Input type="number" min={part === "val" ? 0 : 1} max={100} required value={form[part]} onChange={(e) => set({ [part]: e.target.value })} /></label>
        ))}
        <label className="font-medium">Random seed<Input type="number" min={0} required value={form.seed} onChange={(e) => set({ seed: e.target.value })} /></label>
        <Choice id="folds" label="Cross-validation" value={form.folds} onChange={(folds) => set({ folds })} options={[{ value: "0", label: "None" }, ...[3, 5, 10].map((k) => ({ value: String(k), label: `${k} folds of the training part` }))]} />
      </div>
      {fashionpedia ? (
        <p>All instances of one source image always stay in the same part.</p>
      ) : (
        <label className="flex items-center gap-2">
          <input type="checkbox" className="accent-(--signal)" checked={form.keep_duplicates} onChange={(e) => set({ keep_duplicates: e.target.checked })} />
          Keep exact copies in the same part
        </label>
      )}
      {form.strategy === "predefined" && <p className="text-muted-foreground">The test part is already fixed by the dataset, so Test % does not change it. The other shares only apply to parts the dataset does not provide.</p>}
      {total !== 100 && <p className="text-danger">The three shares add up to {total}%, not 100%.</p>}
      <Problem error={create.error} />
      <div><Button type="submit" disabled={create.isPending || total !== 100}>{create.isPending ? "Splitting…" : "Create and save split"}</Button></div>
    </form>
  );
}

function Summary({ split, datasetId }: { split: Split; datasetId: string }) {
  const s = split.summary;
  const parts = (Object.keys(PARTS) as Part[]).filter((p) => s.parts[p].samples);
  const order = useMemo(
    () => s.classes.map((_, i) => i).sort((a, b) => parts.reduce((t, p) => t + s.parts[p].labels[b] - s.parts[p].labels[a], 0)).slice(0, 25),
    [split], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const traces = useMemo(
    () => parts.map((p) => ({ type: "bar", name: PARTS[p], x: order.map((i) => s.classes[i]), y: order.map((i) => (100 * s.parts[p].labels[i]) / s.parts[p].samples) })),
    [split], // eslint-disable-line react-hooks/exhaustive-deps
  );
  return (
    <section aria-labelledby="summary">
      <Heading><span id="summary">Split summary</span></Heading>
      <p className="mb-2">
        {split.config.strategy.replaceAll("_", " ")} split, seed {split.config.seed}
        {s.grouped_by ? `. Grouped by ${s.grouped_by}; no group is divided between parts.` : "."}
      </p>
      <Table>
        <TableHeader><TableRow><TableHead>Part</TableHead><TableHead>Samples</TableHead><TableHead>Share</TableHead><TableHead>Independent groups</TableHead></TableRow></TableHeader>
        <TableBody>
          {parts.map((p) => (
            <TableRow key={p}>
              <TableCell className="font-medium">{PARTS[p]}</TableCell>
              <TableCell className="numeric text-xs">{count(s.parts[p].samples)}</TableCell>
              <TableCell className="numeric text-xs">{((100 * s.parts[p].samples) / s.total).toFixed(1)}%</TableCell>
              <TableCell className="numeric text-xs">{count(s.parts[p].groups)}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      {s.folds.length > 0 && <p className="mt-2">Cross-validation folds (training rows): <span className="numeric text-xs">{s.folds.map(count).join(" · ")}</span></p>}
      {s.warnings.length > 0 && (
        <ul className="mt-3 border-l-2 border-warning pl-3">{s.warnings.map((w) => <li key={w}>{w}</li>)}</ul>
      )}
      <h3 className="mt-4 font-semibold">{s.field} share in each part{s.classes.length > 25 && " (25 most frequent classes)"}</h3>
      <Plot label="Class distribution in each part" data={traces} y="% of the part" layout={GROUPED} />
      <Table>
        <TableHeader><TableRow><TableHead>Class</TableHead>{parts.map((p) => <TableHead key={p} className="text-right">{PARTS[p]}</TableHead>)}</TableRow></TableHeader>
        <TableBody>
          {order.map((i) => (
            <TableRow key={i}>
              <TableCell>{s.classes[i]}</TableCell>
              {parts.map((p) => <TableCell key={p} className="numeric text-right text-xs">{count(s.parts[p].labels[i])}</TableCell>)}
            </TableRow>
          ))}
        </TableBody>
      </Table>
      <p className="mt-3"><Link className="underline" to={`/datasets/${datasetId}/prepare`}>Set up preprocessing for this split</Link></p>
    </section>
  );
}

const GROUPED = { barmode: "group", xaxis: { type: "category", automargin: true } };
