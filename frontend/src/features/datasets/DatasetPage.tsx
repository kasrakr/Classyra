import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { api, type DatasetDetail, type SampleRow } from "@/api/client";
import { useDataset } from "@/api/queries";
import { DatasetNav } from "@/features/analysis/DatasetNav";
import { Page } from "@/components/shell/Page";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { bytes, count, when } from "@/lib/format";
import { RemoveDialog, RenameDialog } from "./ManageDialogs";
import { Distribution, Facts, StatusBadge, Warnings } from "./parts";

const PAGE = 24;
const labelText = (row: SampleRow) => Object.values(row.labels).map((l) => l.join(", "))[0] ?? "";

function Samples({ dataset }: { dataset: DatasetDetail }) {
  const [offset, setOffset] = useState(0);
  const [classId, setClassId] = useState<number | null>(null);
  const [open, setOpen] = useState<SampleRow | null>(null);
  const page = useQuery({
    queryKey: ["datasets", dataset.id, "samples", offset, classId],
    queryFn: ({ signal }) => api.samples(dataset.id, offset, PAGE, classId, signal),
  });
  const field = dataset.label_fields[0];
  const images = dataset.modality === "image";
  const columns = dataset.columns.map((c) => c.name).slice(0, 30);

  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-4">
      {field && (
        <div className="max-w-xs">
          <label htmlFor="filter" className="mb-1 block font-medium">Filter by {field.name}</label>
          <Select value={classId === null ? "all" : String(classId)} onValueChange={(v) => { setClassId(v === "all" ? null : Number(v)); setOffset(0); }}>
            <SelectTrigger id="filter"><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All</SelectItem>
              {field.classes.slice(0, 200).map((c) => <SelectItem key={c.id} value={String(c.id)}>{c.name} ({count(c.support)})</SelectItem>)}
            </SelectContent>
          </Select>
        </div>
      )}
      {page.isPending && <Skeleton className="h-64" />}
      {page.isError && <p role="alert">{page.error.message}</p>}
      {page.data && images && (
        dataset.status === "ready" ? (
          <ul className="grid grid-cols-[repeat(auto-fill,minmax(9rem,1fr))] gap-3">
            {page.data.items.map((row) => (
              <li key={row.id}>
                <button type="button" className="w-full cursor-pointer text-left" onClick={() => setOpen(row)}>
                  <img loading="lazy" src={api.sampleImageUrl(dataset.id, row.id, "thumb")} alt={`Inspect sample ${row.index + 1}, ${labelText(row)}`} className="aspect-square w-full border border-border bg-surface object-contain" />
                  <span className="block truncate text-xs">{labelText(row)}</span>
                </button>
              </li>
            ))}
          </ul>
        ) : (
          <p>The image files are not available, so samples cannot be shown.</p>
        )
      )}
      {page.data && !images && (
        <Table>
          <TableHeader><TableRow><TableHead>#</TableHead>{columns.map((c) => <TableHead key={c}>{c}</TableHead>)}</TableRow></TableHeader>
          <TableBody>
            {page.data.items.map((row) => (
              <TableRow key={row.id}>
                <TableCell className="numeric text-xs">{row.index + 1}</TableCell>
                {columns.map((c) => <TableCell key={c} className="max-w-xs truncate">{row.values?.[c] ?? <span className="text-muted-foreground">—</span>}</TableCell>)}
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
      {page.data && (
        <div className="flex items-center gap-3">
          <Button size="sm" variant="outline" disabled={offset === 0} onClick={() => setOffset(offset - PAGE)}>Previous</Button>
          <span className="numeric text-xs">{page.data.total ? offset + 1 : 0}–{offset + page.data.items.length} of {count(page.data.total)}</span>
          <Button size="sm" variant="outline" disabled={offset + PAGE >= page.data.total} onClick={() => setOffset(offset + PAGE)}>Next</Button>
        </div>
      )}
      <Inspector dataset={dataset} row={open} onClose={() => setOpen(null)} />
    </div>
  );
}

function Inspector({ dataset, row, onClose }: { dataset: DatasetDetail; row: SampleRow | null; onClose: () => void }) {
  const detail = useQuery({
    queryKey: ["datasets", dataset.id, "sample", row?.id],
    queryFn: ({ signal }) => api.sample(dataset.id, row!.id, signal),
    enabled: !!row,
  });
  const sample = detail.data;
  const instance = sample?.instance;
  const picture = (variant: "source" | "crop" | "mask", caption: string) => (
    <figure>
      <img src={api.sampleImageUrl(dataset.id, row!.id, variant)} alt={caption} className="max-h-80 w-full border border-border bg-canvas object-contain" />
      <figcaption className="text-xs text-muted-foreground">{caption}</figcaption>
    </figure>
  );
  return (
    <Dialog open={!!row} onOpenChange={(open) => !open && onClose()}>
      {row && (
        <DialogContent className="w-[min(880px,calc(100vw-32px))]" title={instance ? instance.category : labelText(row)} description={instance ? "Annotation inspector" : `Sample ${row.index + 1}`}>
          {!sample ? (
            <Skeleton className="mt-4 h-64" />
          ) : (
            <div className="mt-4 grid gap-4">
              <div className={`grid gap-3 ${instance ? "sm:grid-cols-3" : ""}`}>
                {picture("source", "Source image")}
                {instance && picture("crop", "Bounding-box crop")}
                {instance && (instance.mask_available ? picture("mask", "Mask-aware crop") : <p className="text-muted-foreground">No supported segmentation mask for this item.</p>)}
              </div>
              {instance ? (
                <>
                  <div>
                    <h3 className="font-semibold">Attributes</h3>
                    {instance.attributes.length ? (
                      <ul className="mt-1 flex flex-wrap gap-1">
                        {instance.attributes.map((a) => (
                          <li key={a.external_id}><Badge>{a.name} <span className="numeric">#{a.external_id}</span></Badge></li>
                        ))}
                      </ul>
                    ) : (
                      <p className="text-muted-foreground">None annotated.</p>
                    )}
                  </div>
                  <Facts
                    items={[
                      ["Category ID", instance.category_id],
                      ["Image ID (group key)", instance.image_id],
                      ["Annotation ID", instance.annotation_id],
                      ["Official split", sample.source_split],
                      ["Bounding box x, y, w, h", instance.bbox.join(", ")],
                      ["Segmentation points", instance.segmentation_points ?? "not a polygon"],
                      ["Crowd", instance.iscrowd ? "yes" : "no"],
                      ["File", sample.path],
                      ["Image license", instance.image_license ?? "not stated"],
                      ["Original URL", instance.original_url ?? "not stated"],
                    ]}
                  />
                </>
              ) : (
                <Facts items={[["Original path", sample.path], ["Size", `${String(sample.meta?.width)} × ${String(sample.meta?.height)}`], ["Predefined split", sample.source_split ?? "none"]]} />
              )}
            </div>
          )}
        </DialogContent>
      )}
    </Dialog>
  );
}

export function DatasetPage() {
  const { datasetId = "" } = useParams();
  const query = useDataset(datasetId);
  const navigate = useNavigate();
  if (query.isPending) return <Page title="Dataset" lead="Loading"><Skeleton className="h-64" /></Page>;
  if (query.isError) return <Page title="Dataset not available" lead={query.error.message} crumbs={["Datasets"]}><Button asChild variant="outline"><Link to="/datasets">Back to Datasets</Link></Button></Page>;
  const d = query.data;
  return (
    <Page
      title={d.name}
      crumbs={["Datasets", d.name]}
      lead={d.description || `${d.modality} · ${d.task_type} · ${count(d.sample_count)} samples`}
      actions={<div className="flex gap-2"><RenameDialog dataset={d} /><RemoveDialog dataset={d} onRemoved={() => navigate("/datasets")} /></div>}
    >
      {d.status !== "files_removed" && <DatasetNav datasetId={d.id} />}
      <div className="grid grid-cols-[minmax(0,1fr)] gap-5">
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge status={d.status} />
          {d.source === "synthetic" && <Badge variant="signal">Synthetic data</Badge>}
        </div>
        <Facts
          items={[
            ["Samples", count(d.sample_count)],
            ...(d.feature_count != null ? ([["Features", count(d.feature_count)]] as [string, number | string][]) : []),
            ["Task", d.task_type],
            ["Version", d.version],
            ["Fingerprint (SHA-256)", <span className="numeric text-xs break-all">{d.fingerprint}</span>],
            ["Location", <span className="numeric text-xs break-all">{d.storage_path} ({bytes(d.size_bytes)})</span>],
            ["Created", when(d.created_at)],
            ["Updated", when(d.updated_at)],
            ...(d.license_note ? ([["Source and license", d.license_note]] as [string, string][]) : []),
          ]}
        />
        <Warnings title="Warnings" items={d.warnings} />
        <Tabs defaultValue={d.status === "files_removed" ? "labels" : "samples"}>
          <TabsList>
            {d.status !== "files_removed" && <TabsTrigger value="samples">Samples</TabsTrigger>}
            <TabsTrigger value="labels">Labels</TabsTrigger>
            {d.columns.length > 0 && <TabsTrigger value="columns">Columns</TabsTrigger>}
          </TabsList>
          {d.status !== "files_removed" && <TabsContent value="samples"><Samples dataset={d} /></TabsContent>}
          <TabsContent value="labels">
            <div className="grid gap-6">
              {d.label_fields.map((field) => (
                <section key={field.id}>
                  <h2 className="mb-2 font-display text-lg font-semibold">{field.name} <span className="text-sm font-normal text-muted-foreground">({field.kind === "multi" ? "multilabel" : "one per sample"})</span></h2>
                  <Distribution data={field.classes.map((c) => [c.external_id == null ? c.name : `${c.name} #${c.external_id}`, c.support])} total={d.sample_count} />
                </section>
              ))}
            </div>
          </TabsContent>
          {d.columns.length > 0 && (
            <TabsContent value="columns">
              <Table>
                <TableHeader><TableRow><TableHead>Column</TableHead><TableHead>Type</TableHead><TableHead>Missing</TableHead><TableHead>Unique</TableHead></TableRow></TableHeader>
                <TableBody>
                  {d.columns.map((c) => (
                    <TableRow key={c.name}><TableCell className="font-medium">{c.name}</TableCell><TableCell>{c.type}</TableCell><TableCell className="numeric text-xs">{count(c.missing)}</TableCell><TableCell className="numeric text-xs">{count(c.unique)}</TableCell></TableRow>
                  ))}
                </TableBody>
              </Table>
            </TabsContent>
          )}
        </Tabs>
      </div>
    </Page>
  );
}
