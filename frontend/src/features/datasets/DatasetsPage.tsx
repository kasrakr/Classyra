import { useQueryClient } from "@tanstack/react-query";
import { Database } from "lucide-react";
import { Link } from "react-router";
import { toast } from "sonner";
import { api } from "@/api/client";
import { useDatasets, useFashionpedia, useImports } from "@/api/queries";
import { Page } from "@/components/shell/Page";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/ui/empty-state";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { bytes, plural, when } from "@/lib/format";
import { RemoveDialog, RenameDialog } from "./ManageDialogs";
import { MODALITY, StatusBadge } from "./parts";

function Fashionpedia() {
  const status = useFashionpedia().data;
  if (!status) return null;
  const imported = status.dataset_ids.length > 0;
  return (
    <section aria-labelledby="fp" className="flex flex-wrap items-center justify-between gap-4 border border-border bg-surface p-4">
      <div>
        <h2 id="fp" className="flex items-center gap-2 font-display text-lg font-semibold">
          Fashionpedia preset
          <Badge variant={imported ? "success" : "neutral"}>{(imported ? "imported" : status.state).replaceAll("_", " ")}</Badge>
        </h2>
        <p className="text-muted-foreground">
          {status.found.length ? `Found in the inbox: ${status.found.join(", ")}.` : "No Fashionpedia files are on this computer yet."}
        </p>
      </div>
      <Button asChild variant="outline">
        <Link to="/datasets/import?source=fashionpedia">{status.state === "ready_to_import" || imported ? "Import" : "Setup instructions"}</Link>
      </Button>
    </section>
  );
}

function Unfinished() {
  const imports = useImports();
  const client = useQueryClient();
  if (!imports.data?.length) return null;
  return (
    <section aria-labelledby="unfinished">
      <h2 id="unfinished" className="mb-1 font-display text-lg font-semibold">Unfinished imports</h2>
      <p className="text-muted-foreground">These are not datasets yet.</p>
      <ul>
        {imports.data.map((item) => (
          <li key={item.id} className="flex flex-wrap items-center gap-3 border-b border-border py-2">
            <span className="font-medium">{MODALITY[item.modality]}</span>
            <span className="text-muted-foreground">{item.files[0]?.name ?? "Inbox files"} · {when(item.created_at)}</span>
            <span className="ml-auto flex gap-2">
              {item.files.every((f) => f.received) && (
                <Button asChild size="sm" variant="outline"><Link to={`/datasets/import?resume=${item.id}`}>Resume</Link></Button>
              )}
              <Button
                size="sm"
                variant="ghost"
                onClick={() =>
                  api.discardImport(item.id).then(
                    () => client.invalidateQueries({ queryKey: ["imports"] }),
                    (error: Error) => toast.error("Could not discard", { description: error.message }),
                  )
                }
              >
                Discard
              </Button>
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}

export function DatasetsPage() {
  const datasets = useDatasets();
  return (
    <Page
      title="Datasets"
      crumbs={["Datasets"]}
      lead="Every dataset here was validated, fingerprinted and registered on this computer."
      actions={
        <div className="flex flex-wrap gap-2">
          <Button asChild><Link to="/datasets/import">Import dataset</Link></Button>
          <Button asChild variant="outline"><Link to="/datasets/synthetic">Generate synthetic data</Link></Button>
        </div>
      }
    >
      <div className="grid grid-cols-[minmax(0,1fr)] gap-8">
        <Fashionpedia />
        {datasets.isPending && <Skeleton className="h-40" />}
        {datasets.isError && <p role="alert">The catalog cannot be read: {datasets.error.message}</p>}
        {datasets.data && !datasets.data.items.length && (
          <EmptyState icon={Database} title="No datasets yet" action={<Button asChild variant="outline"><Link to="/datasets/import">Import your first dataset</Link></Button>}>
            Import a table, text or image folders, set up Fashionpedia, or generate synthetic data.
          </EmptyState>
        )}
        {!!datasets.data?.items.length && (
          <Table className="min-w-[64rem]">
            <TableHeader>
              <TableRow>
                <TableHead>Dataset</TableHead><TableHead>Type</TableHead><TableHead>Size</TableHead><TableHead>Status</TableHead><TableHead>Location and fingerprint</TableHead><TableHead>Created / updated</TableHead><TableHead><span className="sr-only">Actions</span></TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {datasets.data.items.map((d) => (
                <TableRow key={d.id}>
                  <TableCell className="max-w-60">
                    <Link to={`/datasets/${d.id}`} className="font-medium underline underline-offset-2">{d.name}</Link>
                    {d.source === "synthetic" && <Badge variant="signal" className="ml-2">Synthetic</Badge>}
                    {d.description && <div className="truncate text-muted-foreground">{d.description}</div>}
                  </TableCell>
                  <TableCell>{MODALITY[d.source === "fashionpedia" ? "fashionpedia" : d.modality]}<div className="text-muted-foreground">{d.task_type}</div></TableCell>
                  <TableCell className="whitespace-nowrap">
                    {plural(d.sample_count, "sample")}
                    <div className="text-muted-foreground">{d.feature_count != null && `${plural(d.feature_count, "feature")} · `}{plural(d.class_count, "class", "classes")}</div>
                  </TableCell>
                  <TableCell>
                    <StatusBadge status={d.status} />
                    {d.warning_count > 0 && <div className="text-xs text-warning">{d.warning_count} warning{d.warning_count > 1 ? "s" : ""}</div>}
                  </TableCell>
                  <TableCell className="numeric max-w-56 text-xs">
                    <div className="truncate" title={d.storage_path}>{d.storage_path}</div>
                    <div title={d.fingerprint}>v{d.version} · {d.fingerprint.slice(0, 12)} · {bytes(d.size_bytes)}</div>
                  </TableCell>
                  <TableCell className="whitespace-nowrap text-xs">{when(d.created_at)}<div>{when(d.updated_at)}</div></TableCell>
                  <TableCell>
                    <div className="flex justify-end gap-1">
                      <Button asChild size="sm" variant="outline"><Link to={`/datasets/${d.id}`}>Inspect</Link></Button>
                      <RenameDialog dataset={d} />
                      <RemoveDialog dataset={d} />
                    </div>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
        <Unfinished />
      </div>
    </Page>
  );
}
