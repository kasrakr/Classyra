import { useQuery } from "@tanstack/react-query";
import { FileText } from "lucide-react";
import { Link } from "react-router";
import { Page } from "@/components/shell/Page";
import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/ui/empty-state";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Problem } from "@/features/analysis/shared";
import { records } from "@/features/experiments/api";
import { bytes, when } from "@/lib/format";

export function ReportsPage() {
  const reports = useQuery({ queryKey: ["reports"], queryFn: records.reports });
  return (
    <Page title="Reports" crumbs={["Reports"]} lead="Saved records of a run: its data, configuration, measured results and caveats.">
      <Problem error={reports.error} />
      {reports.isPending && <Skeleton className="h-40" />}
      {reports.data && !reports.data.length && (
        <EmptyState icon={FileText} title="No reports yet" action={<Button asChild size="sm"><Link to="/experiments">Choose a run</Link></Button>}>
          Open a run that has ended and choose “Make HTML and PDF report”.
        </EmptyState>
      )}
      {!!reports.data?.length && (
        <Table className="min-w-[40rem]">
          <TableHeader><TableRow><TableHead>Run</TableHead><TableHead>Model</TableHead><TableHead>Format</TableHead><TableHead>Made</TableHead><TableHead className="text-right">Size</TableHead><TableHead>File</TableHead></TableRow></TableHeader>
          <TableBody>
            {reports.data.map((r) => (
              <TableRow key={r.id}>
                <TableCell><Link className="underline" to={`/runs/${r.run_id}`}>{r.experiment_name}, {r.run_name || `run ${r.run_number}`}</Link></TableCell>
                <TableCell>{r.model_name}</TableCell>
                <TableCell>{r.format.toUpperCase()}</TableCell>
                <TableCell>{when(r.created_at)}</TableCell>
                <TableCell className="numeric text-right text-xs">{bytes(r.size_bytes)}</TableCell>
                <TableCell>
                  {r.available ? (
                    <span className="flex gap-3">
                      <a className="underline" href={records.artifactUrl(r.run_id, r.id, true)} target="_blank" rel="noreferrer">Open</a>
                      <a className="underline" href={records.artifactUrl(r.run_id, r.id)} download>Download</a>
                    </span>
                  ) : <span className="text-danger">Missing from disk</span>}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
    </Page>
  );
}
