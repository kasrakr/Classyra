import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { count } from "@/lib/format";
import { fixed, type Report } from "./api";
import { MetricList } from "./Metrics";

export function ReportView({ title, report }: { title: string; report: Report }) {
  const worst = [...report.per_class].sort((a, b) => b.support - a.support).slice(0, 50);
  const largest = report.confusion ? Math.max(1, ...report.confusion.flat()) : 1;
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-4">
      <p>
        {title}: <span className="numeric text-xs">{count(report.samples)} rows</span>
        {!!report.labels_without_positives && `. ${report.labels_without_positives} label(s) have no positive example here and are left out of averages.`}
      </p>
      <MetricList metrics={report.metrics} />
      {report.confusion && (
        <div className="min-w-0">
          <h3 className="font-semibold">Confusion matrix <span className="font-normal text-muted-foreground">(rows are true classes, columns are predictions)</span></h3>
          <Table>
            <TableHeader><TableRow><TableHead>True \ predicted</TableHead>{report.classes.map((c) => <TableHead key={c} className="text-right">{c}</TableHead>)}</TableRow></TableHeader>
            <TableBody>
              {report.confusion.map((row, i) => (
                <TableRow key={i}>
                  <TableCell className="font-medium">{report.classes[i]}</TableCell>
                  {row.map((value, j) => (
                    <TableCell key={j} className="numeric text-right text-xs" style={{ background: `color-mix(in srgb, var(--chart-1) ${Math.round((value / largest) * 35)}%, transparent)` }}>
                      {count(value)}
                    </TableCell>
                  ))}
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      )}
      <details>
        <summary className="cursor-pointer font-semibold">Per class{report.per_class.length > 50 && " (50 with most rows)"}</summary>
        <Table>
          <TableHeader><TableRow><TableHead>Class</TableHead><TableHead className="text-right">Rows</TableHead><TableHead className="text-right">Precision</TableHead><TableHead className="text-right">Recall</TableHead><TableHead className="text-right">F1</TableHead></TableRow></TableHeader>
          <TableBody>
            {worst.map((c) => (
              <TableRow key={c.name}>
                <TableCell>{c.name}</TableCell>
                {[count(c.support), fixed(c.precision), fixed(c.recall), fixed(c.f1)].map((v, i) => <TableCell key={i} className="numeric text-right text-xs">{v}</TableCell>)}
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </details>
    </div>
  );
}
