import type { SettingsView } from "@/api/client";
import { useSettings } from "@/api/queries";
import { Page } from "@/components/shell/Page";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { TestTaskDialog } from "@/features/tasks/TestTaskDialog";
import { setTheme, useTheme } from "@/lib/theme";

const gib = (bytes: number) => `${+(bytes / 1024 ** 3).toFixed(2)} GiB`;

function Rows({ rows }: { rows: [string, string, string][] }) {
  return (
    <Table>
      <TableHeader>
        <TableRow><TableHead>Setting</TableHead><TableHead>Value</TableHead><TableHead>Environment variable</TableHead></TableRow>
      </TableHeader>
      <TableBody>
        {rows.map(([label, value, variable]) => (
          <TableRow key={variable}>
            <TableCell className="font-medium whitespace-nowrap">{label}</TableCell>
            <TableCell className="numeric text-xs break-all">{value}</TableCell>
            <TableCell className="numeric text-xs text-muted-foreground">{variable}</TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

function Backend({ settings }: { settings: SettingsView }) {
  const { limits } = settings;
  return (
    <>
      <TabsContent value="storage">
        <Rows rows={[
          ["Database", settings.database_path, "CLASSYRA_DATABASE_PATH"],
          ["Datasets", settings.dataset_root, "CLASSYRA_DATASET_ROOT"],
          ["Artifacts", settings.artifact_root, "CLASSYRA_ARTIFACT_ROOT"],
          ["Reports", settings.report_root, "CLASSYRA_REPORT_ROOT"],
        ]} />
      </TabsContent>
      <TabsContent value="limits">
        <p className="mb-3 text-muted-foreground">These apply to imports.</p>
        <Rows rows={[
          ["Upload size", gib(limits.max_upload_bytes), "CLASSYRA_MAX_UPLOAD_BYTES"],
          ["Expanded archive size", gib(limits.max_archive_expanded_bytes), "CLASSYRA_MAX_ARCHIVE_EXPANDED_BYTES"],
          ["Files in an archive", limits.max_archive_files.toLocaleString("en"), "CLASSYRA_MAX_ARCHIVE_FILES"],
          ["Pixels in an image", limits.max_image_pixels.toLocaleString("en"), "CLASSYRA_MAX_IMAGE_PIXELS"],
        ]} />
      </TabsContent>
      <TabsContent value="server">
        <Rows rows={[
          ["Host", settings.host, "CLASSYRA_HOST"],
          ["Port", String(settings.port), "CLASSYRA_PORT"],
          ["Tasks at once", String(limits.max_concurrent_tasks), "CLASSYRA_MAX_CONCURRENT_TASKS"],
          ["Compute device", settings.device, "CLASSYRA_DEVICE"],
        ]} />
        <section aria-labelledby="diagnostics" className="mt-6">
          <h2 id="diagnostics" className="font-display text-lg font-semibold">Task runner check</h2>
          <p className="mb-3 max-w-prose text-muted-foreground">A test task counts steps and computes nothing. Use it if runs stay queued. It appears under Background tasks on the Overview.</p>
          <TestTaskDialog />
        </section>
      </TabsContent>
    </>
  );
}

export function SettingsPage() {
  const settings = useSettings();
  const theme = useTheme();
  return (
    <Page title="Settings" crumbs={["Settings"]} lead="Backend values come from .env and are read at startup.">
      <Tabs defaultValue="storage">
        <TabsList>
          <TabsTrigger value="storage">Storage</TabsTrigger>
          <TabsTrigger value="limits">Limits</TabsTrigger>
          <TabsTrigger value="server">Server</TabsTrigger>
          <TabsTrigger value="appearance">Appearance</TabsTrigger>
        </TabsList>
        {settings.data && <Backend settings={settings.data} />}
        <TabsContent value="appearance">
          <div role="group" aria-label="Theme" className="flex gap-2">
            {(["light", "dark"] as const).map((option) => (
              <Button key={option} variant={theme === option ? "default" : "outline"} aria-pressed={theme === option} onClick={() => setTheme(option)}>
                {option === "light" ? "Chalk (light)" : "Graphite (dark)"}
              </Button>
            ))}
          </div>
        </TabsContent>
      </Tabs>
      {settings.isPending && <Skeleton className="mt-4 h-32" />}
      {settings.isError && <p role="alert" className="mt-4">Backend settings cannot be read: {settings.error.message}</p>}
    </Page>
  );
}
