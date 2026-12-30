import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, ExternalLink, FileText, FolderOpen, Image, Shirt, Table2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useNavigate, useSearchParams } from "react-router";
import { toast } from "sonner";
import { api, type ImportConfig, type ImportDetail, type Modality } from "@/api/client";
import { useFashionpedia, useTask } from "@/api/queries";
import { Page } from "@/components/shell/Page";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { MercuryUpload, type MercuryStatus } from "@/components/ui/mercury-upload";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { bytes, count } from "@/lib/format";
import { cn } from "@/lib/utils";
import { Distribution, Facts, TaskProgress, Warnings } from "./parts";
import { picked, useTransfer, type Picked } from "./useTransfer";

const STEPS = ["Source", "Files", "Validate", "Configure", "Preview", "Register"];

const SOURCES: { id: Modality; name: string; icon: typeof Table2; text: string }[] = [
  { id: "tabular", name: "Tabular", icon: Table2, text: "A CSV, Excel .xlsx or Parquet table with one row per example." },
  { id: "text", name: "Text", icon: FileText, text: "CSV, JSON or JSON Lines with a text field and labels." },
  { id: "image", name: "Images", icon: Image, text: "A ZIP or a folder where each class has its own folder." },
  { id: "fashionpedia", name: "Fashionpedia", icon: Shirt, text: "Official clothing images and annotations from your inbox folder." },
];

const FILE_RULES: Record<string, { accept: string; hint: string }> = {
  tabular: { accept: ".csv,.xlsx,.parquet", hint: "One .csv, .xlsx or .parquet file" },
  text: { accept: ".csv,.json,.jsonl", hint: "One .csv, .json or .jsonl file" },
  image: { accept: ".zip", hint: "One .zip archive: a folder for each class, or images with a manifest.csv" },
};

const EMPTY_CONFIG: ImportConfig = {
  task_type: null,
  target_columns: [],
  text_columns: [],
  delimiter: null,
  include_parts: false,
  include_crowd: false,
  min_attribute_support: 0,
};

type Draft = {
  step: number;
  modality: Modality | null;
  importId: string | null;
  inspectTask: string | null;
  registerTask: string | null;
  config: ImportConfig;
  name: string;
  description: string;
};

const EMPTY: Draft = { step: 0, modality: null, importId: null, inspectTask: null, registerTask: null, config: EMPTY_CONFIG, name: "", description: "" };
const KEY = "classyra.import";

function load(): Draft {
  try {
    return { ...EMPTY, ...JSON.parse(sessionStorage.getItem(KEY) ?? "{}") };
  } catch {
    return EMPTY;
  }
}

/** Selections live here, above the steps, so moving back and forth keeps them. */
function useDraft() {
  const [params] = useSearchParams();
  const [draft, setDraft] = useState<Draft>(() => {
    const source = params.get("source") as Modality | null;
    const resume = params.get("resume");
    const stored = load();
    if (source && SOURCES.some((s) => s.id === source)) return { ...EMPTY, modality: source, step: 1 };
    if (resume && resume !== stored.importId) return { ...EMPTY, importId: resume, step: 2 };
    return stored;
  });
  useEffect(() => {
    try {
      sessionStorage.setItem(KEY, JSON.stringify(draft));
    } catch {
      // Without storage the wizard still works; a refresh starts it again.
    }
  }, [draft]);
  return [draft, (patch: Partial<Draft>) => setDraft((d) => ({ ...d, ...patch })), () => setDraft(EMPTY)] as const;
}

export function ImportWizard() {
  const [draft, update, clear] = useDraft();
  const navigate = useNavigate();
  const client = useQueryClient();
  const transfer = useTransfer();
  const files = useRef<Picked[]>([]);
  const [chosen, setChosen] = useState<{ name: string; size: string } | null>(null);
  const [pickError, setPickError] = useState<string | null>(null);

  const inspect = useTask(draft.inspectTask);
  const register = useTask(draft.registerTask);
  const detail = useQuery({
    queryKey: ["imports", draft.importId, draft.inspectTask, inspect.data?.state],
    queryFn: ({ signal }) => api.importDetail(draft.importId!, signal),
    enabled: !!draft.importId,
    retry: false,
  });
  const report = detail.data?.report ?? null;
  const modality = draft.modality ?? detail.data?.session.modality ?? null;
  const inspecting = !!draft.inspectTask && !["succeeded", "failed", "cancelled", "interrupted"].includes(inspect.data?.state ?? "queued");
  const inspectFailed = inspect.data && ["failed", "cancelled", "interrupted"].includes(inspect.data.state);
  const validated = !!report && !inspecting && !transfer.sending;

  const preview = useQuery({
    queryKey: ["preview", draft.importId, draft.config],
    queryFn: ({ signal }) => api.previewImport(draft.importId!, draft.config, signal),
    enabled: !!draft.importId && validated && draft.step >= 3,
    retry: false,
  });

  useEffect(() => {
    if (register.data?.state === "succeeded" && register.data.result_ref) {
      const id = register.data.result_ref;
      clear();
      void client.invalidateQueries({ queryKey: ["datasets"] });
      void client.invalidateQueries({ queryKey: ["summary"] });
      navigate(`/datasets/${id}`);
    }
  }, [register.data, clear, client, navigate]);

  function discard(patch: Partial<Draft> = {}) {
    transfer.reset();
    if (draft.inspectTask && inspecting) void api.cancelTask(draft.inspectTask).catch(() => undefined);
    else if (draft.importId) void api.discardImport(draft.importId).catch(() => undefined);
    update({ importId: null, inspectTask: null, registerTask: null, config: EMPTY_CONFIG, ...patch });
  }

  function clearFiles() {
    files.current = [];
    setChosen(null);
    setPickError(null);
  }

  function start(list: Picked[]) {
    const total = list.reduce((sum, f) => sum + f.file.size, 0);
    files.current = list;
    setPickError(null);
    const folder = list.length > 1 ? list[0].path.split("/")[0] : list[0].path;
    setChosen({ name: folder, size: list.length > 1 ? `${count(list.length)} files · ${bytes(total)}` : bytes(total) });
    if (draft.importId) discard();
    update({ name: draft.name || folder.replace(/\.[^.]+$/, "") });
    void transfer.send(modality!, list, (importId) => update({ importId }), (inspectTask) => update({ inspectTask }));
  }

  function onFiles(list: File[]) {
    if (list.length > 1) return setPickError("Drop a single file. For a folder of images, use “Choose a folder”.");
    const allowed = FILE_RULES[modality!].accept.split(",");
    if (!allowed.some((ext) => list[0].name.toLowerCase().endsWith(ext))) {
      return setPickError(`“${list[0].name}” is not accepted. ${FILE_RULES[modality!].hint}.`);
    }
    start(picked(list));
  }

  async function reinspect(sheet: string | null) {
    try {
      const task = await api.inspectImport(draft.importId!, sheet);
      update({ inspectTask: task.task_id, config: EMPTY_CONFIG });
    } catch (error) {
      toast.error("Could not validate again", { description: (error as Error).message });
    }
  }

  async function submit() {
    try {
      const task = await api.registerImport(draft.importId!, draft.name, draft.description, draft.config);
      update({ registerTask: task.task_id });
    } catch (error) {
      toast.error("Could not register", { description: (error as Error).message });
    }
  }

  const errors = preview.data?.errors ?? [];
  const configured = validated && !!preview.data && !errors.length;
  const registering = !!draft.registerTask && !["failed", "cancelled", "interrupted"].includes(register.data?.state ?? "queued");
  const reachable = [true, !!modality, validated, validated && !report?.errors.length, configured, configured];
  const step = draft.step;

  let status: MercuryStatus = "idle";
  let stage = "";
  let problem: string | null = pickError;
  if (transfer.sending) [status, stage] = ["sending", "Receiving file"];
  else if (transfer.error) [status, problem] = ["error", transfer.error];
  else if (inspecting) [status, stage] = ["processing", inspect.data?.progress.stage ?? "Waiting to validate"];
  else if (inspectFailed) [status, problem] = ["error", inspect.data?.error?.detail ?? "Validation was cancelled."];
  else if (validated) [status, stage] = ["done", report.errors.length ? "Checked: problems found" : "Received and validated"];
  const shownFile = chosen ?? (detail.data?.session.files[0] ? { name: detail.data.session.files[0].name, size: bytes(detail.data.session.files[0].size_bytes) } : null);
  const counted = inspecting && inspect.data?.progress.total ? inspect.data.progress : null;

  return (
    <Page title="Import a dataset" crumbs={["Datasets", "Import"]} lead="Nothing appears in the catalog until it has been validated and registered.">
      <ol className="mb-6 flex flex-wrap gap-x-5 gap-y-2" aria-label="Import progress">
        {STEPS.map((label, index) => (
          <li key={label}>
            <button
              type="button"
              disabled={!reachable[index] || registering}
              aria-current={index === step ? "step" : undefined}
              onClick={() => update({ step: index })}
              className={cn("flex cursor-pointer items-center gap-2 border-b-2 pb-1 disabled:cursor-default disabled:opacity-50", index === step ? "border-signal font-medium" : "border-transparent")}
            >
              <span className="numeric grid size-5 place-items-center border border-input text-[11px]">
                {index < step ? <Check className="size-3" aria-hidden /> : index + 1}
              </span>
              {label}
            </button>
          </li>
        ))}
      </ol>

      {draft.importId && detail.isError && (
        <div role="alert" className="mb-4">
          This unfinished import no longer exists. <Button variant="outline" size="sm" onClick={() => { clearFiles(); transfer.reset(); update(EMPTY); }}>Start again</Button>
        </div>
      )}

      {step === 0 && (
        <div className="grid gap-px border border-border bg-hairline sm:grid-cols-2">
          {SOURCES.map(({ id, name, icon: Icon, text }) => (
            <button
              key={id}
              type="button"
              aria-pressed={modality === id}
              className={cn("cursor-pointer p-5 text-left", modality === id ? "bg-surface outline-2 -outline-offset-2 outline-signal" : "bg-canvas hover:bg-surface")}
              onClick={() => {
                if (modality !== id) {
                  clearFiles();
                  discard({ modality: id, name: "", step: 1 });
                } else update({ step: 1 });
              }}
            >
              <Icon className="size-5" aria-hidden />
              <span className="mt-2 block font-display text-lg font-semibold">{name}</span>
              <span className="text-muted-foreground">{text}</span>
            </button>
          ))}
        </div>
      )}

      {step === 1 && modality && modality !== "fashionpedia" && (
        <div className="grid gap-4 lg:grid-cols-[460px_1fr] lg:items-start">
          <MercuryUpload
            status={status}
            progress={transfer.total ? transfer.sent / transfer.total : 0}
            stage={counted ? `${stage} · ${count(counted.current ?? 0)} of ${count(counted.total!)} ${counted.unit}` : stage}
            file={status === "idle" ? null : shownFile}
            {...FILE_RULES[modality]}
            error={problem}
            onFiles={onFiles}
            onRetry={() => (files.current.length ? start(files.current) : void reinspect(null))}
            onReset={() => {
              clearFiles();
              discard();
            }}
          />
          {modality === "image" && <FolderPicker disabled={status === "sending" || status === "processing"} onPick={(list) => start(picked(list))} />}
        </div>
      )}

      {step === 1 && modality === "fashionpedia" && (
        <FashionpediaSource
          task={inspect.data}
          busy={inspecting}
          validated={validated}
          onValidate={async () => {
            try {
              discard();
              const session = await api.createImport("fashionpedia", []);
              const task = await api.inspectImport(session.id, null);
              update({ importId: session.id, inspectTask: task.task_id, name: draft.name || "Fashionpedia" });
            } catch (error) {
              toast.error("Could not start validation", { description: (error as Error).message });
            }
          }}
        />
      )}

      {step === 2 && (validated ? <Detected report={report} onSheet={reinspect} /> : <><TaskProgress task={inspect.data} />{!inspecting && !report && draft.importId && <Button className="mt-2" onClick={() => reinspect(null)}>Validate</Button>}</>)}

      {step === 3 && validated && (
        <div className="grid max-w-2xl gap-5">
          <Configure modality={modality!} report={report} config={draft.config} onChange={(config) => update({ config })} />
          {preview.isFetching && <p>Checking this choice…</p>}
          {preview.isError && <p role="alert" className="text-danger">{preview.error.message}</p>}
          <Warnings title="Fix before continuing" items={errors} tone="danger" />
          <Warnings title="Worth knowing" items={preview.data?.warnings ?? []} />
        </div>
      )}

      {step === 4 && validated && (preview.data ? <Preview importId={draft.importId!} data={preview.data} /> : <Skeleton className="h-64" />)}

      {step === 5 && validated && (
        <form
          className="grid max-w-xl gap-4"
          onSubmit={(event) => {
            event.preventDefault();
            void submit();
          }}
        >
          <div>
            <label htmlFor="name" className="mb-1 block font-medium">Name</label>
            <Input id="name" required maxLength={120} value={draft.name} onChange={(event) => update({ name: event.target.value })} />
          </div>
          <div>
            <label htmlFor="description" className="mb-1 block font-medium">Description (optional)</label>
            <textarea id="description" maxLength={2000} rows={3} value={draft.description} onChange={(event) => update({ description: event.target.value })} className="w-full rounded-md border border-input bg-surface px-3 py-2" />
          </div>
          <p className="text-muted-foreground">
            {count(preview.data?.labeled ?? 0)} labeled samples will be indexed and fingerprinted.
          </p>
          <TaskProgress task={draft.registerTask ? register.data : undefined} />
          <Button type="submit" disabled={!draft.name.trim() || registering || !configured}>
            {registering ? "Registering…" : "Register dataset"}
          </Button>
        </form>
      )}

      <div className="mt-8 flex flex-wrap gap-2 border-t border-border pt-4">
        <Button variant="outline" disabled={step === 0 || registering} onClick={() => update({ step: step - 1 })}>Back</Button>
        {step < 5 && step > 0 && (
          <Button disabled={!reachable[step + 1]} onClick={() => update({ step: step + 1 })}>Next</Button>
        )}
        <Button
          variant="ghost"
          className="ml-auto"
          disabled={registering}
          onClick={() => {
            discard();
            clearFiles();
            clear();
            navigate("/datasets");
          }}
        >
          Discard import
        </Button>
      </div>
    </Page>
  );
}

function FolderPicker({ disabled, onPick }: { disabled: boolean; onPick: (files: File[]) => void }) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <div className="border border-dashed border-input p-5">
      <h2 className="font-semibold">Or import a folder</h2>
      <p className="mb-3 max-w-prose text-muted-foreground">
        Choose the folder that contains your class folders, such as <span className="numeric text-xs">pets/cat/1.jpg</span>, or images with a <span className="numeric text-xs">manifest.csv</span> listing each file and label (split is optional). The browser copies each file into Classyra; folders cannot be dropped onto the control.
      </p>
      <input
        ref={(node) => {
          input.current = node;
          node?.setAttribute("webkitdirectory", "");
        }}
        type="file"
        multiple
        className="hidden"
        data-testid="folder-input"
        onChange={(event) => {
          const list = Array.from(event.target.files ?? []);
          if (list.length) onPick(list);
          event.target.value = "";
        }}
      />
      <Button variant="outline" disabled={disabled} onClick={() => input.current?.click()}>
        <FolderOpen aria-hidden />
        Choose a folder
      </Button>
    </div>
  );
}

function FashionpediaSource(props: { task: Parameters<typeof TaskProgress>[0]["task"]; busy: boolean; validated: boolean; onValidate: () => void }) {
  const status = useFashionpedia();
  if (status.isPending) return <Skeleton className="h-40" />;
  if (status.isError) return <p role="alert">{status.error.message}</p>;
  const data = status.data;
  const ready = data.state === "ready_to_import" || data.state === "imported";
  return (
    <div className="grid max-w-3xl gap-4">
      <div className="flex items-center gap-2">
        <h2 className="font-display text-lg font-semibold">Local files</h2>
        <Badge variant={ready ? "success" : data.state === "invalid" ? "danger" : "warning"}>{data.state.replaceAll("_", " ")}</Badge>
      </div>
      <ol className="list-decimal pl-5">
        <li>
          Open the{" "}
          <a className="underline" href={data.source_url} target="_blank" rel="noreferrer">
            official download page<ExternalLink className="ml-1 inline size-3" aria-hidden />
          </a>{" "}
          and download the train and val/test images and both <span className="numeric text-xs">instances_attributes</span> files.
        </li>
        <li>
          Put them, without unzipping, in <span className="numeric text-xs break-all">{data.inbox_path}</span>
        </li>
        <li>Validate them here. The annotation files are large, so allow a few minutes and several GB of memory.</li>
      </ol>
      <Facts items={[["Found", data.found.join(", ") || "Nothing yet"], ["Missing", data.missing.join(", ") || "Nothing"]]} />
      <Warnings title="Problems" items={data.problems} tone="danger" />
      <p className="text-xs text-muted-foreground">{data.license_note}</p>
      <TaskProgress task={props.task} />
      <div>
        <Button disabled={!ready || props.busy} onClick={props.onValidate}>
          {props.busy ? "Validating…" : props.validated ? "Validate again" : "Validate files"}
        </Button>
      </div>
    </div>
  );
}

function Detected({ report, onSheet }: { report: NonNullable<ImportDetail["report"]>; onSheet: (sheet: string) => void }) {
  const sheets = (report.source?.sheets as string[] | undefined) ?? [];
  const info = report.fashionpedia;
  return (
    <div className="grid gap-4">
      <Warnings title="This data cannot be registered" items={report.errors} tone="danger" />
      <Warnings title="Warnings" items={report.warnings} />
      {sheets.length > 1 && (
        <div className="max-w-xs">
          <label htmlFor="sheet" className="mb-1 block font-medium">Worksheet</label>
          <Select value={report.source?.sheet as string} onValueChange={onSheet}>
            <SelectTrigger id="sheet"><SelectValue /></SelectTrigger>
            <SelectContent>{sheets.map((s) => <SelectItem key={s} value={s}>{s}</SelectItem>)}</SelectContent>
          </Select>
        </div>
      )}
      {report.profile && (
        <>
          <Facts items={[["Rows", count(report.profile.rows)], ["Columns", count(report.profile.columns.length)], ["Duplicate rows", count(report.profile.duplicate_rows)], ["Format", String(report.source?.format)]]} />
          <Table>
            <TableHeader>
              <TableRow><TableHead>Column</TableHead><TableHead>Type</TableHead><TableHead>Missing</TableHead><TableHead>Unique</TableHead><TableHead>Examples</TableHead></TableRow>
            </TableHeader>
            <TableBody>
              {report.profile.columns.map((column) => (
                <TableRow key={column.name}>
                  <TableCell className="font-medium">{column.name} {column.constant && <Badge variant="warning">constant</Badge>}</TableCell>
                  <TableCell>{column.type}</TableCell>
                  <TableCell className="numeric text-xs">{count(column.missing)}</TableCell>
                  <TableCell className="numeric text-xs">{count(column.unique)}</TableCell>
                  <TableCell className="max-w-md truncate text-muted-foreground">{column.examples.join(" · ")}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </>
      )}
      {report.class_counts && (
        <>
          <p>{count(report.image_count ?? 0)} readable images in {Object.keys(report.class_counts).length} {report.manifest ? <>classes, labelled by <span className="numeric text-xs">{report.manifest}</span></> : "class folders"}.</p>
          <Distribution data={Object.entries(report.class_counts)} total={report.image_count ?? undefined} />
        </>
      )}
      {info && (
        <>
          <Facts
            items={[
              ["Annotation format", "COCO-style instances with attribute IDs"],
              ["Splits", info.splits.join(", ")],
              ["Usable annotations", count(info.annotations)],
              ["Images referenced", count(info.images)],
              ["Images opened as a check", count(info.images_checked)],
              ["Categories", count(info.categories.length)],
              ["Attributes used", `${count(info.attributes_used)} of ${count(info.attribute_count)}`],
              ["Without attributes", count(info.without_attributes)],
              ["Crowd annotations", count(info.crowd)],
            ]}
          />
          <Table>
            <TableHeader><TableRow><TableHead>ID</TableHead><TableHead>Category</TableHead><TableHead>Group</TableHead><TableHead>Kind</TableHead><TableHead className="text-right">Annotations</TableHead></TableRow></TableHeader>
            <TableBody>
              {info.categories.map((category) => (
                <TableRow key={category.external_id}>
                  <TableCell className="numeric text-xs">{category.external_id}</TableCell>
                  <TableCell>{category.name}</TableCell>
                  <TableCell>{category.supercategory}</TableCell>
                  <TableCell>{category.part ? "Part or detail" : "Main garment"}</TableCell>
                  <TableCell className="numeric text-right text-xs">{count(category.support)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </>
      )}
    </div>
  );
}

function Checks({ legend, options, value, onChange }: { legend: string; options: string[]; value: string[]; onChange: (v: string[]) => void }) {
  return (
    <fieldset>
      <legend className="mb-1 font-medium">{legend}</legend>
      <div className="flex max-h-48 flex-wrap gap-x-5 gap-y-1 overflow-auto">
        {options.map((option) => (
          <label key={option} className="flex items-center gap-1.5">
            <input type="checkbox" className="accent-(--signal)" checked={value.includes(option)} onChange={(event) => onChange(event.target.checked ? [...value, option] : value.filter((v) => v !== option))} />
            {option}
          </label>
        ))}
      </div>
    </fieldset>
  );
}

function Configure({ modality, report, config, onChange }: { modality: Modality; report: NonNullable<ImportDetail["report"]>; config: ImportConfig; onChange: (c: ImportConfig) => void }) {
  const set = (patch: Partial<ImportConfig>) => onChange({ ...config, ...patch });
  const columns = report.profile?.columns.map((c) => c.name) ?? [];
  const candidate = report.profile?.candidate_labels[0];
  const isList = report.profile?.columns.find((c) => c.name === config.target_columns[0])?.type === "list";

  // A sensible starting point, which the user can change.
  useEffect(() => {
    if (config.task_type) return;
    if (modality === "fashionpedia") set({ task_type: "multiclass" });
    else if (report.profile) {
      const column = report.profile.columns.find((c) => c.name === candidate);
      set({
        task_type: column?.type === "list" ? "multilabel" : column?.unique === 2 ? "binary" : "multiclass",
        target_columns: candidate ? [candidate] : [],
        text_columns: modality === "text" ? report.profile.text_candidates.filter((c) => c !== candidate).slice(0, 1) : [],
      });
    }
  });

  if (modality === "image") {
    const classes = Object.keys(report.class_counts ?? {}).length;
    return (
      <p>
        {report.manifest ? "Labels come from the manifest." : "Each class folder is one label."} With {classes} classes this is a <strong>{classes === 2 ? "binary" : "multiclass"}</strong> task. There is nothing else to choose.
      </p>
    );
  }
  if (modality === "fashionpedia") {
    return (
      <>
        <fieldset className="grid gap-1">
          <legend className="mb-1 font-medium">Primary target</legend>
          {([["multiclass", "Main clothing category (multiclass)"], ["multilabel", "Fine-grained attributes (multilabel)"]] as const).map(([value, label]) => (
            <label key={value} className="flex items-center gap-2">
              <input type="radio" name="target" className="accent-(--signal)" checked={config.task_type === value} onChange={() => set({ task_type: value })} />
              {label}
            </label>
          ))}
          <p className="text-muted-foreground">Both are stored either way. Every item keeps its source image ID, so later splits keep one image together.</p>
        </fieldset>
        <label className="flex items-start gap-2">
          <input type="checkbox" className="mt-1 accent-(--signal)" checked={config.include_parts} onChange={(e) => set({ include_parts: e.target.checked })} />
          <span>Include garment parts, closures and decorations (collar, zipper, bead…) as samples</span>
        </label>
        <label className="flex items-start gap-2">
          <input type="checkbox" className="mt-1 accent-(--signal)" checked={config.include_crowd} onChange={(e) => set({ include_crowd: e.target.checked })} />
          <span>Include crowd annotations</span>
        </label>
        <div className="max-w-xs">
          <label htmlFor="min-support" className="mb-1 block font-medium">Smallest attribute to keep</label>
          <Input id="min-support" type="number" min={0} value={config.min_attribute_support ?? 0} onChange={(e) => set({ min_attribute_support: Math.max(0, Math.floor(Number(e.target.value) || 0)) })} />
          <p className="mt-1 text-muted-foreground">Attributes with fewer official training instances than this are left out. 0 keeps all.</p>
        </div>
      </>
    );
  }

  const several = config.task_type === "multilabel" && config.target_columns.length > 1;
  return (
    <>
      {modality === "text" && <Checks legend="Text column(s)" options={columns} value={config.text_columns} onChange={(text_columns) => set({ text_columns })} />}
      <div className="max-w-xs">
        <label htmlFor="task" className="mb-1 block font-medium">Task type</label>
        <Select value={config.task_type ?? ""} onValueChange={(v) => set({ task_type: v as ImportConfig["task_type"], target_columns: config.target_columns.slice(0, 1), delimiter: null })}>
          <SelectTrigger id="task"><SelectValue placeholder="Choose" /></SelectTrigger>
          <SelectContent>
            <SelectItem value="binary">Binary: one of 2 classes</SelectItem>
            <SelectItem value="multiclass">Multiclass: one of many</SelectItem>
            <SelectItem value="multilabel">Multilabel: any number</SelectItem>
          </SelectContent>
        </Select>
      </div>
      {config.task_type === "multilabel" ? (
        <>
          <Checks legend="Target: one column holding lists, or several 0/1 columns" options={columns} value={config.target_columns} onChange={(target_columns) => set({ target_columns })} />
          {!several && !isList && (
            <div className="max-w-xs">
              <label htmlFor="delimiter" className="mb-1 block font-medium">Character between labels</label>
              <Input id="delimiter" maxLength={3} placeholder="for example |" value={config.delimiter ?? ""} onChange={(e) => set({ delimiter: e.target.value || null })} />
            </div>
          )}
        </>
      ) : (
        <div className="max-w-xs">
          <label htmlFor="target" className="mb-1 block font-medium">Target column</label>
          <Select value={config.target_columns[0] ?? ""} onValueChange={(v) => set({ target_columns: [v] })}>
            <SelectTrigger id="target"><SelectValue placeholder="Choose a column" /></SelectTrigger>
            <SelectContent>{columns.map((c) => <SelectItem key={c} value={c}>{c}</SelectItem>)}</SelectContent>
          </Select>
        </div>
      )}
    </>
  );
}

function Preview({ importId, data }: { importId: string; data: NonNullable<Awaited<ReturnType<typeof api.previewImport>>> }) {
  return (
    <div className="grid gap-6">
      <section>
        <h2 className="mb-2 font-display text-lg font-semibold">Label distribution</h2>
        <p className="mb-2 text-muted-foreground">{count(data.labeled)} of {count(data.total)} items have a label.</p>
        <Distribution data={Object.entries(data.distribution ?? {})} total={data.labeled} />
      </section>
      <section>
        <h2 className="mb-2 font-display text-lg font-semibold">Samples</h2>
        {data.images?.length ? (
          <ul className="grid grid-cols-[repeat(auto-fill,minmax(8rem,1fr))] gap-3">
            {data.images.map((image) => (
              <li key={image.index}>
                <img loading="lazy" src={api.importImageUrl(importId, image.index)} alt={`Sample of ${image.label}`} className="aspect-square w-full border border-border bg-surface object-contain" />
                <span className="text-xs">{image.label}</span>
              </li>
            ))}
          </ul>
        ) : (
          <Table>
            <TableHeader><TableRow>{data.columns?.map((c) => <TableHead key={c}>{c}</TableHead>)}</TableRow></TableHeader>
            <TableBody>
              {data.rows?.map((row, i) => (
                <TableRow key={i}>
                  {row.map((value, j) => <TableCell key={j} className="max-w-sm truncate">{value ?? <span className="text-muted-foreground">missing</span>}</TableCell>)}
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </section>
    </div>
  );
}
