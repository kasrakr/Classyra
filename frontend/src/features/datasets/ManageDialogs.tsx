import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState, type FormEvent } from "react";
import { toast } from "sonner";
import { api, type DatasetSummary } from "@/api/client";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogTrigger } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";

export function RenameDialog({ dataset }: { dataset: DatasetSummary }) {
  const [open, setOpen] = useState(false);
  const [name, setName] = useState(dataset.name);
  const [description, setDescription] = useState(dataset.description ?? "");
  const client = useQueryClient();
  const rename = useMutation({
    mutationFn: () => api.renameDataset(dataset.id, name, description),
    onSuccess: () => {
      setOpen(false);
      void client.invalidateQueries({ queryKey: ["datasets"] });
    },
    onError: (error) => toast.error("Could not rename", { description: error.message }),
  });
  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        if (next) {
          setName(dataset.name);
          setDescription(dataset.description ?? "");
        }
        setOpen(next);
      }}
    >
      <DialogTrigger asChild>
        <Button variant="outline" size="sm">Rename</Button>
      </DialogTrigger>
      <DialogContent title="Rename dataset" description="The data and its fingerprint do not change.">
        <form
          className="mt-4 grid gap-3"
          onSubmit={(event: FormEvent) => {
            event.preventDefault();
            rename.mutate();
          }}
        >
          <label className="font-medium">
            Name
            <Input required maxLength={120} value={name} onChange={(e) => setName(e.target.value)} />
          </label>
          <label className="font-medium">
            Description
            <Input maxLength={2000} value={description} onChange={(e) => setDescription(e.target.value)} />
          </label>
          <Button type="submit" disabled={!name.trim() || rename.isPending}>Save</Button>
        </form>
      </DialogContent>
    </Dialog>
  );
}

export function RemoveDialog({ dataset, onRemoved }: { dataset: DatasetSummary; onRemoved?: () => void }) {
  const [open, setOpen] = useState(false);
  const [what, setWhat] = useState<"record" | "files">("record");
  const [typed, setTyped] = useState("");
  const client = useQueryClient();
  const remove = useMutation({
    mutationFn: () => api.removeDataset(dataset.id, typed, what),
    onSuccess: () => {
      setOpen(false);
      for (const key of ["datasets", "summary", "fashionpedia"]) void client.invalidateQueries({ queryKey: [key] });
      toast.success(what === "record" ? "Removed from the catalog" : "Local files deleted");
      if (what === "record") onRemoved?.();
    },
    onError: (error) => toast.error("Nothing was removed", { description: error.message }),
  });
  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        if (next) {
          setWhat("record");
          setTyped("");
        }
        setOpen(next);
      }}
    >
      <DialogTrigger asChild>
        <Button variant="outline" size="sm">Remove…</Button>
      </DialogTrigger>
      <DialogContent title={`Remove “${dataset.name}”`} description="Choose what to remove. Neither choice can be undone here.">
        <form
          className="mt-4 grid gap-3"
          onSubmit={(event: FormEvent) => {
            event.preventDefault();
            remove.mutate();
          }}
        >
          <label className="flex gap-2">
            <input type="radio" name="what" className="accent-(--signal)" checked={what === "record"} onChange={() => setWhat("record")} />
            <span>
              <strong className="block">Delete metadata</strong>
              Leaves the files in <span className="numeric text-xs break-all">{dataset.storage_path}</span>
            </span>
          </label>
          <label className="flex gap-2">
            <input type="radio" name="what" className="accent-(--signal)" checked={what === "files"} disabled={dataset.status === "files_removed"} onChange={() => setWhat("files")} />
            <span>
              <strong className="block">Delete local files</strong>
              Deletes Classyra's copy and keeps the catalog entry.
              {dataset.source === "fashionpedia" && " Your downloads in the inbox folder are not touched."}
            </span>
          </label>
          <label className="font-medium">
            Type the dataset name to confirm
            <Input value={typed} onChange={(e) => setTyped(e.target.value)} />
          </label>
          <Button type="submit" disabled={typed !== dataset.name || remove.isPending}>
            {what === "record" ? "Delete metadata" : "Delete local files"}
          </Button>
        </form>
      </DialogContent>
    </Dialog>
  );
}
