import { useEffect, useState, type FormEvent } from "react";
import { useNavigate } from "react-router";
import { toast } from "sonner";
import { api } from "@/api/client";
import { useTask } from "@/api/queries";
import { Page } from "@/components/shell/Page";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { TaskProgress } from "./parts";

const NUMBERS = [
  ["samples", "Samples", 10, 500000, 1],
  ["features", "Features", 1, 200, 1],
  ["classes", "Classes", 2, 20, 1],
  ["separation", "Class separation", 0, 20, 0.1],
  ["noise", "Noise", 0.1, 20, 0.1],
  ["seed", "Random seed", 0, 2147483647, 1],
] as const;

export function SyntheticPage() {
  const [form, setForm] = useState({ name: "Synthetic data", samples: "1000", features: "10", classes: "2", separation: "2", noise: "1", seed: "42", weights: "", distribution: "gaussian" });
  const [taskId, setTaskId] = useState<string | null>(null);
  const task = useTask(taskId);
  const navigate = useNavigate();
  const set = (key: keyof typeof form, value: string) => setForm((f) => ({ ...f, [key]: value }));
  const busy = !!taskId && !["failed", "cancelled", "interrupted"].includes(task.data?.state ?? "queued");

  useEffect(() => {
    if (task.data?.state === "succeeded") navigate(`/datasets/${task.data.result_ref}`);
  }, [task.data, navigate]);

  async function submit(event: FormEvent) {
    event.preventDefault();
    const weights = form.weights.trim() ? form.weights.split(",").map(Number) : null;
    if (weights && (weights.length !== Number(form.classes) || weights.some((w) => !(w > 0)))) {
      toast.error(`Give ${form.classes} positive weights separated by commas, or leave the field empty.`);
      return;
    }
    try {
      const ref = await api.createSynthetic({
        name: form.name,
        samples: Number(form.samples),
        features: Number(form.features),
        classes: Number(form.classes),
        separation: Number(form.separation),
        noise: Number(form.noise),
        seed: Number(form.seed),
        weights,
        distribution: form.distribution as "gaussian" | "mixture" | "uniform",
      });
      setTaskId(ref.task_id);
    } catch (error) {
      toast.error("Could not generate", { description: (error as Error).message });
    }
  }

  return (
    <Page title="Generate synthetic data" crumbs={["Datasets", "Synthetic"]} lead="A labeled table drawn from random distributions, for trying out the workflow. It is always marked as synthetic.">
      <form onSubmit={submit} className="grid max-w-2xl gap-4 sm:grid-cols-2">
        <label className="font-medium sm:col-span-2">
          Name
          <Input required maxLength={120} value={form.name} onChange={(e) => set("name", e.target.value)} />
        </label>
        {NUMBERS.map(([key, label, min, max, step]) => (
          <label key={key} className="font-medium">
            {label}
            <Input type="number" required min={min} max={max} step={step} value={form[key]} onChange={(e) => set(key, e.target.value)} />
          </label>
        ))}
        <label className="font-medium">
          Class weights (optional)
          <Input placeholder="for example 8,2" value={form.weights} onChange={(e) => set("weights", e.target.value)} />
        </label>
        <div>
          <label htmlFor="distribution" className="font-medium">Feature distribution</label>
          <Select value={form.distribution} onValueChange={(v) => set("distribution", v)}>
            <SelectTrigger id="distribution"><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="gaussian">Gaussian: one cloud per class</SelectItem>
              <SelectItem value="mixture">Mixture: three clouds per class</SelectItem>
              <SelectItem value="uniform">Uniform spread</SelectItem>
            </SelectContent>
          </Select>
        </div>
        <div className="sm:col-span-2">
          <TaskProgress task={taskId ? task.data : undefined} />
          <Button type="submit" disabled={busy}>{busy ? "Generating…" : "Generate dataset"}</Button>
        </div>
      </form>
    </Page>
  );
}
