import { useState, type FormEvent } from "react";
import { useCreateTestTask } from "@/api/queries";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogTrigger } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

export function TestTaskDialog() {
  const [open, setOpen] = useState(false);
  const [steps, setSteps] = useState("20");
  const [outcome, setOutcome] = useState("succeed");
  const create = useCreateTestTask();
  const count = Number(steps);
  const valid = Number.isInteger(count) && count >= 1 && count <= 200;

  // Start from the defaults each time, so a chosen failure is never repeated by accident.
  const change = (next: boolean) => {
    if (next) {
      setSteps("20");
      setOutcome("succeed");
    }
    setOpen(next);
  };

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (!valid) return;
    create.mutate(
      { steps: count, fail_at: outcome === "fail" ? Math.ceil(count / 2) : null },
      { onSuccess: () => setOpen(false) },
    );
  };

  return (
    <Dialog open={open} onOpenChange={change}>
      <DialogTrigger asChild>
        <Button>Run a test task</Button>
      </DialogTrigger>
      <DialogContent
        title="Run a test task"
        description="A worker process counts steps, a quarter second each. It checks progress, cancellation and failure reporting. It trains and computes nothing."
      >
        <form onSubmit={submit} className="mt-4 grid gap-4">
          <div>
            <label htmlFor="steps" className="mb-1 block font-medium">Steps</label>
            <Input id="steps" type="number" min={1} max={200} value={steps} onChange={(event) => setSteps(event.target.value)} aria-invalid={!valid} aria-describedby="steps-help" />
            <p id="steps-help" className={valid ? "mt-1 text-xs text-muted-foreground" : "mt-1 text-xs text-danger"}>A whole number from 1 to 200.</p>
          </div>
          <div>
            <label htmlFor="outcome" className="mb-1 block font-medium">Ending</label>
            <Select value={outcome} onValueChange={setOutcome}>
              <SelectTrigger id="outcome"><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="succeed">Finish normally</SelectItem>
                <SelectItem value="fail">Fail halfway, to check error reporting</SelectItem>
              </SelectContent>
            </Select>
          </div>
          <Button type="submit" disabled={!valid || create.isPending}>Start task</Button>
        </form>
      </DialogContent>
    </Dialog>
  );
}
