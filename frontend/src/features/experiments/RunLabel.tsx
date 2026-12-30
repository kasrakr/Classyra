import { Input } from "@/components/ui/input";

export type RunLabel = { name: string; notes: string };

/** Optional, and sent only when the run starts, so editing it does not undo a review. */
export function RunLabelFields({ value, onChange }: { value: RunLabel; onChange: (v: RunLabel) => void }) {
  return (
    <div className="mt-3 grid max-w-md gap-2">
      <label className="font-medium">Run name (optional)<Input maxLength={200} value={value.name} onChange={(e) => onChange({ ...value, name: e.target.value })} /></label>
      <label className="font-medium">Run notes (optional)<textarea className="w-full rounded-md border border-input bg-surface p-2 font-normal" rows={2} maxLength={4000} value={value.notes} onChange={(e) => onChange({ ...value, notes: e.target.value })} /></label>
    </div>
  );
}

export const labelled = (v: RunLabel) => ({ run_name: v.name.trim() || null, notes: v.notes.trim() || null });
