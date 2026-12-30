import type { ReactNode } from "react";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

export const num = (value: number | null | undefined, digits = 4) =>
  value === null || value === undefined ? "—" : Number(value.toPrecision(digits)).toLocaleString("en", { maximumSignificantDigits: digits });

export function Choice({ label, value, onChange, options, id }: { id: string; label: string; value: string; onChange: (v: string) => void; options: { value: string; label: ReactNode; disabled?: boolean }[] }) {
  return (
    <div className="min-w-0">
      <label htmlFor={id} className="mb-1 block font-medium">{label}</label>
      <Select value={value} onValueChange={onChange}>
        <SelectTrigger id={id}><SelectValue placeholder="Choose" /></SelectTrigger>
        <SelectContent>
          {options.map((o) => <SelectItem key={o.value} value={o.value} disabled={o.disabled}>{o.label}</SelectItem>)}
        </SelectContent>
      </Select>
    </div>
  );
}

export function Problem({ error }: { error: Error | null }) {
  return error ? <p role="alert" className="border-l-2 border-danger pl-3 text-danger">{error.message}</p> : null;
}

export const Heading = ({ children }: { children: ReactNode }) => <h2 className="mb-2 font-display text-lg font-semibold">{children}</h2>;
