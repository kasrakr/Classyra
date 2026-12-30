import { NavLink } from "react-router";
import { cn } from "@/lib/utils";

export function DatasetNav({ datasetId }: { datasetId: string }) {
  const links = [["", "Samples"], ["/statistics", "Statistics"], ["/split", "Split"], ["/prepare", "Preprocessing"]];
  const train = `/studio?dataset=${datasetId}`;
  return (
    <nav aria-label="This dataset" className="mb-5 flex flex-wrap gap-2">
      {links.map(([path, label]) => (
        <NavLink key={label} to={`/datasets/${datasetId}${path}`} end className={({ isActive }) => cn("rounded-md border px-3 py-1.5", isActive ? "border-signal font-medium" : "border-input")}>
          {label}
        </NavLink>
      ))}
      <NavLink to={train} className="rounded-md border border-input px-3 py-1.5">Train</NavLink>
    </nav>
  );
}
