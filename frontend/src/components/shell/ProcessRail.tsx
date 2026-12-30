import { Link, useLocation, useNavigate } from "react-router";
import { STEPS } from "@/app/navigation";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { cn } from "@/lib/utils";

/** The workflow as a numbered instrument rail, marking the step the current page belongs to. */
export function ProcessRail() {
  const { pathname } = useLocation();
  const navigate = useNavigate();
  // Import is the Data step; a dataset page is the Inspect step.
  const match = /^\/datasets\/(?!import|synthetic)([^/]+)(?:\/(statistics|split|prepare))?$/.exec(pathname);
  const [, datasetId, section] = match ?? [];
  const here = pathname === "/studio" || pathname === "/training/new" ? "model" : pathname === "/compare" || /^\/runs\/[^/]+\/evaluation/.test(pathname) ? "evaluate" : pathname.startsWith("/runs/") || pathname === "/training" ? "train" : pathname === "/datasets/import" ? "data" : match ? (section === "split" ? "task" : section === "prepare" ? "prepare" : "inspect") : null;
  // Inside a dataset, the built steps lead to that dataset's own pages.
  const own: Record<string, string> = datasetId ? { inspect: `/datasets/${datasetId}`, task: `/datasets/${datasetId}/split`, prepare: `/datasets/${datasetId}/prepare`, model: `/studio?dataset=${datasetId}`, train: `/studio?dataset=${datasetId}` } : {};
  const target = (id: string) => own[id] ?? `/workflow/${id}`;
  const current = STEPS.find((step) => step.id === here || pathname === `/workflow/${step.id}`);
  return (
    <nav aria-label="Workflow steps" className="relative border-b border-border bg-surface px-4 md:overflow-x-auto md:px-8">
      {/* On narrow screens the rail becomes a step menu. */}
      <div className="py-2 md:hidden">
        <Select value={current?.id ?? ""} onValueChange={(id) => navigate(target(id))}>
          <SelectTrigger aria-label="Workflow step"><SelectValue /></SelectTrigger>
          <SelectContent>
            {STEPS.map((step, index) => (
              <SelectItem key={step.id} value={step.id}>Step {index + 1} of {STEPS.length}: {step.label}</SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
      <ol className="hidden min-w-max items-stretch md:flex">
        {STEPS.map((step, index) => (
          <li key={step.id} className="flex items-center">
            {index > 0 && <span aria-hidden className="mx-2 h-px w-4 bg-line lg:w-8" />}
            <Link
              to={target(step.id)}
              aria-current={current?.id === step.id ? "page" : undefined}
              className={cn("flex items-center gap-2 border-b-2 py-2", current?.id === step.id ? "border-signal" : "border-transparent text-muted-foreground hover:text-foreground")}
            >
              {(() => {
                const isActive = current?.id === step.id;
                return (
                <>
                  <span className={cn("numeric grid size-5 place-items-center border text-[11px]", isActive ? "border-signal bg-signal text-on-signal" : "border-input")}>{index + 1}</span>
                  <span className={cn(isActive && "font-medium")}>{step.label}</span>
                </>
                );
              })()}
            </Link>
          </li>
        ))}
      </ol>
    </nav>
  );
}
