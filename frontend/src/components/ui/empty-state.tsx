import type { LucideIcon } from "lucide-react";
import type { ReactNode } from "react";

type Props = { icon: LucideIcon; title: string; children: ReactNode; action?: ReactNode };

export function EmptyState({ icon: Icon, title, children, action }: Props) {
  return (
    <div className="border border-dashed border-input px-6 py-10">
      <Icon className="size-6 text-muted-foreground" aria-hidden />
      <h2 className="mt-3 font-display text-lg font-semibold">{title}</h2>
      <div className="mt-1 max-w-prose text-muted-foreground">{children}</div>
      {action && <div className="mt-4 flex flex-wrap gap-2">{action}</div>}
    </div>
  );
}
