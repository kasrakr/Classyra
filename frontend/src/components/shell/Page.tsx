import type { ReactNode } from "react";
import { Link } from "react-router";

type Props = { title: string; lead: ReactNode; crumbs?: string[]; actions?: ReactNode; children: ReactNode };

/** Page hierarchy: where you are, what this is, what you can do. */
export function Page({ title, lead, crumbs = [], actions, children }: Props) {
  return (
    <div className="mx-auto w-full max-w-6xl px-4 pt-6 pb-16 md:px-8">
      {crumbs.length > 0 && (
        <nav aria-label="Breadcrumb" className="mb-3 text-xs text-muted-foreground">
          <ol className="flex flex-wrap gap-2">
            <li><Link to="/" className="underline underline-offset-2">Overview</Link></li>
            {crumbs.map((crumb, index) => (
              <li key={crumb} aria-current={index === crumbs.length - 1 ? "page" : undefined}>
                <span aria-hidden className="mr-2">/</span>{crumb}
              </li>
            ))}
          </ol>
        </nav>
      )}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-input pb-4">
        <div>
          <h1 className="font-display text-3xl leading-tight font-bold tracking-tight">{title}</h1>
          <p className="mt-1 max-w-prose text-muted-foreground">{lead}</p>
        </div>
        {actions}
      </div>
      <div className="pt-6">{children}</div>
    </div>
  );
}
