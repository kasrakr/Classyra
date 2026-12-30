import { useEffect, useRef, useState, type ComponentProps } from "react";
import { cn } from "@/lib/utils";

/** Square, hairline-ruled. The wrapper scrolls horizontally on narrow screens. */
export function Table({ className, ...props }: ComponentProps<"table">) {
  // A region that scrolls must be reachable by keyboard; one that does not should not be a tab stop.
  const wrap = useRef<HTMLDivElement>(null);
  const [scrolls, setScrolls] = useState(false);
  useEffect(() => {
    const node = wrap.current;
    if (!node || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => setScrolls(node.scrollWidth > node.clientWidth + 1));
    observer.observe(node);
    if (node.firstElementChild) observer.observe(node.firstElementChild);
    return () => observer.disconnect();
  }, []);
  return (
    <div ref={wrap} className="relative w-full overflow-x-auto" {...(scrolls ? { tabIndex: 0, role: "group", "aria-label": "Table, scrolls sideways" } : {})}>
      <table className={cn("w-full border-collapse text-left text-sm", className)} {...props} />
    </div>
  );
}
export const TableHeader = (props: ComponentProps<"thead">) => <thead {...props} />;
export const TableBody = (props: ComponentProps<"tbody">) => <tbody {...props} />;
export const TableRow = ({ className, ...props }: ComponentProps<"tr">) => <tr className={cn("border-b border-border", className)} {...props} />;
export const TableHead = ({ className, ...props }: ComponentProps<"th">) => <th scope="col" className={cn("py-2 pr-4 font-medium text-muted-foreground", className)} {...props} />;
export const TableCell = ({ className, ...props }: ComponentProps<"td">) => <td className={cn("py-2 pr-4 align-top", className)} {...props} />;
