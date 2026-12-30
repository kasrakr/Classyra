import type { ComponentProps } from "react";
import { cn } from "@/lib/utils";

export function Input({ className, ...props }: ComponentProps<"input">) {
  return (
    <input
      className={cn(
        "h-9 w-full rounded-md border border-input bg-surface px-3 text-sm aria-invalid:border-danger disabled:opacity-50",
        className,
      )}
      {...props}
    />
  );
}
