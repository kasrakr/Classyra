import { cva, type VariantProps } from "class-variance-authority";
import type { ComponentProps } from "react";
import { cn } from "@/lib/utils";

const badgeVariants = cva("inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-xs whitespace-nowrap [&_svg]:size-3", {
  variants: {
    variant: {
      neutral: "border-input text-muted-foreground",
      signal: "border-signal text-signal",
      success: "border-success text-success",
      warning: "border-warning text-warning",
      danger: "border-danger text-danger",
    },
  },
  defaultVariants: { variant: "neutral" },
});

export function Badge({ className, variant, ...props }: ComponentProps<"span"> & VariantProps<typeof badgeVariants>) {
  return <span className={cn(badgeVariants({ variant }), className)} {...props} />;
}
