import type { ComponentProps } from "react";
import { cn } from "@/lib/utils";

/** Placeholder for content that is loading. Never use it to stand in for data that does not exist. */
export function Skeleton({ className, ...props }: ComponentProps<"div">) {
  return <div aria-hidden className={cn("animate-pulse rounded-sm bg-hairline", className)} {...props} />;
}
