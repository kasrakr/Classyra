import { Badge } from "@/components/ui/badge";

const VARIANTS = { succeeded: "success", failed: "danger", interrupted: "danger", cancelled: "warning", cancelling: "warning", running: "signal", queued: "neutral" } as const;

export const StateBadge = ({ state }: { state: string }) => <Badge variant={VARIANTS[state as keyof typeof VARIANTS] ?? "neutral"}>{state}</Badge>;
