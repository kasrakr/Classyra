import { Toaster as Sonner } from "sonner";
import { useTheme } from "@/lib/theme";

/** Mount once. Raise messages with `toast` from "sonner". */
export function Toaster() {
  return (
    <Sonner
      theme={useTheme()}
      position="bottom-right"
      offset={48}
      toastOptions={{ style: { background: "var(--surface)", color: "var(--ink)", border: "1px solid var(--line)", borderRadius: 8, fontFamily: "var(--font-sans)" } }}
    />
  );
}
