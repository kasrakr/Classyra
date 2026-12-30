import { useMutation } from "@tanstack/react-query";
import { API_BASE_URL } from "@/api/client";
import { Button } from "@/components/ui/button";
import { Heading, Problem } from "@/features/analysis/shared";

/** The file is converted and compared with the saved model before it is sent, so a failure has a reason to show. */
export function OnnxExport({ runId }: { runId: string }) {
  const save = useMutation({
    mutationFn: async () => {
      const response = await fetch(`${API_BASE_URL}/runs/${runId}/onnx`);
      if (!response.ok) {
        const problem = (await response.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(problem?.detail ?? "The model could not be exported.");
      }
      const link = document.createElement("a");
      link.href = URL.createObjectURL(await response.blob());
      link.download = /filename="([^"]+)"/.exec(response.headers.get("Content-Disposition") ?? "")?.[1] ?? "classyra-onnx.zip";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    },
  });

  return (
    <section>
      <Heading>ONNX export</Heading>
      <p className="mb-2 max-w-2xl text-muted-foreground">
        Downloads the model for use outside Classyra, with a description of its inputs and a few examples. It is first checked against the saved model on rows of this dataset. Table models hold their preprocessing only when every step can be converted; the description says which.
      </p>
      <Button type="button" variant="outline" disabled={save.isPending} onClick={() => save.mutate()}>{save.isPending ? "Converting and checking…" : "Export to ONNX"}</Button>
      <Problem error={save.error} />
    </section>
  );
}
