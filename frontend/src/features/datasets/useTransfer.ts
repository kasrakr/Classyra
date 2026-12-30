import { useRef, useState } from "react";
import { api, uploadFile, type Modality } from "@/api/client";

export type Picked = { file: File; path: string };

export const picked = (files: File[]): Picked[] => files.map((file) => ({ file, path: file.webkitRelativePath || file.name }));

/**
 * Creates an import, sends the files with real byte progress, then starts validation.
 * `sent` is the number of bytes the browser has actually written out.
 */
export function useTransfer() {
  const [state, setState] = useState<{ sending: boolean; sent: number; total: number; error: string | null }>({
    sending: false,
    sent: 0,
    total: 0,
    error: null,
  });
  const abort = useRef<AbortController | null>(null);

  async function send(modality: Modality, files: Picked[], onCreated: (id: string) => void, onInspect: (taskId: string) => void) {
    abort.current?.abort();
    const controller = new AbortController();
    abort.current = controller;
    const total = files.reduce((sum, f) => sum + f.file.size, 0);
    setState({ sending: true, sent: 0, total, error: null });
    try {
      const session = await api.createImport(modality, files.map((f) => ({ name: f.path, size_bytes: f.file.size })));
      if (controller.signal.aborted) return void api.discardImport(session.id);
      onCreated(session.id);
      let before = 0;
      for (const [index, item] of files.entries()) {
        await uploadFile(session.id, index, item.file, (sent) => setState((s) => ({ ...s, sent: before + sent })), controller.signal);
        before += item.file.size;
      }
      const task = await api.inspectImport(session.id, null);
      onInspect(task.task_id);
      setState((s) => ({ ...s, sending: false }));
    } catch (error) {
      if (controller.signal.aborted) return;
      setState((s) => ({ ...s, sending: false, error: (error as Error).message }));
    }
  }

  const reset = () => {
    abort.current?.abort();
    setState({ sending: false, sent: 0, total: 0, error: null });
  };

  return { ...state, send, reset };
}
