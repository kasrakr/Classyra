import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { describe, expect, it } from "vitest";
import type { Queue, Task } from "@/api/client";
import { QueueList } from "./QueuePanel";

const task = (id: string, priority: Task["priority"]): Task => ({
  id, priority, kind: "run.train", state: "queued", progress: { stage: "Queued", current: null, total: null, unit: null },
  error: null, result_ref: null, created_at: "2026-12-30T10:00:00Z", finished_at: null,
});

describe("QueueList", () => {
  it("lists waiting runs in start order and marks the one of the page", () => {
    const queue: Queue = {
      workers: 1, running: [],
      queued: [{ task: task("b", "high"), label: "Digits, run 2", run_id: "r2" }, { task: task("a", "normal"), label: "Digits, run 1", run_id: "r1" }],
    };
    render(<MemoryRouter><QueueList queue={queue} current="a" onPriority={() => {}} onCancel={() => {}} /></MemoryRouter>);
    const items = screen.getAllByRole("listitem");
    expect(items[0]).toHaveTextContent("Digits, run 2");
    expect(items[0]).toHaveTextContent("High");
    expect(items[1]).toHaveAttribute("aria-current", "true");
    expect(screen.getByRole("link", { name: /run 2/ })).toHaveAttribute("href", "/runs/r2");
  });
});
