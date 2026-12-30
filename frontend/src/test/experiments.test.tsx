import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter } from "react-router";
import { RouterProvider } from "react-router/dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Providers } from "@/app/providers";
import { routes } from "@/app/router";

const row = (id: string, number: number, extra = {}) => ({
  id, number, name: null, notes: null, baseline: false, experiment_id: "e1", experiment_name: "Demo", state: "succeeded", failure: null,
  task_type: "binary", target: "label", modality: "tabular", dataset_id: "d1", dataset: "Demo data", model_key: "knn", model_name: "Nearest neighbours",
  seed: 42, parent_run_id: null, created_at: "2026-12-26T10:00:00Z", duration_seconds: 2, metric: 0.9, ...extra,
});
const options = { state: [], task_type: [], modality: [], dataset_id: [], model_key: [] };
let ledger: unknown;

function open() {
  const router = createMemoryRouter(routes, { initialEntries: ["/experiments"] });
  render(<Providers><RouterProvider router={router} /></Providers>);
  return { user: userEvent.setup(), router };
}

describe("experiment observatory", () => {
  beforeEach(() => {
    vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
    vi.stubGlobal("fetch", async (url: string) => {
      const path = new URL(url).pathname.replace("/api/v1", "");
      const body = path === "/history" ? ledger : path === "/tasks" ? { items: [], total: 0 } : path === "/runs" ? [] : path === "/comparisons" ? { runs: [], mismatches: [], preprocessing_differs: [], comparable: false, part: "val" } : {};
      return new Response(JSON.stringify(body), { status: 200 });
    });
  });

  it("says what to do when there are no runs", async () => {
    ledger = { items: [], total: 0, all: 0, options };
    open();
    expect(await screen.findByRole("heading", { name: "No runs yet" })).toBeInTheDocument();
  });

  it("selects and compares runs from the keyboard, and shows why a run failed", async () => {
    ledger = { items: [row("r1", 1), row("r2", 2, { state: "failed", failure: "Out of memory.", metric: null })], total: 2, all: 2, options };
    const { user, router } = open();
    const first = (await screen.findByRole("checkbox", { name: "Select Demo, run 1" })).closest("li")!;
    expect(screen.getByText("Out of memory.")).toBeInTheDocument();
    first.focus();
    await user.keyboard(" {ArrowDown} c");
    expect(router.state.location.pathname).toBe("/compare");
    expect(router.state.location.search).toBe("?runs=r1,r2");
  });
});
