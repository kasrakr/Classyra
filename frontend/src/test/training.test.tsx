import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter } from "react-router";
import { RouterProvider } from "react-router/dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Providers } from "@/app/providers";
import { routes } from "@/app/router";

const report = {
  samples: 20, classes: ["a", "b"], confusion: [[9, 1], [0, 10]], per_class: [],
  metrics: [{ name: "accuracy", value: 0.95, na_reason: null }, { name: "log_loss", value: null, na_reason: "This model gives no probabilities." }],
};
const bodies: Record<string, unknown> = {
  "/datasets": { items: [{ id: "d1", name: "Demo" }], total: 1 },
  "/datasets/d1": { id: "d1", name: "Demo", modality: "tabular", source: "upload", columns: [], label_fields: [] },
  "/datasets/d1/splits": [{ id: "s1", name: "Split 1", summary: { field: "label", multilabel: false, classes: ["a", "b"], folds: [], parts: { train: { samples: 60 }, val: { samples: 20 }, test: { samples: 20 } } } }],
  "/models": {
    representations: {},
    models: [{ key: "logistic_regression", name: "Logistic regression", representation: "Numbers", multilabel: "one_vs_rest", weighting: "class_weight", probabilities: "yes", constraints: [], params: [] }],
  },
  "/preprocessing/steps/tabular": [],
  "/preprocessing/configs": [],
  "/runs/check": { ok: false, problems: ["The training rows contain only one class."], warnings: [], summary: null },
  "/runs/r1": {
    id: "r1", number: 1, experiment_id: "e1", experiment_name: "Demo · label", model_name: "Logistic regression", state: "succeeded", seed: 42,
    created_at: "2026-12-26T10:00:00Z", logs: [], warnings: [], dataset: { id: "d1", name: "Demo" }, split: { id: "s1", name: "Split 1" },
    config: { params: {}, imbalance: "none" }, summary: { target: "label", task: "binary", parts: { test: 20 } }, environment: {},
    metrics: { train: report, val: report }, test: null, test_evaluation_count: 0, evaluating: null, error: null, artifact: null, progress: null,
  },
  "/health": { status: "ok", version: "0.4.0", database: true, data_dir_writable: true, worker: true, device: "cpu" },
  "/tasks": { items: [], total: 0, limit: 8, offset: 0 },
};

function open(path: string) {
  render(
    <Providers>
      <RouterProvider router={createMemoryRouter(routes, { initialEntries: [path] })} />
    </Providers>,
  );
  return userEvent.setup();
}

describe("model studio and run record", () => {
  beforeEach(() => {
    vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
    vi.stubGlobal("fetch", async (url: string) => new Response(JSON.stringify(bodies[new URL(url).pathname.replace("/api/v1", "")] ?? {}), { status: 200 }));
  });

  it("does not allow a start until a review passes", async () => {
    const user = open("/studio?dataset=d1");
    const start = await screen.findByRole("button", { name: "Start training" });
    expect(start).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Review this run" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("only one class");
    expect(start).toBeDisabled();
  });

  it("keeps test results absent until asked for, and explains missing metrics", async () => {
    open("/runs/r1");
    expect(await screen.findByRole("button", { name: "Evaluate on the test set" })).toBeInTheDocument();
    expect(screen.getByText(/test rows have not been used/)).toBeInTheDocument();
    expect(screen.getAllByText("This model gives no probabilities.").length).toBeGreaterThan(0);
  });
});
