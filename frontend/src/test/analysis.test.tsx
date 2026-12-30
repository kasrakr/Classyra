import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter } from "react-router";
import { RouterProvider } from "react-router/dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Providers } from "@/app/providers";
import { routes } from "@/app/router";

vi.mock("@/components/charts/Plot", () => ({ Plot: ({ label }: { label: string }) => <div role="img" aria-label={label} /> }));

const description = {
  kind: "numeric", count: 6000, missing: 0, unique: 900, mean: 5, std: 1, min: 1, max: 9, skewness: 0, kurtosis: 0,
  quantiles: [], histogram: { x: [1, 2], y: [3000, 3000], width: 1 }, notes: [], kde: { available: false, reason: "n/a" },
  fits: [{ key: "normal", name: "Normal", unsuitable: null }],
};
const bodies: Record<string, unknown> = {
  "/datasets/d1": { id: "d1", name: "Demo", modality: "tabular", source: "upload", columns: [], label_fields: [] },
  "/datasets/d1/splits": [],
  "/datasets/d1/variables": [{ name: "age", kind: "numeric" }],
  "/datasets/d1/statistics": description,
  "/datasets/d1/gof": {
    distribution: "Normal", n: 6000, estimated: true, caveat: "Not proof.",
    results: [{ test: "shapiro_wilk", name: "Shapiro-Wilk", status: "not_applicable", reason: "Above 5,000 values it is not reliable.", statistic: null, p_value: null, method: null, notes: [], bins: null }],
  },
  "/analysis/distributions": [],
  "/health": { status: "ok", version: "0.3.0", database: true, data_dir_writable: true, worker: true, device: "cpu" },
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

describe("statistics and preprocessing screens", () => {
  beforeEach(() => {
    vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
    vi.stubGlobal("fetch", async (url: string) => new Response(JSON.stringify(bodies[new URL(url).pathname.replace("/api/v1", "")] ?? {}), { status: 200 }));
  });

  it("warns about test rows without a split, and shows why a test was not run", async () => {
    const user = open("/datasets/d1/statistics");
    expect(await screen.findByText(/These rows include test data/)).toBeInTheDocument();
    await user.click(await screen.findByRole("button", { name: "Run tests" }));
    expect(await screen.findByText("Not run.")).toBeInTheDocument();
    expect(screen.getByText(/Above 5,000 values/)).toBeInTheDocument();
  });

  it("asks for a split before preprocessing", async () => {
    bodies["/preprocessing/steps/tabular"] = [];
    open("/datasets/d1/prepare");
    expect(await screen.findByRole("link", { name: "save a split first" })).toBeInTheDocument();
  });
});
