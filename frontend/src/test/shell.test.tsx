import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter } from "react-router";
import { RouterProvider } from "react-router/dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Providers } from "@/app/providers";
import { routes } from "@/app/router";

const bodies: Record<string, unknown> = {
  "/health": { status: "ok", version: "0.1.0", database: true, data_dir_writable: true, worker: true, device: "not detected yet" },
  "/library/summary": { datasets: 0, experiments: 0, runs: 0 },
  "/tasks": { items: [], total: 0, limit: 8, offset: 0 },
  "/datasets": { items: [], total: 0, limit: 200, offset: 0 },
  "/imports": [],
  "/fashionpedia/status": { state: "not_downloaded", found: [], missing: [], problems: [], inbox_path: "/data", source_url: "https://example.org", license_note: "", dataset_ids: [] },
};

function open(path = "/") {
  render(
    <Providers>
      <RouterProvider router={createMemoryRouter(routes, { initialEntries: [path] })} />
    </Providers>,
  );
  return userEvent.setup();
}

describe("application shell", () => {
  beforeEach(() => {
    vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
    vi.stubGlobal("fetch", async (url: string) => {
      const path = new URL(url).pathname.replace("/api/v1", "");
      return new Response(JSON.stringify(bodies[path]), { status: 200 });
    });
  });

  it("navigates the library areas and marks the current one", async () => {
    const user = open();
    const nav = screen.getByRole("navigation", { name: "Library" });
    expect(within(nav).getByRole("link", { name: "Overview" })).toHaveAttribute("aria-current", "page");
    await user.click(within(nav).getByRole("link", { name: "Datasets" }));
    expect(screen.getByRole("heading", { level: 1, name: "Datasets" })).toBeInTheDocument();
    expect(await screen.findByText("No datasets yet")).toBeInTheDocument();
    expect(screen.queryByRole("navigation", { name: "Workflow steps" })).not.toBeInTheDocument();
  });

  it("shows the process rail only in the workflow, with the current step marked", async () => {
    open("/compare");
    const rail = screen.getByRole("navigation", { name: "Workflow steps" });
    expect(within(rail).getByRole("link", { name: /Evaluate/ })).toHaveAttribute("aria-current", "page");
    expect(within(rail).queryByText(/not built yet/)).not.toBeInTheDocument();
  });

  it("shows getting started, not invented results, for an empty library", async () => {
    open();
    expect(await screen.findByRole("heading", { name: "Getting started" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Run a test task" })).not.toBeInTheDocument();
    expect(await screen.findByText("No background tasks have run yet.")).toBeInTheDocument();
    expect(await screen.findByText("Backend connected")).toBeInTheDocument();
  });

  it("says so when the backend is unreachable", async () => {
    vi.stubGlobal("fetch", async () => {
      throw new TypeError("offline");
    });
    open();
    expect(await screen.findByText("Backend unreachable")).toBeInTheDocument();
  });

  it("reads everything again once the backend comes back", async () => {
    let online = false;
    vi.stubGlobal("fetch", async (url: string) => {
      if (!online) throw new TypeError("offline");
      return new Response(JSON.stringify(bodies[new URL(url).pathname.replace("/api/v1", "")]), { status: 200 });
    });
    open("/datasets");
    expect(await screen.findByText("Backend unreachable")).toBeInTheDocument();
    online = true;
    expect(await screen.findByText("No datasets yet", {}, { timeout: 12_000 })).toBeInTheDocument();
  }, 15_000);

  it("switches theme", async () => {
    const user = open();
    await user.click(screen.getByRole("button", { name: "Switch to dark theme" }));
    expect(document.documentElement.dataset.theme).toBe("dark");
    expect(screen.getByRole("button", { name: "Switch to light theme" })).toBeInTheDocument();
  });
});
