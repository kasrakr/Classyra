import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter } from "react-router";
import { RouterProvider } from "react-router/dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Providers } from "@/app/providers";
import { routes } from "@/app/router";
import { MercuryUpload, type MercuryUploadProps } from "@/components/ui/mercury-upload";

const props: MercuryUploadProps = {
  status: "idle",
  progress: 0,
  stage: "",
  file: null,
  accept: ".csv",
  hint: "One .csv file",
  onFiles: () => {},
  onRetry: () => {},
  onReset: () => {},
};
const file = { name: "a.csv", size: "4 B" };

describe("Mercury uploader", () => {
  beforeEach(() => vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} })));

  it("can be opened from the keyboard and passes the chosen file on", async () => {
    const onFiles = vi.fn();
    render(<MercuryUpload {...props} onFiles={onFiles} />);
    const open = vi.spyOn(screen.getByTestId("mercury-input") as HTMLInputElement, "click");
    screen.getByRole("button", { name: /Choose a file/ }).focus(); // jsdom has no CSS, so Tab would reach the hidden input
    await userEvent.keyboard("{Enter}");
    expect(open).toHaveBeenCalled();
    fireEvent.change(screen.getByTestId("mercury-input"), { target: { files: [new File(["a,b"], "a.csv")] } });
    expect(onFiles).toHaveBeenCalledOnce();
  });

  it("shows only the progress it is given, and no percentage while the server works", async () => {
    const { rerender } = render(<MercuryUpload {...props} status="sending" stage="Receiving file" file={file} progress={0.25} />);
    expect(screen.getByRole("progressbar")).toHaveAttribute("value", "25");
    await new Promise((resolve) => setTimeout(resolve, 150));
    expect(screen.getByRole("progressbar")).toHaveAttribute("value", "25");
    rerender(<MercuryUpload {...props} status="processing" stage="Validating" file={file} progress={1} />);
    expect(screen.getByText("Validating")).toBeInTheDocument();
    expect(screen.queryByText(/%/)).not.toBeInTheDocument();
    expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
  });

  it("offers retry after a failure and has a fallback without WebGL", async () => {
    const onRetry = vi.fn();
    render(<MercuryUpload {...props} status="error" error="It broke." file={file} onRetry={onRetry} />);
    expect(screen.getByRole("alert")).toHaveTextContent("It broke.");
    expect(screen.getByTestId("mercury-fallback")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(onRetry).toHaveBeenCalled();
  });
});

describe("import wizard", () => {
  beforeEach(() => {
    sessionStorage.clear();
    vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
    vi.stubGlobal("fetch", async () => new Response("{}", { status: 200 }));
  });

  it("keeps the chosen source when moving back, and rejects the wrong file type", async () => {
    const user = userEvent.setup();
    render(
      <Providers>
        <RouterProvider router={createMemoryRouter(routes, { initialEntries: ["/datasets/import"] })} />
      </Providers>,
    );
    await user.click(screen.getByRole("button", { name: /Tabular/ }));
    fireEvent.change(screen.getByTestId("mercury-input"), { target: { files: [new File(["x"], "notes.pdf")] } });
    expect(screen.getByRole("alert")).toHaveTextContent("is not accepted");
    expect(screen.getByRole("button", { name: "Next" })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Back" }));
    expect(screen.getByRole("button", { name: /Tabular/ })).toHaveAttribute("aria-pressed", "true");
  });
});
