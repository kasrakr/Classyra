import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { MetricList } from "@/features/training/Metrics";

describe("metric list", () => {
  it("shows N/A with the reason, never a zero", () => {
    render(<MetricList metrics={[{ name: "roc_auc", value: null, na_reason: "Only one class is present." }, { name: "recall_macro", value: 0, na_reason: null }]} />);
    expect(screen.getByText("N/A")).toBeInTheDocument();
    expect(screen.getByText("Only one class is present.")).toBeInTheDocument();
    expect(screen.getByText("0.0000")).toBeInTheDocument();
  });
});
