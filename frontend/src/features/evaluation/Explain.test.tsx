import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ShapView, type Shap } from "./Explain";

const data: Shap = {
  kind: "tabular", label: "yes", predicted: ["yes"], classes: ["no", "yes"], score: 0.9, base: 0.5, score_kind: "probability",
  exact: false, orders: 40, background_rows: 40, parts: null,
  features: Array.from({ length: 17 }, (_, i) => ({ name: `column${i}`, value: "1", contribution: i === 0 ? 0.42 : -0.00125 })),
};

describe("ShapView", () => {
  it("shows the largest contributions, sums the rest and says that they are estimates", () => {
    render(<ShapView data={data} />);
    expect(screen.getAllByRole("listitem")).toHaveLength(15);
    expect(screen.getByText("+0.4200")).toBeInTheDocument();
    expect(screen.getByText(/The other 2 together/)).toHaveTextContent("−0.0025");
    expect(screen.getByText(/Estimated from 40 sampled orders/)).toBeInTheDocument();
  });
});
