import { describe, expect, it } from "vitest";
import { phaseOf } from "@/features/deep/Telemetry";
import type { Run } from "@/features/training/api";

const run = (state: string, stage = "") => ({ state, progress: { stage } }) as unknown as Run;

describe("training phase", () => {
  it("comes from what the backend reports", () => {
    expect(phaseOf(run("queued"))).toBe("Queued");
    expect(phaseOf(run("running", "Preparing data"))).toBe("Preparing");
    expect(phaseOf(run("running", "Training"))).toBe("Training");
    expect(phaseOf(run("running", "Validating"))).toBe("Validating");
    expect(phaseOf(run("running", "Saving the model"))).toBe("Saving");
    expect(phaseOf(run("cancelled", "Training"))).toBe("Cancelled");
    expect(phaseOf(run("failed", "Saving the model"))).toBe("Failed");
  });

  it("never says completed before the run has succeeded", () => {
    expect(phaseOf(run("running", "Completed"))).not.toBe("Completed");
    expect(phaseOf(run("succeeded"))).toBe("Completed");
  });
});
