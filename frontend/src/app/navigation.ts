export const AREAS = [
  { path: "/", label: "Overview" },
  { path: "/datasets", label: "Datasets" },
  { path: "/training", label: "Training" },
  { path: "/experiments", label: "Experiments" },
  { path: "/predict", label: "Predict" },
  { path: "/reports", label: "Reports" },
  { path: "/settings", label: "Settings" },
] as const;

/** The classification workflow, in order. */
export const STEPS = [
  { id: "data", label: "Data", does: "Import a tabular, image or text dataset and keep it as a fixed, fingerprinted version." },
  { id: "inspect", label: "Inspect", does: "Preview samples, columns, label balance and missing values." },
  { id: "task", label: "Task & split", does: "Choose binary, multiclass or multilabel targets and save a leakage-safe split." },
  { id: "prepare", label: "Prepare", does: "Set up preprocessing that is fitted on the training part only." },
  { id: "model", label: "Model", does: "Pick a classical model or a neural network." },
  { id: "train", label: "Train", does: "Run training with real progress, cancellation and a frozen configuration." },
  { id: "evaluate", label: "Evaluate", does: "Read metrics that are valid for the task, and compare runs." },
] as const;
