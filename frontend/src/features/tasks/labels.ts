const NAMES: Record<string, string> = {
  "test.count": "Test task",
  "import.inspect": "File validation",
  "import.register": "Dataset registration",
  "synthetic.generate": "Synthetic data generation",
  "run.train": "Training run",
  "run.evaluate": "Test evaluation",
  "run.analyze": "Run analysis",
};

export const taskName = (kind: string) => NAMES[kind] ?? kind;
