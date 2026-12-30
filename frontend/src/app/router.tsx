import { Navigate, type RouteObject } from "react-router";
import { AppShell } from "@/components/shell/AppShell";
import { PreparePage } from "@/features/analysis/PreparePage";
import { SplitPage } from "@/features/analysis/SplitPage";
import { StatisticsPage } from "@/features/analysis/StatisticsPage";
import { DatasetPage } from "@/features/datasets/DatasetPage";
import { ImportWizard } from "@/features/datasets/ImportWizard";
import { SyntheticPage } from "@/features/datasets/SyntheticPage";
import { DatasetsPage } from "@/features/datasets/DatasetsPage";
import { ExperimentPage } from "@/features/experiments/ExperimentPage";
import { DeepSetupPage } from "@/features/deep/DeepSetupPage";
import { TrainingCenterPage } from "@/features/deep/TrainingCenterPage";
import { RunPage } from "@/features/training/RunPage";
import { StudioPage } from "@/features/training/StudioPage";
import { ExperimentsPage } from "@/features/experiments/ExperimentsPage";
import { OverviewPage } from "@/features/overview/OverviewPage";
import { ComparePage } from "@/features/evaluation/ComparePage";
import { EvaluationPage } from "@/features/evaluation/EvaluationPage";
import { PredictPage } from "@/features/prediction/PredictPage";
import { ReportsPage } from "@/features/reports/ReportsPage";
import { SettingsPage } from "@/features/settings/SettingsPage";

export const routes: RouteObject[] = [
  {
    element: <AppShell />,
    children: [
      { path: "/", element: <OverviewPage /> },
      { path: "/datasets", element: <DatasetsPage /> },
      { path: "/datasets/import", element: <ImportWizard /> },
      { path: "/datasets/synthetic", element: <SyntheticPage /> },
      { path: "/datasets/:datasetId", element: <DatasetPage /> },
      { path: "/datasets/:datasetId/statistics", element: <StatisticsPage /> },
      { path: "/datasets/:datasetId/split", element: <SplitPage /> },
      { path: "/datasets/:datasetId/prepare", element: <PreparePage /> },
      { path: "/experiments", element: <ExperimentsPage /> },
      { path: "/experiments/:experimentId", element: <ExperimentPage /> },
      { path: "/studio", element: <StudioPage /> },
      { path: "/training", element: <TrainingCenterPage /> },
      { path: "/training/new", element: <DeepSetupPage /> },
      { path: "/runs/:runId", element: <RunPage /> },
      { path: "/runs/:runId/evaluation", element: <EvaluationPage /> },
      { path: "/compare", element: <ComparePage /> },
      { path: "/predict", element: <PredictPage /> },
      { path: "/reports", element: <ReportsPage /> },
      { path: "/settings", element: <SettingsPage /> },
      { path: "/workflow/data", element: <Navigate to="/datasets/import" replace /> },
      { path: "/workflow/inspect", element: <Navigate to="/datasets" replace /> },
      { path: "/workflow/task", element: <Navigate to="/datasets" replace /> },
      { path: "/workflow/prepare", element: <Navigate to="/datasets" replace /> },
      { path: "/workflow/model", element: <Navigate to="/studio" replace /> },
      { path: "/workflow/train", element: <Navigate to="/studio" replace /> },
      { path: "/workflow/evaluate", element: <Navigate to="/compare" replace /> },
      { path: "/workflow", element: <Navigate to="/workflow/data" replace /> },
      { path: "*", element: <Navigate to="/" replace /> },
    ],
  },
];
