import { useQuery } from "@tanstack/react-query";
import { useParams } from "react-router";
import { useDataset } from "@/api/queries";
import { Page } from "@/components/shell/Page";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { analysis } from "./api";
import { ColumnStatistics } from "./ColumnStatistics";
import { Distributions } from "./Distributions";
import { DatasetNav } from "./DatasetNav";
import { Problem } from "./shared";

export function StatisticsPage() {
  const { datasetId = "" } = useParams();
  const dataset = useDataset(datasetId);
  const splits = useQuery({ queryKey: ["datasets", datasetId, "splits"], queryFn: () => analysis.splits(datasetId) });
  return (
    <Page title="Statistics" crumbs={["Datasets", dataset.data?.name ?? "Dataset", "Statistics"]} lead="Everything about your data here is computed from its rows.">
      <DatasetNav datasetId={datasetId} />
      <Tabs defaultValue="data">
        <TabsList>
          <TabsTrigger value="data">This dataset</TabsTrigger>
          <TabsTrigger value="theory">Theoretical distributions</TabsTrigger>
        </TabsList>
        <TabsContent value="data">
          <Problem error={dataset.error ?? splits.error} />
          {splits.data ? <ColumnStatistics datasetId={datasetId} splits={splits.data} /> : !splits.isError && <Skeleton className="h-64" />}
        </TabsContent>
        <TabsContent value="theory"><Distributions /></TabsContent>
      </Tabs>
    </Page>
  );
}
