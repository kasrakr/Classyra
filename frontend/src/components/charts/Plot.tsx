import { useEffect, useRef, useState } from "react";
import { fileName, save, tracesToCsv } from "@/lib/chartExport";
import { useTheme } from "@/lib/theme";

export type Trace = Record<string, unknown>;
type Plotly = typeof import("plotly.js-basic-dist-min");

/** Plotly, loaded only when a chart is shown, colored from the design tokens. */
export function Plot({ data, label, x, y, layout, height = 300 }: { data: Trace[]; label: string; x?: string; y?: string; layout?: Record<string, unknown>; height?: number }) {
  const element = useRef<HTMLDivElement>(null);
  const theme = useTheme();
  const [failed, setFailed] = useState(false);
  const library = useRef<Plotly | null>(null);

  // Purged only on unmount: new data redraws the existing chart, so live charts do not flicker.
  useEffect(() => {
    const node = element.current;
    return () => { if (node) library.current?.purge(node); };
  }, []);

  useEffect(() => {
    const node = element.current;
    if (!node) return;
    let plotly: Plotly | null = null;
    let gone = false;
    let observer: ResizeObserver | null = null;
    import("plotly.js-basic-dist-min")
      .then((module) => {
        if (gone) return;
        plotly = (module as unknown as { default: Plotly }).default ?? (module as Plotly);
        library.current = plotly;
        const css = getComputedStyle(document.documentElement);
        const token = (name: string) => css.getPropertyValue(name).trim();
        const axis = { gridcolor: token("--hairline") || "#8884", zerolinecolor: token("--hairline") || "#8884", automargin: true };
        void plotly.react(
          node,
          data as never,
          {
            height,
            margin: { l: 48, r: 12, t: 8, b: 40 },
            paper_bgcolor: "rgba(0,0,0,0)",
            plot_bgcolor: "rgba(0,0,0,0)",
            font: { color: token("--ink"), family: getComputedStyle(node).fontFamily, size: 12 },
            colorway: [1, 2, 3, 4, 5, 6, 7, 8].map((n) => token(`--chart-${n}`)),
            hovermode: "closest",
            showlegend: data.length > 1,
            uirevision: "keep", // a zoomed chart stays zoomed when points arrive
            legend: { orientation: "h", y: 1.12 },
            ...layout,
            xaxis: { ...axis, title: { text: x }, ...(layout?.xaxis as object) },
            yaxis: { ...axis, title: { text: y }, ...(layout?.yaxis as object) },
          } as never,
          { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d"] } as never,
        );
        observer = new ResizeObserver(() => void plotly?.Plots.resize(node));
        observer.observe(node);
      })
      .catch(() => setFailed(true));
    return () => {
      gone = true;
      observer?.disconnect();
    };
  }, [data, theme, x, y, layout, height]);

  async function svg() {
    const node = element.current as (HTMLDivElement & { data?: unknown; layout?: object }) | null;
    if (!node?.data || !library.current) return;
    // A file opened elsewhere has no page behind it, so the theme's background goes into the picture.
    const background = getComputedStyle(document.body).backgroundColor;
    const figure = { data: node.data, layout: { ...node.layout, width: node.clientWidth, height, paper_bgcolor: background } };
    save(await library.current.toImage(figure as never, { format: "svg", width: node.clientWidth, height }), `${fileName(label)}.svg`);
  }

  function csv() {
    const url = URL.createObjectURL(new Blob(["\ufeff", tracesToCsv(data)], { type: "text/csv;charset=utf-8" }));
    save(url, `${fileName(label)}.csv`);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  if (failed) return <p role="alert">The chart library could not be loaded.</p>;
  const button = "underline underline-offset-4 hover:text-foreground";
  return (
    <div className="w-full min-w-0">
      <div ref={element} role="figure" aria-label={label} className="w-full min-w-0" style={{ minHeight: height }} />
      <p className="flex justify-end gap-3 text-xs text-muted-foreground">
        <button type="button" className={button} aria-label={`Download ${label} as SVG`} onClick={() => void svg()}>SVG</button>
        <button type="button" className={button} aria-label={`Download the numbers of ${label} as CSV`} onClick={csv}>CSV</button>
      </p>
    </div>
  );
}
