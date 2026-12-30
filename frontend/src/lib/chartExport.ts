/** The numbers behind a chart, as CSV: one row per plotted point. */
export function tracesToCsv(traces: Record<string, unknown>[]): string {
  // A leading = + - @ would be run as a formula by spreadsheet programs, so text like that is quoted off.
  const cell = (value: unknown) => {
    let text = value === null || value === undefined ? "" : String(value);
    if (typeof value === "string" && /^[=+\-@\t\r]/.test(text)) text = `'${text}`;
    return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
  };
  const rows = ["series,x,y"];
  traces.forEach((trace, index) => {
    const x = Array.isArray(trace.x) ? trace.x : [];
    const y = Array.isArray(trace.y) ? trace.y : [];
    for (let i = 0; i < Math.max(x.length, y.length); i++) {
      rows.push([trace.name ?? `series ${index + 1}`, x[i], y[i]].map(cell).join(","));
    }
  });
  return rows.join("\r\n") + "\r\n";
}

export function save(href: string, name: string) {
  const link = document.createElement("a");
  link.href = href;
  link.download = name;
  link.click();
}

export const fileName = (label: string) => label.replace(/[^\p{L}\p{N} _-]+/gu, "").trim().slice(0, 80) || "chart";
