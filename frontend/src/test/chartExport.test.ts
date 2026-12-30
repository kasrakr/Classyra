import { describe, expect, it } from "vitest";
import { fileName, tracesToCsv } from "@/lib/chartExport";

describe("chart export", () => {
  it("writes one row per point and defuses spreadsheet formulas", () => {
    const csv = tracesToCsv([{ name: "val, F1", x: ["=cmd()", "کفش"], y: [-0.5, null] }, { x: [1], y: [2] }]);
    expect(csv.split("\r\n")).toEqual(["series,x,y", '"val, F1",\'=cmd(),-0.5', '"val, F1",کفش,', "series 2,1,2", ""]);
  });

  it("keeps letters of any language in file names", () => {
    expect(fileName("F1 by class: کفش / test")).toBe("F1 by class کفش  test");
  });
});
