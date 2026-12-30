// The basic build (scatter, bar, pie) has the same API as the full library.
declare module "plotly.js-basic-dist-min" {
  import * as Plotly from "plotly.js";
  export = Plotly;
}
