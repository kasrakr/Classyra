# UI Design System — The Computational Atelier

## 1. Art direction
A research bench: printed lab notebook in the light theme, instrument panel in a dim room in the dark theme. Information sits on a ruled, open surface and is divided by alignment and hairlines, not boxed into cards. The one memorable element is the **process rail**; everything else stays quiet.

## 2. Color tokens
| Token | Light ("chalk") | Dark ("graphite") | Use |
|---|---|---|---|
| `--canvas` | `#ECEEEA` | `#12161A` | page |
| `--surface` | `#F8F9F6` | `#1B2126` | working areas |
| `--ink` | `#171C21` | `#E6E9E4` | text |
| `--muted` | `#515C65` | `#A3AFB8` | secondary text |
| `--line` | `#76828C` | `#687781` | control borders, axes |
| `--hairline` | `#CDD2CE` | `#2C353C` | decorative rules only |
| `--signal` | `#B93815` | `#FF7A52` | primary action, current step, focus |
| `--on-signal` | `#FFFFFF` | `#1A0B06` | text on signal |
| `--danger` | `#A30D45` | `#FF7BA5` | errors, destructive (always with icon and text) |
| `--success` | `#1F6B47` | `#6FD3A0` | completed |
| `--warning` | `#7A5200` | `#E8B84E` | caution |

The neutrals are cool (green-grey chalk, blue graphite). Computed contrast: all text tokens are at least 4.5:1 and `--line` at least 3:1 on both canvas and surface in both themes. `--hairline` must not carry meaning.

## 3. Chart colors
Categorical, in fixed order:

| # | Light | Dark | Dash / marker |
|---|---|---|---|
| 1 | `#1F5F99` | `#6FB1F0` | solid, circle |
| 2 | `#B25E00` | `#F0A04B` | dash, square |
| 3 | `#00795C` | `#4CCBA4` | dot, diamond |
| 4 | `#9C3D7A` | `#E28AC0` | dash-dot, triangle |
| 5 | `#5F6B2E` | `#B5C46A` | long dash, cross |
| 6 | `#6A52B3` | `#B29DF2` | solid, x |
| 7 | `#007C8F` | `#4FC7D9` | dash, star |
| 8 | `#8A4B32` | `#D99A7C` | dot, hexagon |

Never rely on color alone; verify with a color-vision simulator in Phase 1. Semantic roles: train = 1, validation = 2, test = 3, everywhere. Sequential (confusion matrix): single-hue ramp of color 1 with values printed in cells. Diverging (correlation): color 1 ↔ neutral ↔ color 2. More than 8 classes: highlight selected, grey the rest, or use a sorted table.

## 4. Typography
Self-hosted through Fontsource (OFL-1.1), so no font CDN is contacted.

| Role | Face | Fallback |
|---|---|---|
| Display, page titles | Bricolage Grotesque | `ui-sans-serif, system-ui, sans-serif` |
| Interface and body | Atkinson Hyperlegible Next | `system-ui, sans-serif` |
| Metrics, IDs, timestamps | Martian Mono (condensed width) | `ui-monospace, Consolas, monospace` |

Scale (px): 12, 14 (UI default), 16, 20, 25, 31, 39. Numbers use tabular figures and align right. Sentence case throughout.

## 5. Space, borders, radius, motion
- 4 px grid: 4, 8, 12, 16, 24, 32, 48, 64.
- Radius by role: tables and plot areas 0; inputs and buttons 3; dialogs and popovers 8. Pills only for status.
- 1 px rules; shadows only on floating layers.
- Motion: 120 ms for controls, 200 ms for panels, ease-out. Motion shows a state change. No entrance animations. `prefers-reduced-motion` removes movement and stops shader animation.

## 6. Brand
A geometric "C" built from an open square arc with one notch in the signal color (inline SVG), followed by "Classyra" set in Bricolage Grotesque.

## 7. Navigation
```
[C] Classyra   Overview  Datasets  Experiments  Reports  Settings     [⌘K] [theme]
──────────────────────────────────────────────────────────────────────────────────
 1 Data ── 2 Inspect ── 3 Task & split ── 4 Prepare ── 5 Model ── 6 Train ── 7 Evaluate
 ✓ adult v2  ✓           ● editing          locked
```
The top bar holds the library areas. The process rail appears inside a working context and is numbered because it is a real sequence. Each step shows its true state (done, current, needs attention, locked with reason). Statistical Analysis is part of Inspect; Preprocessing is Prepare; Model Studio is Model; Prediction Studio opens from a finished run.

## 8. Responsive
- ≥1200 px: main area plus a right-hand inspector.
- 768–1199 px: inspector becomes a drawer.
- <768 px: rail becomes a "Step 3 of 7" menu; tables scroll horizontally or become key/value rows. Phone use is for reading status, not the main target.

## 9. Accessibility
WCAG 2.2 AA target. 2 px signal focus ring with offset; full keyboard paths; labelled inputs; every chart has a text summary and a data table view; job progress announced politely at milestones, not on every update.

## 10. Wireframes
Contents shown in `<angle brackets>` are placeholders for real data.

### Overview
```
Your bench
─────────────────────────────────────────────────────────────────
Continue: <experiment>  step 5 of 7                   [Resume]
─────────────────────────────────────┬───────────────────────────
Recent runs                          │ Running now
<name>  <model>  <val metric> <when> │ <task>  <stage>  [Cancel]
<name>  <model>  <state>      <when> │
─────────────────────────────────────┼───────────────────────────
Datasets  <name> <modality> <rows>   │ Fashionpedia: <state> [Set up]
Empty library: "Import your first dataset" [Import] [Set up Fashionpedia]
```

### Dataset Import
```
Import a dataset
Type: (•) Tabular ( ) Image ( ) Text            │ Accepted
┌──────────── Mercury uploader ────────────┐    │ .csv .parquet
│   Choose a file, or drop one here         │    │ up to <limit>
│   ═══════ channel = real bytes sent ═════ │    │
└──────────────────────────────────────────┘    │ What happens next
Sent ✓ → Validating ● → Fingerprinting ○ → Ready ○
[error: what failed, how to fix]  [Retry] [Choose another]
```
The check mark and "Ready" appear only when the backend task succeeds.

### Dataset Explorer
```
<dataset> v<n>   <fingerprint>   <rows> × <cols>
[Preview] [Columns] [Distributions] [Missing] [Labels]
───────────────┬───────────────────────────────┬─────────────────
Columns        │ Histogram / bar of selection  │ Inspector
 age    num    │                               │ type, missing,
 job    cat    ├───────────────────────────────┤ unique, stats,
 ...           │ Sample rows or image contact  │ warnings
               │ sheet with boxes              │
```

### Model Studio
```
Model  <experiment>
──────────────┬──────────────────────────┬────────────────────────
Models        │ Settings (from schema)   │ Run summary
Classical     │ learning rate  [    ]    │ data <v>, split <id>
 ○ Logistic   │ epochs         [    ]    │ preprocessing <summary>
 ○ Forest     │ class weights  [on ]     │ seed [42]  device <auto>
Deep          │ Advanced ▸               │ warnings
 ● MLP        │                          │ [Start training]
```

### Training Run
```
Run <n>  <model>   ● Training                        [Cancel run]
Queued ✓ — Loading ✓ — Fitting ● — Validating ○ — Saving ○
epoch <i>/<N>   elapsed <t>
───────────────────────────────────────┬─────────────────────────
Loss and validation metric by epoch    │ Configuration (frozen)
(only for models that report epochs)   │ Environment
───────────────────────────────────────┴─────────────────────────
Log  <timestamp> <message>
```

### Experiment Comparison
```
Compare <k> runs          [banner: split differs — not ranked]
──────────────┬───────────┬───────────┬───────────
Metric (val)  │ run A     │ run B     │ run C
macro F1      │ <v>       │ <v>       │ N/A (why)
──────────────┴───────────┴───────────┴───────────
[x] Only differing settings    learning rate │ .. │ .. │ ..
Overlaid curves / per-label dot plot        [Export CSV]
```

### Prediction Studio
```
Predict with <run>   <model>  <task>
[Single] [Batch]
─────────────────────────────┬──────────────────────────────
Input: generated fields,     │ Result: label(s)
text box, or image drop      │ score bars with threshold mark
[Predict]                    │ "scores are not probabilities" if so
                             │ [Export]
```

## 11. 21st.dev research log
Checked on the listing pages in December 2026. Component source generally needs a free account, so only Mercury Upload's source (supplied by the owner) has been read. Re-check license and dependencies at install time.

| Component / pattern | Why it fits | Listed dependencies | Customize | Verdict |
|---|---|---|---|---|
| [Mercury Upload](https://21st.dev/@support_596fe4b8/components/mercury-upload) (MIT) | Progress is physical; memorable at the one import moment | framer-motion | see below | Adopt, adapted |
| [ReUI Data Grid Table](https://21st.dev/@sean0205/components/data-grid-table/expandable-row-table) (MIT) | Preview and run tables with sorting, pagination, expandable rows | @tanstack/react-table, @dnd-kit/*, lucide-react, class-variance-authority | drop drag-and-drop if unused, demo avatars and remote images; server pagination; dense, square | Evaluate Phase 2 |
| [ReUI Stepper](https://21st.dev/@sean0205/components/stepper) (MIT) | Basis for the process rail | not listed | locked reasons, links, real states, compact form | Not adopted: a plain list of links meets the need |
| [Origin UI Stepper](https://21st.dev/@originui/components/stepper) (MIT) | Alternative rail / import stages | lucide-react, @radix-ui/react-icons | same | Not adopted in Phase 1 |
| [Rail Panel Sidebar](https://21st.dev/@dhxwhy/components/rail-panel-sidebar) (MIT) | Navigation reference: a rail plus context, with the active section marked | lucide-react | borrowed `aria-current` and the single active marker only | Reviewed Phase 1; no code copied |
| [Line Chart](https://21st.dev/@my/components/chart-line) (MIT) | Data-visualization reference: snapping crosshair with one tooltip for all series | 21st.dev registry install | use as Plotly unified hover; no scroll-draw animation (no entrance animations) | Reviewed Phase 1; apply Phase 6 |
| Table, file tree, empty state categories | Schema browser, archive contents, first-run states | per component | to be chosen | Not yet selected |

No dashboard template is used.

### Mercury Upload adaptation (from the supplied source)
Target: `frontend/src/components/ui/mercury-upload.tsx`. Dependency: `framer-motion` (MIT).

| Finding in the source | Change |
|---|---|
| `enableSound` defaults to true and sound helpers are stubs | Remove all sound code and props |
| `autoplay` uploads a fake file | Remove |
| Progress is simulated when `progress` is absent | Controlled only: `status`, `progress | null`, `stage`; no simulation |
| "Uploaded" and check appear when progress reaches 1 | Success only when the backend confirms |
| No error, retry or cancel state; progress can only rise | Add them; reset progress on retry |
| Hidden input has no `accept` | A real button opens the input, described by the accepted-file hint |
| Render loop runs even when idle; no context-loss handling | Stop the loop when nothing moves; fall back on context loss |
| Hard-coded dark colors and system font | Use theme tokens |
| Single file | Keep; folders are a separate, explained control beside it |

Keep: the non-WebGL fallback and reduced-motion path (both to be tested).

### Phase 1 notes
The two Phase 1 references were read from their listing summaries; their source was not installed, so no
21st.dev code or dependency is in the app. The components in `frontend/src/components/ui` follow the
shadcn structure on Radix primitives and were written by hand because the shadcn registry was not reachable.
Added dependencies: radix-ui, lucide-react, sonner, class-variance-authority, clsx, tailwind-merge, and the
three Fontsource packages. Plotly.js and framer-motion are not installed yet.

Not done yet: the command palette (⌘K), the color-vision check of the chart colors (no chart exists), and the
right-hand inspector (nothing to inspect).

### Phase 2 notes
Mercury Upload is installed with the adaptation above (`mercury-upload.tsx`, shader in `mercury-shader.ts`).
The fill follows bytes reported by `XMLHttpRequest`; server work shows the stage name and no percentage.
The import wizard is a numbered six-step bar inside the process rail's Data step. Dataset pages are the Inspect step.
The annotation inspector is a dialog. Data Grid and Stepper candidates were not needed.

### Phase 3 notes
Charts use a small Plotly wrapper (`components/charts/Plot.tsx`) colored from the design tokens. Each chart has a
text label, and the values behind the main ones are also in tables. The pipeline editor is a numbered column in the
style of the process rail. The color-vision check of the chart colors is still not done.

### Phase 4 notes
Model Studio is a numbered column (target, preprocessing, model, validation) beside a review panel that must pass
before a run can start. Models are chosen from a list, not from cards. The run page shows state and log first,
then test results, training-time results, the search table and a record of the configuration.

### Phase 5 notes
Neural network setup reuses the numbered column and review panel. The Training Center shows a grid of current
values, then loss, metric and recent-batch charts that update in place, the log (which follows the newest line)
and the list of runs. A state is shown only when the backend has reported it.

### Phase 6 notes
The evaluation workspace has a summary line, one central figure per tab, a row inspector and a context panel.
Metrics are a ruled list, not cards. Chart series differ by dash or fill pattern as well as color.
