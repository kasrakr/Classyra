# UI components

shadcn structure (`components.json`), written for Classyra's tokens on Radix primitives.
`npx shadcn@latest add <name>` installs further components here; review them for radius and color before use.

| File | Use | Notes |
|---|---|---|
| `button` | Actions | `default` is the one primary action on a view; `outline`, `ghost`; `asChild` for links |
| `input` | Text and numbers | Always pair with a `<label>`; set `aria-invalid` on errors |
| `select` | One of a few options | Label the trigger |
| `dialog` | Focused task | `title` and `description` are required |
| `tooltip` | Name an icon button | Needs `TooltipProvider` (in `app/providers`) |
| `tabs` | Views of one subject | Keyboard arrows move between tabs |
| `table` | Tabular information | Right-align numbers with `text-right numeric` |
| `badge` | Status | Pair color with a word and, for errors, an icon |
| `toaster` | Outcome of a background action | `toast.success/error` from `sonner` |
| `skeleton` | Loading | Not a stand-in for missing data |
| `empty-state` | Nothing yet, or not built yet | Say which, and offer a real next step |
