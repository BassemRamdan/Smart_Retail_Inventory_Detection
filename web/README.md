# Retail Vision Frontend (`web/`)

Modular, dependency-free ES Module + CSS Design Token frontend served directly by FastAPI at `http://127.0.0.1:8000/`.

## Structure

- `index.html` — Semantic application shell with 236 px navigation rail, responsive mobile drawer, light-first header with theme switcher (`Light` / `Dark` / `Auto`), and lazy-populated view containers.
- `styles/`
  - `tokens.css` — Color, typography, elevation, and spacing tokens (`#F7FAF8` light primary surface, `#005C55` emerald teal accent, `light-dark()` + `[data-theme="dark"]` parity).
  - `layout.css` — Responsive grid & `@container` layout rules for desktop, tablet, and mobile.
  - `components.css` — Cards, KPI stat blocks, sticky data tables, dropzone, zoomable dual-pane inspection canvases, badges, and focus-visible states.
- `js/`
  - `main.js` — View router, theme persistence, initialization, and API event bindings.
  - `state/store.js` — Centralized reactive client state across the 7 views.
  - `services/apiClient.js` — Typed Fetch wrapper for all REST endpoints (`/health`, `/predict`, `/samples`, `/history`, `/alerts`, `/feedback`, `/model-info`, `/monitoring`).
  - `components/` — Reusable UI modules (`canvasViewer.js`, `zoneTable.js`, `toast.js`).
  - `views/` — Dedicated page renderers (`overviewView.js`, `analysisView.js`, `zonesView.js`, `alertsView.js`, `historyView.js`, `modelView.js`, `monitoringView.js`).
