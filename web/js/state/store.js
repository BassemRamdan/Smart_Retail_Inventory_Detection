/**
 * Central state store for Retail Vision UI views, parameters, and backend telemetry.
 */

const initialState = {
  activeView: "overview",
  theme: "light", // primary light theme per UX specification, toggleable to dark
  health: null,
  modelInfo: null,
  monitoring: null,
  samples: [],
  history: [],
  alerts: [],
  activeFile: null,
  activeFilename: "",
  loadedImage: null,
  latestResult: null,
  showBoxes: true,
  showScores: false,
  showZones: true,
  zoomPercent: 100,
  isAnalyzing: false,
};

const listeners = new Set();
const state = { ...initialState };

export function getState() {
  return state;
}

export function setState(patch) {
  Object.assign(state, patch);
  for (const fn of listeners) {
    fn(state);
  }
}

export function subscribe(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function computeZoneThreshold(lowStockThreshold, zoneCount) {
  const low = Math.max(0, Number(lowStockThreshold || 0));
  const zones = Math.max(1, Number(zoneCount || 3));
  return Math.max(3, Math.ceil(low / zones));
}

export function formatUtcTimestamp(isoStr) {
  if (!isoStr) return "—";
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return String(isoStr);
  return d.toLocaleString(undefined, {
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}
