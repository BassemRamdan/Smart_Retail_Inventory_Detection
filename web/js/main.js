/**
 * Retail Vision application entry point: wires navigation, theme, state, and real API hydration.
 */

import {
  fetchAlerts,
  fetchHealth,
  fetchHistory,
  fetchHistoryDetail,
  fetchHistoryImageFile,
  fetchModelInfo,
  fetchMonitoring,
  fetchSamples,
  submitFeedback,
} from "./services/apiClient.js";
import { getState, setState, subscribe } from "./state/store.js";
import { makeStatusBadge } from "./components/zoneTable.js";
import { showToast } from "./components/toast.js";
import { initOverviewView } from "./views/overviewView.js";
import { initAnalysisView, loadImageElement } from "./views/analysisView.js";
import { initZonesView } from "./views/zonesView.js";
import { initAlertsView } from "./views/alertsView.js";
import { initHistoryView } from "./views/historyView.js";
import { initModelView } from "./views/modelView.js";
import { initMonitoringView } from "./views/monitoringView.js";

const VIEW_TITLES = {
  overview: "Overview",
  analysis: "Image Analysis",
  zones: "Shelf Zone Analysis",
  alerts: "Low-Stock Alerts",
  history: "Analysis History",
  model: "Model Information",
  monitoring: "System Monitoring",
};

const navRail = document.getElementById("nav-rail");
const mobileBackdrop = document.getElementById("mobile-backdrop");
const mobileMenuBtn = document.getElementById("mobile-menu-btn");
const topbarTitle = document.getElementById("topbar-view-title");
const apiHealthBadge = document.getElementById("api-health-badge");
const railHealthBadge = document.getElementById("rail-health-badge");
const railModelMeta = document.getElementById("rail-model-meta");
const themeBtn = document.getElementById("theme-toggle-btn");
const themeLabel = document.getElementById("theme-label");

function closeMobileDrawer() {
  if (navRail) navRail.dataset.mobileOpen = "false";
  if (mobileBackdrop) mobileBackdrop.hidden = true;
  if (mobileMenuBtn) mobileMenuBtn.setAttribute("aria-expanded", "false");
}

function setActiveView(viewName) {
  if (!VIEW_TITLES[viewName]) return;
  document.querySelectorAll(".view-section").forEach((sec) => {
    sec.hidden = sec.id !== `view-${viewName}`;
  });
  document.querySelectorAll("[data-nav]").forEach((btn) => {
    const active = btn.getAttribute("data-nav") === viewName;
    if (active) {
      btn.setAttribute("aria-current", "page");
    } else {
      btn.removeAttribute("aria-current");
    }
  });
  if (topbarTitle) topbarTitle.textContent = VIEW_TITLES[viewName];
  closeMobileDrawer();
  setState({ activeView: viewName });
}

themeBtn?.addEventListener("click", () => {
  const cur = getState().theme;
  const next = cur === "light" ? "dark" : "light";
  if (next === "dark") {
    document.documentElement.setAttribute("data-theme", "dark");
  } else {
    document.documentElement.removeAttribute("data-theme");
  }
  themeBtn.setAttribute("aria-pressed", String(next === "dark"));
  themeLabel.textContent = next === "dark" ? "Dark" : "Light";
  setState({ theme: next });
});

mobileMenuBtn?.addEventListener("click", () => {
  const open = navRail?.dataset.mobileOpen === "true";
  navRail.dataset.mobileOpen = String(!open);
  mobileBackdrop.hidden = open;
  mobileMenuBtn.setAttribute("aria-expanded", String(!open));
});

mobileBackdrop?.addEventListener("click", closeMobileDrawer);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeMobileDrawer();
});

document.getElementById("topbar-new-btn")?.addEventListener("click", () => setActiveView("analysis"));

async function hydrateOperationalData() {
  const [histRes, alertRes, monRes] = await Promise.allSettled([
    fetchHistory(50),
    fetchAlerts(100),
    fetchMonitoring(),
  ]);
  const patch = {};
  if (histRes.status === "fulfilled") patch.history = histRes.value.items || [];
  if (alertRes.status === "fulfilled") patch.alerts = alertRes.value.alerts || [];
  if (monRes.status === "fulfilled") patch.monitoring = monRes.value;
  setState(patch);
}

async function bootstrap() {
  let analysisApi = null;

  async function inspectHistoryRun(eventId) {
    try {
      const detail = await fetchHistoryDetail(eventId);
      if (detail.has_image) {
        const file = await fetchHistoryImageFile(eventId, detail.filename);
        await analysisApi.selectLocalFile(file, detail.filename, detail);
      } else {
        setState({ latestResult: detail });
      }
      setActiveView("analysis");
      showToast(`Loaded audit run ${detail.filename}`, "info");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  const overviewApi = initOverviewView({
    onNavigate: setActiveView,
    onInspectHistory: inspectHistoryRun,
  });

  analysisApi = initAnalysisView({
    onAnalysisComplete: async () => {
      await hydrateOperationalData();
    },
    onFeedbackSaved: async () => {
      await hydrateOperationalData();
    },
  });

  const zonesApi = initZonesView();

  const alertsApi = initAlertsView({
    onInspectHistory: inspectHistoryRun,
    onReanalyzeWithThreshold: async (thresh) => {
      setActiveView("analysis");
      await analysisApi.executeInference(thresh);
    },
  });

  const historyApi = initHistoryView({
    onInspectHistory: inspectHistoryRun,
    onRefreshHistory: hydrateOperationalData,
  });

  const modelApi = initModelView();

  const monitoringApi = initMonitoringView({
    onRefreshMonitoring: async () => {
      const mon = await fetchMonitoring();
      setState({ monitoring: mon });
      showToast("Monitoring refreshed.", "info");
    },
    onSubmitFeedback: async (payload) => {
      const out = await submitFeedback(payload);
      await hydrateOperationalData();
      return out;
    },
  });

  document.querySelectorAll("[data-nav]").forEach((btn) => {
    btn.addEventListener("click", () => setActiveView(btn.getAttribute("data-nav")));
  });

  subscribe((st) => {
    if (st.health) {
      const ok = Boolean(st.health.model_loaded);
      const label = ok ? `Ready (${st.health.device || st.health.backend})` : "Model Pending";
      apiHealthBadge?.replaceChildren(makeStatusBadge(ok ? "ok" : "empty", label));
      railHealthBadge?.replaceChildren(makeStatusBadge(ok ? "ok" : "empty", ok ? "Ready" : "Offline"));
    }
    if (st.modelInfo?.active_model && railModelMeta) {
      const m = st.modelInfo.active_model;
      railModelMeta.textContent = `${m.model_version} · ${m.image_size}px`;
    }
    overviewApi.render();
    analysisApi.render();
    zonesApi.render();
    alertsApi.render();
    historyApi.render();
    modelApi.render();
    monitoringApi.render();
  });

  window.addEventListener("resize", () => {
    if (getState().loadedImage) analysisApi.render();
  });

  const [healthRes, modelRes, samplesRes] = await Promise.allSettled([
    fetchHealth(),
    fetchModelInfo(),
    fetchSamples(),
  ]);
  const initialPatch = {};
  if (healthRes.status === "fulfilled") initialPatch.health = healthRes.value;
  if (modelRes.status === "fulfilled") initialPatch.modelInfo = modelRes.value;
  if (samplesRes.status === "fulfilled") initialPatch.samples = samplesRes.value.samples || [];
  setState(initialPatch);

  await hydrateOperationalData();
}

bootstrap().catch((err) => {
  showToast(`Initialization error: ${err.message}`, "error");
});
