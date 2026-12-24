/**
 * 4. Low-Stock Alerts View — persisted zone alerts, severity filter, threshold adjustment & inspect link.
 */

import { formatUtcTimestamp, getState } from "../state/store.js";
import { makeStatusBadge } from "../components/zoneTable.js";
import { showToast } from "../components/toast.js";

export function initAlertsView({ onInspectHistory, onReanalyzeWithThreshold }) {
  const tbody = document.getElementById("alerts-tbody");
  const navBadge = document.getElementById("nav-alerts-badge");
  const severityFilter = document.getElementById("alerts-severity-filter");
  const quickThreshInput = document.getElementById("alerts-quick-threshold");
  const applyThreshBtn = document.getElementById("alerts-apply-threshold-btn");

  severityFilter?.addEventListener("change", render);

  applyThreshBtn?.addEventListener("click", async () => {
    const val = Number(quickThreshInput?.value);
    if (!Number.isFinite(val) || val < 0) {
      showToast("Enter a valid non-negative visible item threshold.", "error");
      return;
    }
    const analysisThreshold = document.getElementById("low-stock-input");
    if (analysisThreshold) analysisThreshold.value = String(val);

    const state = getState();
    if (state.activeFile && onReanalyzeWithThreshold) {
      await onReanalyzeWithThreshold(val);
    } else if (state.history?.[0]?.event_id) {
      showToast(`Threshold updated to ${val}. Open or inspect a run in Image Analysis to evaluate.`, "info");
    } else {
      showToast(`Default low-stock threshold updated to ${val} items.`, "success");
    }
  });

  function render() {
    const state = getState();
    const alerts = state.alerts || [];
    const filterVal = severityFilter?.value || "all";

    if (navBadge) {
      navBadge.textContent = String(alerts.length);
      navBadge.hidden = alerts.length === 0;
    }
    if (quickThreshInput && document.activeElement !== quickThreshInput) {
      const current = state.latestResult?.low_stock_threshold ?? state.modelInfo?.active_model?.low_stock_threshold ?? 10;
      quickThreshInput.value = String(current);
    }

    const visible = filterVal === "all" ? alerts : alerts.filter((a) => a.severity === filterVal);

    tbody.replaceChildren();
    if (visible.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 7;
      td.className = "scope-note";
      td.style.textAlign = "center";
      td.style.padding = "2rem";
      td.textContent = alerts.length === 0
        ? "No low-stock or empty-shelf alerts recorded across completed runs."
        : "No alerts match the selected severity filter.";
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    for (const a of visible) {
      const tr = document.createElement("tr");

      const tdZone = document.createElement("td");
      tdZone.textContent = a.zone_name;

      const tdCount = document.createElement("td");
      tdCount.className = "num-cell";
      tdCount.style.textAlign = "end";
      tdCount.textContent = String(a.detected_count);

      const tdThresh = document.createElement("td");
      tdThresh.className = "num-cell";
      tdThresh.style.textAlign = "end";
      tdThresh.textContent = `${a.configured_threshold} (total ${a.total_threshold})`;

      const tdSev = document.createElement("td");
      const badgeState = a.severity === "critical" || a.severity === "high" ? "empty" : "low";
      tdSev.appendChild(makeStatusBadge(badgeState, a.severity.toUpperCase()));

      const tdReason = document.createElement("td");
      tdReason.className = "scope-note";
      tdReason.textContent = a.reason;

      const tdTime = document.createElement("td");
      tdTime.className = "mono-sm";
      tdTime.textContent = formatUtcTimestamp(a.timestamp);

      const tdRef = document.createElement("td");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-ghost btn-sm";
      btn.textContent = a.image_reference || a.event_id;
      btn.addEventListener("click", () => onInspectHistory(a.event_id));
      tdRef.appendChild(btn);

      tr.append(tdZone, tdCount, tdThresh, tdSev, tdReason, tdTime, tdRef);
      tbody.appendChild(tr);
    }
  }

  return { render };
}
