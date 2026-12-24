/**
 * 7. System Monitoring View — API health, latency chart, percentiles, drift status, review queue, auditor feedback.
 */

import { getState } from "../state/store.js";
import { makeStatusBadge } from "../components/zoneTable.js";
import { showToast } from "../components/toast.js";
import { renderLatencyChart } from "../components/charts.js";

export function initMonitoringView({ onRefreshMonitoring, onSubmitFeedback }) {
  const statsGrid = document.getElementById("mon-stats-grid");
  const latencyChartHost = document.getElementById("mon-latency-chart");
  const driftBadge = document.getElementById("mon-drift-badge");
  const driftDesc = document.getElementById("mon-drift-desc");
  const reviewTbody = document.getElementById("mon-review-tbody");
  const feedbackForm = document.getElementById("mon-feedback-form");
  const fbEventInput = document.getElementById("mon-fb-event-id");
  const fbPredInput = document.getElementById("mon-fb-pred");
  const fbTrueInput = document.getElementById("mon-fb-true");
  const fbNotesInput = document.getElementById("mon-fb-notes");
  const fbStatus = document.getElementById("mon-fb-status");

  document.getElementById("mon-refresh-btn")?.addEventListener("click", () => onRefreshMonitoring());

  fbEventInput?.addEventListener("input", () => {
    fbEventInput.dataset.userEdited = "true";
  });

  feedbackForm?.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!fbEventInput.value.trim()) {
      showToast("Select or run an analysis first so an Event ID is available.", "error");
      return;
    }
    try {
      const res = await onSubmitFeedback({
        eventId: fbEventInput.value.trim(),
        predictedCount: Number(fbPredInput.value),
        trueCount: Number(fbTrueInput.value),
        notes: fbNotesInput.value.trim(),
      });
      fbStatus.textContent = `Recorded feedback (absolute error: ${res.abs_error} items).`;
      showToast("Auditor feedback recorded.", "success");
    } catch (err) {
      fbStatus.textContent = `Error: ${err.message}`;
      showToast(err.message, "error");
    }
  });

  function render() {
    const state = getState();
    const health = state.health;
    const mon = state.monitoring || {};
    const summary = mon.summary || {};
    const drift = mon.drift || {};
    const queue = mon.review_queue || {};

    statsGrid.replaceChildren();
    const items = [
      ["API & Model Health", health?.model_loaded ? `Ready (${health.device || health.backend})` : "Degraded"],
      ["Total Requests", String(summary.total_requests ?? 0)],
      ["P50 / P95 Latency", `${summary.latency_p50_ms ?? 0} / ${summary.latency_p95_ms ?? 0} ms`],
      ["Mean Confidence", `${((summary.mean_confidence ?? 0) * 100).toFixed(1)}%`],
      ["Live Counting MAE", summary.live_counting_mae != null ? `${summary.live_counting_mae} (${summary.labeled_feedback_count ?? 0} labeled)` : "No feedback yet"],
      ["Review Queue", `${queue.pending_count ?? 0} pending`],
    ];
    for (const [k, v] of items) {
      const card = document.createElement("article");
      card.className = "kpi-card";
      const lbl = document.createElement("span");
      lbl.className = "kpi-label";
      lbl.textContent = k;
      const val = document.createElement("strong");
      val.className = "mono";
      val.style.fontSize = "1rem";
      val.textContent = v;
      card.append(lbl, val);
      statsGrid.appendChild(card);
    }

    if (latencyChartHost) {
      renderLatencyChart(latencyChartHost, state.history || [], mon);
    }

    const dStatus = drift.status || "no_data";
    driftBadge.replaceChildren(
      makeStatusBadge(dStatus === "healthy" ? "ok" : dStatus === "no_data" ? "neutral" : "low", dStatus.toUpperCase())
    );
    driftDesc.textContent = drift.alerts?.length
      ? drift.alerts.join(" ")
      : drift.events_checked
        ? `Checked ${drift.events_checked} request(s): brightness z-score ${drift.brightness_z_score}, nominal confidence.`
        : "No inference telemetry logged yet.";

    reviewTbody.replaceChildren();
    const recent = queue.recent || [];
    if (recent.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 5;
      td.className = "scope-note";
      td.style.textAlign = "center";
      td.style.padding = "1.5rem";
      td.textContent = "No high-uncertainty or empty-shelf items currently queued for review.";
      tr.appendChild(td);
      reviewTbody.appendChild(tr);
    } else {
      for (const r of recent) {
        const tr = document.createElement("tr");
        const tdFile = document.createElement("td");
        tdFile.textContent = r.filename || "upload";
        const tdCnt = document.createElement("td");
        tdCnt.className = "num-cell";
        tdCnt.style.textAlign = "end";
        tdCnt.textContent = String(r.total_count ?? 0);
        const tdUnc = document.createElement("td");
        tdUnc.className = "num-cell";
        tdUnc.style.textAlign = "end";
        tdUnc.textContent = `${((r.uncertain_share ?? 0) * 100).toFixed(1)}%`;
        const tdSt = document.createElement("td");
        tdSt.appendChild(makeStatusBadge(r.stock_status === "empty" ? "empty" : "low", (r.stock_status || "pending").toUpperCase()));
        const tdId = document.createElement("td");
        tdId.className = "mono-sm";
        tdId.textContent = r.event_id;
        tr.append(tdFile, tdCnt, tdUnc, tdSt, tdId);
        reviewTbody.appendChild(tr);
      }
    }

    const latest = state.latestResult || state.history?.[0];
    if (latest?.event_id && fbEventInput.dataset.userEdited !== "true") {
      fbEventInput.value = latest.event_id;
      fbPredInput.value = String(latest.total_count ?? 0);
      if (document.activeElement !== fbTrueInput) {
        fbTrueInput.value = String(latest.total_count ?? 0);
      }
    }
  }

  return { render };
}
