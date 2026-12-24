/**
 * 1. Overview Section — KPI summary, interactive history trend chart, snapshot, active model & activity feed.
 */

import { formatUtcTimestamp, getState } from "../state/store.js";
import { makeStatusBadge } from "../components/zoneTable.js";
import { renderHistoryTrendChart } from "../components/charts.js";

export function initOverviewView({ onNavigate, onInspectHistory }) {
  const kpiTotal = document.getElementById("ov-total-products");
  const kpiTotalSub = document.getElementById("ov-total-sub");
  const kpiZones = document.getElementById("ov-occupied-zones");
  const kpiZonesBadge = document.getElementById("ov-zones-badge");
  const kpiAlerts = document.getElementById("ov-alerts-count");
  const kpiAlertsSub = document.getElementById("ov-alerts-sub");
  const kpiLatency = document.getElementById("ov-latency");
  const kpiModelSub = document.getElementById("ov-model-sub");

  const trendChartHost = document.getElementById("ov-trend-chart");
  const snapWrap = document.getElementById("ov-snapshot-body");
  const modelMetaEl = document.getElementById("ov-model-summary");
  const activityList = document.getElementById("ov-activity-list");

  document.getElementById("ov-new-analysis-btn")?.addEventListener("click", () => onNavigate("analysis"));
  document.getElementById("ov-open-alerts-btn")?.addEventListener("click", () => onNavigate("alerts"));

  function render(state) {
    const latest = state.latestResult || (state.history && state.history[0]) || null;
    const alerts = state.alerts || [];
    const activeInfo = state.modelInfo?.active_model || null;

    if (latest) {
      const zones = latest.zones || [];
      const occupied = zones.filter((z) => Number(z.count) > 0).length;
      const latestAlertsCount = zones.filter((z) => z.count === 0 || z.is_low_stock || z.has_empty_gap).length;

      kpiTotal.textContent = String(latest.total_count ?? 0);
      kpiTotalSub.textContent = `visible · ${latest.filename || "latest run"}`;
      kpiZones.textContent = `${occupied} / ${Math.max(1, zones.length)}`;
      kpiZonesBadge.replaceChildren(
        makeStatusBadge(
          latest.stock_status || "ok",
          String(latest.stock_status || "ok").toUpperCase()
        )
      );
      kpiAlerts.textContent = String(alerts.length || latestAlertsCount);
      kpiAlertsSub.textContent = latestAlertsCount > 0 ? `${latestAlertsCount} flagged in latest` : `${alerts.length} recorded across runs`;
      kpiLatency.textContent = `${Number(latest.latency_ms || 0).toFixed(1)} ms`;
      kpiModelSub.textContent = latest.model_version || (activeInfo?.model_version ?? "—");
    } else {
      kpiTotal.textContent = "—";
      kpiTotalSub.textContent = "No analysis run yet";
      kpiZones.textContent = "—";
      kpiZonesBadge.replaceChildren(makeStatusBadge("neutral", "READY"));
      kpiAlerts.textContent = String(alerts.length);
      kpiAlertsSub.textContent = alerts.length ? "from persisted history" : "No active alerts";
      const p50 = state.monitoring?.summary?.latency_p50_ms;
      kpiLatency.textContent = p50 ? `${p50} ms` : "—";
      kpiModelSub.textContent = activeInfo?.model_version || "Waiting";
    }

    if (trendChartHost) {
      renderHistoryTrendChart(trendChartHost, state.history || []);
    }

    // Active Model Summary Card
    modelMetaEl.replaceChildren();
    if (!activeInfo) {
      modelMetaEl.innerHTML = "<p class='scope-note card-pad'>Loading model metadata…</p>";
    } else {
      const fullTest = state.modelInfo?.evaluations?.full_dataset?.test?.test_detection;
      const shardTest = state.modelInfo?.evaluations?.shard0_baseline?.test_detection;
      const evalRef = fullTest
        ? `Full Test mAP@0.5: ${Number(fullTest.map_50).toFixed(4)}`
        : shardTest
          ? `Shard-0 Test mAP@0.5: ${Number(shardTest.map_50).toFixed(4)}`
          : "Pending evaluation";

      const rows = [
        ["Architecture", activeInfo.architecture],
        ["Active Version", activeInfo.model_version],
        ["Input Resolution", `${activeInfo.image_size} px`],
        ["Default Thresholds", `conf ${activeInfo.conf_threshold} · iou ${activeInfo.iou_threshold} · max_det ${activeInfo.max_det}`],
        ["Checkpoint State", activeInfo.model_loaded ? `Loaded (${activeInfo.device})` : "Not Loaded"],
        ["Reference Eval", evalRef],
      ];
      for (const [k, v] of rows) {
        const div = document.createElement("div");
        div.className = "activity-row";
        const spanK = document.createElement("span");
        spanK.className = "scope-note";
        spanK.textContent = k;
        const spanV = document.createElement("span");
        spanV.className = "mono-sm";
        spanV.textContent = String(v);
        div.append(spanK, spanV);
        modelMetaEl.appendChild(div);
      }
    }

    // Latest Analysis Snapshot
    snapWrap.replaceChildren();
    if (!latest) {
      const empty = document.createElement("div");
      empty.className = "empty-state-box";
      empty.innerHTML = "<p><strong>No shelf inspection snapshot yet</strong></p><p class='scope-note'>Upload a shelf photo or pick a held-out sample in Image Analysis to inspect detections and zone counts.</p>";
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-primary btn-sm";
      btn.textContent = "Go to Image Analysis";
      btn.addEventListener("click", () => onNavigate("analysis"));
      empty.appendChild(btn);
      snapWrap.appendChild(empty);
    } else {
      const row = document.createElement("div");
      row.className = "snapshot-row";

      const img = document.createElement("img");
      img.className = "snapshot-thumb";
      img.alt = `Latest analyzed shelf photo ${latest.filename || ""}`;
      if (state.latestResult && state.loadedImage && (!latest.event_id || state.latestResult.event_id === latest.event_id)) {
        img.src = state.loadedImage.src;
      } else if (latest.event_id && latest.has_image !== false) {
        img.src = `/history/${encodeURIComponent(latest.event_id)}/image`;
      } else {
        img.hidden = true;
      }

      const info = document.createElement("div");
      info.className = "field";
      const title = document.createElement("strong");
      title.textContent = latest.filename || "Latest upload";
      const timeMeta = document.createElement("span");
      timeMeta.className = "mono-sm";
      timeMeta.textContent = `${formatUtcTimestamp(latest.timestamp)} · ${latest.total_count} visible items · Min ${latest.low_stock_threshold}`;

      const zonesLine = document.createElement("p");
      zonesLine.className = "scope-note";
      zonesLine.textContent = (latest.zones || [])
        .map((z) => `${z.zone_name}: ${z.count} (${z.count === 0 ? "EMPTY" : z.is_low_stock ? "LOW" : "OK"})`)
        .join(" · ");

      const actions = document.createElement("div");
      actions.style.marginBlockStart = "0.5rem";
      const inspectBtn = document.createElement("button");
      inspectBtn.type = "button";
      inspectBtn.className = "btn-secondary btn-sm";
      inspectBtn.textContent = "Inspect Side by Side";
      inspectBtn.addEventListener("click", () => {
        if (latest.event_id && (!state.latestResult || state.latestResult.event_id !== latest.event_id)) {
          onInspectHistory(latest.event_id);
        } else {
          onNavigate("analysis");
        }
      });
      actions.appendChild(inspectBtn);

      info.append(title, timeMeta, zonesLine, actions);
      row.append(img, info);
      snapWrap.appendChild(row);
    }

    // Recent Prediction Activity
    activityList.replaceChildren();
    const history = state.history || [];
    if (history.length === 0) {
      const empty = document.createElement("div");
      empty.className = "empty-state-box";
      empty.innerHTML = "<p><strong>No recent prediction activity</strong></p><p class='scope-note'>Completed analyses are persisted automatically in history and shown here.</p>";
      activityList.appendChild(empty);
    } else {
      for (const item of history.slice(0, 6)) {
        const row = document.createElement("div");
        row.className = "activity-row";

        const left = document.createElement("div");
        const name = document.createElement("strong");
        name.textContent = `${item.filename} (${item.total_count} visible items)`;
        const sub = document.createElement("p");
        sub.className = "scope-note";
        const flagged = item.flagged_zones?.length ? `Flagged: ${item.flagged_zones.join(", ")}` : "All zones healthy";
        sub.textContent = `${formatUtcTimestamp(item.timestamp)} · ${flagged}`;
        left.append(name, sub);

        const right = document.createElement("div");
        right.className = "viewer-tool-group";
        const st = item.stock_status || "ok";
        right.appendChild(makeStatusBadge(st, st.toUpperCase()));
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn-ghost btn-sm";
        btn.textContent = "Inspect";
        btn.addEventListener("click", () => onInspectHistory(item.event_id));
        right.appendChild(btn);

        row.append(left, right);
        activityList.appendChild(row);
      }
    }
  }

  return { render: () => render(getState()) };
}
