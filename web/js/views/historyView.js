/**
 * 5. Analysis History View — persisted prediction runs with right-aligned numerics and Inspect action.
 */

import { formatUtcTimestamp, getState } from "../state/store.js";
import { makeStatusBadge } from "../components/zoneTable.js";

export function initHistoryView({ onInspectHistory, onRefreshHistory }) {
  const tbody = document.getElementById("history-tbody");
  const refreshBtn = document.getElementById("history-refresh-btn");

  refreshBtn?.addEventListener("click", () => onRefreshHistory());

  function render() {
    const items = getState().history || [];
    tbody.replaceChildren();

    if (items.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 7;
      td.className = "scope-note";
      td.style.textAlign = "center";
      td.style.padding = "2rem";
      td.textContent = "No persisted analysis runs yet. Analyze an image to store its predictions, zones, and timestamp.";
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    for (const item of items) {
      const tr = document.createElement("tr");

      const tdTime = document.createElement("td");
      tdTime.className = "mono-sm";
      tdTime.textContent = formatUtcTimestamp(item.timestamp);

      const tdImg = document.createElement("td");
      tdImg.textContent = item.filename;

      const tdCount = document.createElement("td");
      tdCount.className = "num-cell";
      tdCount.style.textAlign = "end";
      tdCount.textContent = String(item.total_count);

      const tdZones = document.createElement("td");
      tdZones.className = "mono-sm";
      tdZones.textContent = (item.zones || []).map((z) => `${z.zone_name[0]}:${z.count}`).join(" · ");

      const tdStatus = document.createElement("td");
      const st = item.stock_status || "ok";
      tdStatus.appendChild(makeStatusBadge(st, st.toUpperCase()));

      const tdModel = document.createElement("td");
      tdModel.className = "mono-sm";
      tdModel.textContent = `${item.model_version || "—"} (${Number(item.latency_ms || 0).toFixed(0)} ms)`;

      const tdAct = document.createElement("td");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-secondary btn-sm";
      btn.textContent = "Inspect";
      btn.addEventListener("click", () => onInspectHistory(item.event_id));
      tdAct.appendChild(btn);

      tr.append(tdTime, tdImg, tdCount, tdZones, tdStatus, tdModel, tdAct);
      tbody.appendChild(tr);
    }
  }

  return { render };
}
