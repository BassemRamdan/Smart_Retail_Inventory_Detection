/**
 * Reusable Shelf Zone cards, breakdown table (right-aligned numeric cells), and horizontal gap bars.
 */

import { computeZoneThreshold } from "../state/store.js";

export function makeStatusBadge(state, label) {
  const span = document.createElement("span");
  span.className = "badge";
  span.dataset.state = state;
  const dot = document.createElement("span");
  dot.className = "badge-dot";
  dot.setAttribute("aria-hidden", "true");
  const txt = document.createElement("span");
  txt.textContent = label;
  span.append(dot, txt);
  return span;
}

export function renderZoneBreakdown(zones, lowStockThreshold, { cardsContainer, tbodyEl, barsContainer }) {
  const zoneThresh = computeZoneThreshold(lowStockThreshold, (zones && zones.length) || 3);

  if (cardsContainer) {
    cardsContainer.replaceChildren();
    if (!zones || zones.length === 0) {
      const empty = document.createElement("div");
      empty.className = "empty-state-box card";
      empty.style.gridColumn = "1 / -1";
      empty.innerHTML = "<p><strong>No shelf zone analysis yet</strong></p><p class='scope-note'>Run analysis in Image Analysis to inspect Left, Center, and Right zone occupancy.</p>";
      cardsContainer.appendChild(empty);
    } else {
      for (const z of zones) {
        const flagState = z.count === 0 ? "empty" : z.is_low_stock ? "low" : "ok";
        const flagText = z.count === 0 ? "EMPTY" : z.is_low_stock ? "LOW STOCK" : "OK";
        const card = document.createElement("article");
        card.className = "kpi-card";

        const header = document.createElement("div");
        header.className = "field-header";
        const title = document.createElement("span");
        title.className = "kpi-label";
        title.textContent = `${z.zone_name} Zone`;
        header.append(title, makeStatusBadge(flagState, flagText));

        const row = document.createElement("div");
        row.className = "kpi-row";
        const count = document.createElement("strong");
        count.className = "kpi-val";
        count.textContent = String(z.count);
        const sub = document.createElement("span");
        sub.className = "mono-sm";
        sub.textContent = `visible · min ${zoneThresh}`;
        row.append(count, sub);

        const gapNote = document.createElement("p");
        gapNote.className = "scope-note";
        gapNote.textContent = `Max horizontal gap: ${(z.max_gap_ratio * 100).toFixed(1)}%${z.has_empty_gap ? " (Wide Gap Flagged)" : ""}`;

        card.append(header, row, gapNote);
        cardsContainer.appendChild(card);
      }
    }
  }

  if (tbodyEl) {
    tbodyEl.replaceChildren();
    if (!zones || zones.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 5;
      td.className = "scope-note";
      td.style.textAlign = "center";
      td.style.padding = "1.5rem";
      td.textContent = "Run a shelf image analysis to populate Left, Center, and Right zone metrics.";
      tr.appendChild(td);
      tbodyEl.appendChild(tr);
    } else {
      for (const z of zones) {
        const flagState = z.count === 0 ? "empty" : z.is_low_stock ? "low" : "ok";
        const flagText = z.count === 0 ? "EMPTY" : z.is_low_stock ? "LOW STOCK" : "OK";
        const tr = document.createElement("tr");

        const tdName = document.createElement("td");
        tdName.textContent = z.zone_name;

        const tdCount = document.createElement("td");
        tdCount.className = "num-cell";
        tdCount.style.textAlign = "end";
        tdCount.textContent = String(z.count);

        const tdThresh = document.createElement("td");
        tdThresh.className = "num-cell";
        tdThresh.style.textAlign = "end";
        tdThresh.textContent = String(zoneThresh);

        const tdStatus = document.createElement("td");
        tdStatus.appendChild(makeStatusBadge(flagState, flagText));

        const tdGap = document.createElement("td");
        tdGap.className = "num-cell";
        tdGap.style.textAlign = "end";
        tdGap.textContent = `${(z.max_gap_ratio * 100).toFixed(1)}%${z.has_empty_gap ? " (>=20%)" : ""}`;

        tr.append(tdName, tdCount, tdThresh, tdStatus, tdGap);
        tbodyEl.appendChild(tr);
      }
    }
  }

  if (barsContainer) {
    barsContainer.replaceChildren();
    if (!zones || zones.length === 0) {
      const p = document.createElement("p");
      p.className = "scope-note card-pad";
      p.textContent = "No horizontal gap metrics computed yet.";
      barsContainer.appendChild(p);
    } else {
      for (const z of zones) {
        const wrap = document.createElement("div");
        const meta = document.createElement("div");
        meta.className = "gap-bar-meta";
        const left = document.createElement("span");
        left.textContent = `${z.zone_name} Zone (${z.count} visible items)`;
        const right = document.createElement("span");
        right.className = "mono-sm";
        right.textContent = `${(z.max_gap_ratio * 100).toFixed(1)}%`;
        meta.append(left, right);

        const track = document.createElement("div");
        track.className = "gap-track";
        const fill = document.createElement("div");
        fill.className = "gap-fill";
        fill.dataset.flagged = String(Boolean(z.has_empty_gap || z.is_low_stock));
        fill.style.width = z.max_gap_ratio <= 0 ? "0%" : `${Math.min(100, Math.max(2, z.max_gap_ratio * 100))}%`;
        track.appendChild(fill);
        wrap.append(meta, track);
        barsContainer.appendChild(wrap);
      }
    }
  }
}
