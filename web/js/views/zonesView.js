/**
 * 3. Shelf Zone Analysis View — Left/Center/Right cards, interactive SVG chart, breakdown table, gap bars.
 */

import { computeZoneThreshold, getState } from "../state/store.js";
import { renderZoneBreakdown } from "../components/zoneTable.js";
import { renderZoneComparisonChart } from "../components/charts.js";

export function initZonesView() {
  const cardsContainer = document.getElementById("zones-cards-grid");
  const chartContainer = document.getElementById("zones-chart-host");
  const tbodyEl = document.getElementById("zones-detail-tbody");
  const barsContainer = document.getElementById("zones-gap-bars");
  const threshBadge = document.getElementById("zones-thresh-meta");

  function render() {
    const state = getState();
    const res = state.latestResult || state.history?.[0] || null;
    const zones = res?.zones || [];
    const lowThresh = res?.low_stock_threshold ?? state.modelInfo?.active_model?.low_stock_threshold ?? 10;
    const zoneThresh = computeZoneThreshold(lowThresh, zones.length || 3);

    if (threshBadge) {
      const sourceNote = !state.latestResult && res ? ` (${res.filename})` : "";
      threshBadge.textContent = `Global min: ${lowThresh} · Zone min: ${zoneThresh}${sourceNote}`;
    }

    if (chartContainer) {
      renderZoneComparisonChart(chartContainer, zones, zoneThresh);
    }

    renderZoneBreakdown(zones, lowThresh, {
      cardsContainer,
      tbodyEl,
      barsContainer,
    });
  }

  return { render };
}
