/**
 * 3. Shelf Zone Analysis View — Left/Center/Right cards, breakdown table, horizontal gap distribution.
 */

import { getState } from "../state/store.js";
import { renderZoneBreakdown } from "../components/zoneTable.js";

export function initZonesView() {
  const cardsContainer = document.getElementById("zones-cards-grid");
  const tbodyEl = document.getElementById("zones-detail-tbody");
  const barsContainer = document.getElementById("zones-gap-bars");
  const threshBadge = document.getElementById("zones-thresh-meta");

  function render() {
    const state = getState();
    const res = state.latestResult;
    const zones = res?.zones || [];
    const lowThresh = res?.low_stock_threshold ?? state.modelInfo?.active_model?.low_stock_threshold ?? 10;

    if (threshBadge) {
      threshBadge.textContent = `Global threshold: ${lowThresh} items`;
    }
    renderZoneBreakdown(zones, lowThresh, {
      cardsContainer,
      tbodyEl,
      barsContainer,
    });
  }

  return { render };
}
