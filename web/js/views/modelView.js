/**
 * 6. Model Information View — active architecture, checkpoint metadata, Validation vs Test benchmark chart & tables.
 */

import { getState } from "../state/store.js";
import { makeStatusBadge } from "../components/zoneTable.js";
import { renderModelBenchmarkChart } from "../components/charts.js";

function renderMetricsRows(tbody, pairs) {
  tbody.replaceChildren();
  if (!pairs || pairs.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 2;
    td.className = "scope-note";
    td.textContent = "Evaluation file not generated locally yet.";
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }
  for (const [label, val] of pairs) {
    const tr = document.createElement("tr");
    const tdK = document.createElement("td");
    tdK.textContent = label;
    const tdV = document.createElement("td");
    tdV.className = "num-cell";
    tdV.style.textAlign = "end";
    tdV.textContent = val;
    tr.append(tdK, tdV);
    tbody.appendChild(tr);
  }
}

export function initModelView() {
  const specsEl = document.getElementById("model-specs-cards");
  const benchmarkChartEl = document.getElementById("model-benchmark-chart");
  const fullValTbody = document.getElementById("model-full-val-tbody");
  const fullTestTbody = document.getElementById("model-full-test-tbody");
  const shard0Tbody = document.getElementById("model-shard0-tbody");
  const regTbody = document.getElementById("model-registry-tbody");

  function fmt(v, digits = 4) {
    return v === null || v === undefined ? "—" : Number(v).toFixed(digits);
  }

  function render() {
    const info = getState().modelInfo;
    if (!info) return;
    const m = info.active_model;

    specsEl.replaceChildren();
    const cards = [
      ["Architecture", m.architecture, `backend: ${m.backend}`],
      ["Active Version", m.model_version, `device: ${m.device}`],
      ["Input / Preproc", `${m.image_size} px`, `letterbox from ${m.export_size} px`],
      ["Checkpoint", m.model_path, m.checkpoint_exists ? `${m.checkpoint_size_mb} MB` : "missing"],
    ];
    for (const [k, v, sub] of cards) {
      const card = document.createElement("article");
      card.className = "kpi-card";
      const lbl = document.createElement("span");
      lbl.className = "kpi-label";
      lbl.textContent = k;
      const val = document.createElement("strong");
      val.className = "mono";
      val.style.fontSize = "1rem";
      val.textContent = v;
      const note = document.createElement("span");
      note.className = "mono-sm";
      note.textContent = sub;
      card.append(lbl, val, note);
      specsEl.appendChild(card);
    }

    if (benchmarkChartEl) {
      renderModelBenchmarkChart(benchmarkChartEl, info.evaluations);
    }

    const fullVal = info.evaluations?.full_dataset?.validation;
    if (fullVal?.detection && fullVal?.counting) {
      const d = fullVal.detection;
      const c = fullVal.counting;
      const t = fullVal.selected_thresholds || {};
      renderMetricsRows(fullValTbody, [
        ["Split Scope", `Full Validation (${fullVal.val_images ?? "—"} images)`],
        ["Selected Thresholds", `conf=${t.conf ?? "—"}, iou=${t.iou ?? "—"}, max_det=${t.max_det ?? "—"}`],
        ["Precision / Recall (@0.50)", `${fmt(d.precision_50)} / ${fmt(d.recall_50)}`],
        ["mAP@0.50 / mAP@0.50:0.95", `${fmt(d.map_50)} / ${fmt(d.map_50_95)}`],
        ["Counting MAE / RMSE / MAPE", `${fmt(c.mae, 2)} / ${fmt(c.rmse, 2)} / ${fmt(c.mape_pct, 2)}%`],
      ]);
    } else {
      renderMetricsRows(fullValTbody, null);
    }

    const fullTest = info.evaluations?.full_dataset?.test;
    if (fullTest?.test_detection && fullTest?.test_counting) {
      const d = fullTest.test_detection;
      const c = fullTest.test_counting;
      const t = fullTest.best_thresholds || {};
      renderMetricsRows(fullTestTbody, [
        ["Split Scope", `Locked Held-Out Test (${fullTest.test_images ?? "—"} images)`],
        ["Locked Thresholds", `conf=${t.conf ?? "—"}, iou=${t.iou ?? "—"}, max_det=${t.max_det ?? "—"}`],
        ["Precision / Recall (@0.50)", `${fmt(d.precision_50)} / ${fmt(d.recall_50)}`],
        ["mAP@0.50 / mAP@0.50:0.95", `${fmt(d.map_50)} / ${fmt(d.map_50_95)}`],
        ["Counting MAE / RMSE / MAPE", `${fmt(c.mae, 2)} / ${fmt(c.rmse, 2)} / ${fmt(c.mape_pct, 2)}%`],
      ]);
    } else {
      renderMetricsRows(fullTestTbody, null);
    }

    const sh = info.evaluations?.shard0_baseline;
    if (sh?.available) {
      const shValF1 = sh.validation?.detection?.f1_50 ?? sh.validation?.f1_50;
      const shValMae = sh.validation?.counting?.mae ?? sh.validation?.mae;
      renderMetricsRows(shard0Tbody, [
        ["Shard-0 Val F1@0.50 / MAE", `${fmt(shValF1)} / ${fmt(shValMae, 2)}`],
        ["Shard-0 Test Precision / Recall", `${fmt(sh.test_detection?.precision_50)} / ${fmt(sh.test_detection?.recall_50)}`],
        ["Shard-0 Test mAP@0.50 / mAP@0.50:0.95", `${fmt(sh.test_detection?.map_50)} / ${fmt(sh.test_detection?.map_50_95)}`],
        ["Shard-0 Test Counting MAE / RMSE", `${fmt(sh.test_counting?.mae, 2)} / ${fmt(sh.test_counting?.rmse, 2)}`],
      ]);
    } else {
      renderMetricsRows(shard0Tbody, null);
    }

    regTbody.replaceChildren();
    const versions = info.registry?.versions || [];
    if (versions.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 4;
      td.className = "scope-note";
      td.textContent = "No versions registered in models/registry.json.";
      tr.appendChild(td);
      regTbody.appendChild(tr);
    } else {
      for (const v of versions) {
        const isActive = v.version_id === info.registry?.active_version;
        const tr = document.createElement("tr");
        const tdId = document.createElement("td");
        tdId.className = "mono-sm";
        tdId.textContent = v.version_id;
        const tdBk = document.createElement("td");
        tdBk.textContent = v.backend;
        const tdMap = document.createElement("td");
        tdMap.className = "num-cell";
        tdMap.style.textAlign = "end";
        const testM50 = v.metrics?.["test_map_50"];
        const rawValM50 = v.metrics?.["metrics/mAP50_B_"] ?? v.metrics?.["val_map_50"];
        if (testM50 !== undefined) {
          tdMap.textContent = `${Number(testM50).toFixed(4)} test`;
        } else if (rawValM50 !== undefined) {
          tdMap.textContent = `${Number(rawValM50).toFixed(4)} val`;
        } else {
          tdMap.textContent = "—";
        }
        const tdState = document.createElement("td");
        tdState.appendChild(makeStatusBadge(isActive ? "ok" : "neutral", isActive ? "ACTIVE" : "ARCHIVED"));
        tr.append(tdId, tdBk, tdMap, tdState);
        regTbody.appendChild(tr);
      }
    }
  }

  return { render };
}
