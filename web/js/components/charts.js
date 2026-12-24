/**
 * Reusable accessible SVG data visualization library backed strictly by live API payloads.
 * Palette: Midnight Navy (#172B4D), Electric Cobalt (#4169E1), Warm Tangerine (#F28C45).
 */

const SVG_NS = "http://www.w3.org/2000/svg";

function createSvg(width, height, ariaLabel) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("class", "chart-svg");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", ariaLabel);
  return svg;
}

function el(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, String(v));
  }
  return node;
}

function ensureTooltip(container) {
  let tip = container.querySelector(".chart-tooltip");
  if (!tip) {
    tip = document.createElement("div");
    tip.className = "chart-tooltip";
    tip.hidden = true;
    container.appendChild(tip);
  }
  return tip;
}

function bindHoverTip(target, container, tip, htmlText) {
  const show = (evt) => {
    tip.textContent = htmlText;
    tip.hidden = false;
    const rect = container.getBoundingClientRect();
    const tRect = target.getBoundingClientRect();
    const x = (evt?.clientX ? evt.clientX - rect.left : tRect.left - rect.left + tRect.width / 2);
    const y = (evt?.clientY ? evt.clientY - rect.top : tRect.top - rect.top);
    tip.style.left = `${Math.max(8, Math.min(rect.width - 210, x - 40))}px`;
    tip.style.top = `${Math.max(4, y - 34)}px`;
  };
  const hide = () => {
    tip.hidden = true;
  };
  target.addEventListener("mouseenter", show);
  target.addEventListener("mousemove", show);
  target.addEventListener("focus", show);
  target.addEventListener("mouseleave", hide);
  target.addEventListener("blur", hide);
}

/**
 * 1. Inspection History Trend Chart — Visible Product Count (Cobalt bars) + Mean Confidence (Tangerine line).
 */
export function renderHistoryTrendChart(container, historyItems) {
  container.replaceChildren();
  const rows = [...(historyItems || [])].slice(0, 12).reverse();
  if (rows.length === 0) {
    container.innerHTML = `<div class="chart-empty"><p class="scope-note">Run an image analysis to chart detected visible counts and mean confidence across recent audits.</p></div>`;
    return;
  }

  const W = 640;
  const H = 220;
  const padL = 44;
  const padR = 42;
  const padT = 18;
  const padB = 34;
  const innerW = W - padL - padR;
  const innerH = H - padT - padB;
  const maxCount = Math.max(10, ...rows.map((r) => Number(r.total_count || 0)));

  const svg = createSvg(W, H, "Recent shelf inspection visible product count and mean confidence chart");
  const tip = ensureTooltip(container);

  // Faint horizontal grid lines & axis ticks
  for (let i = 0; i <= 4; i++) {
    const ratio = i / 4;
    const y = padT + innerH * (1 - ratio);
    svg.appendChild(el("line", { x1: padL, y1: y, x2: W - padR, y2: y, class: "chart-grid" }));
    const lbl = el("text", { x: padL - 6, y: y + 4, "text-anchor": "end", class: "chart-axis-text" });
    lbl.textContent = String(Math.round(maxCount * ratio));
    svg.appendChild(lbl);

    const confLbl = el("text", { x: W - padR + 6, y: y + 4, "text-anchor": "start", class: "chart-axis-text" });
    confLbl.textContent = `${Math.round(ratio * 100)}%`;
    svg.appendChild(confLbl);
  }

  const stepX = innerW / rows.length;
  const barW = Math.max(14, Math.min(34, stepX * 0.56));
  const points = [];

  rows.forEach((item, idx) => {
    const count = Number(item.total_count || 0);
    const confPct = Math.round(Number(item.mean_confidence || 0) * 1000) / 10;
    const barH = (count / maxCount) * innerH;
    const cx = padL + stepX * idx + stepX / 2;
    const bx = cx - barW / 2;
    const by = padT + innerH - barH;
    const isAlert = item.stock_status === "low" || item.stock_status === "empty";

    const bar = el("rect", {
      x: bx,
      y: by,
      width: barW,
      height: Math.max(2, barH),
      rx: 4,
      tabindex: "0",
      class: isAlert ? "chart-bar-alert" : "chart-bar-primary",
    });
    bindHoverTip(
      bar,
      container,
      tip,
      `${item.filename}: ${count} items · ${confPct.toFixed(1)}% conf (${String(item.stock_status || "ok").toUpperCase()})`
    );
    svg.appendChild(bar);

    const cy = padT + innerH * (1 - Math.max(0, Math.min(100, confPct)) / 100);
    points.push({ cx, cy, item, count, confPct });

    const shortLabel = rows.length <= 8 ? (item.filename || "").replace(/\.[^.]+$/, "").slice(-8) : `#${idx + 1}`;
    const xLbl = el("text", { x: cx, y: H - 10, "text-anchor": "middle", class: "chart-axis-text" });
    xLbl.textContent = shortLabel;
    svg.appendChild(xLbl);
  });

  if (points.length >= 2) {
    svg.appendChild(
      el("polyline", {
        fill: "none",
        points: points.map((p) => `${p.cx},${p.cy}`).join(" "),
        class: "chart-line-accent",
      })
    );
  }
  for (const p of points) {
    const dot = el("circle", { cx: p.cx, cy: p.cy, r: 4, tabindex: "0", class: "chart-dot-accent" });
    bindHoverTip(dot, container, tip, `${p.item.filename}: Mean confidence ${p.confPct.toFixed(1)}% (${p.count} items)`);
    svg.appendChild(dot);
  }

  container.appendChild(svg);
}

/**
 * 2. Shelf Zone Distribution vs Threshold + Empty Gap Chart (Left / Center / Right).
 */
export function renderZoneComparisonChart(container, zones, zoneThresh) {
  container.replaceChildren();
  if (!zones || zones.length === 0) {
    container.innerHTML = `<div class="chart-empty"><p class="scope-note">Analyze a shelf photo to plot Left, Center, and Right zone occupancy against minimum thresholds.</p></div>`;
    return;
  }

  const W = 520;
  const H = 220;
  const padL = 42;
  const padR = 24;
  const padT = 20;
  const padB = 34;
  const innerW = W - padL - padR;
  const innerH = H - padT - padB;
  const maxY = Math.max(10, zoneThresh + 5, ...zones.map((z) => Number(z.count || 0)));

  const svg = createSvg(W, H, "Shelf zone visible item counts and empty gap chart");
  const tip = ensureTooltip(container);

  for (let i = 0; i <= 4; i++) {
    const ratio = i / 4;
    const y = padT + innerH * (1 - ratio);
    svg.appendChild(el("line", { x1: padL, y1: y, x2: W - padR, y2: y, class: "chart-grid" }));
    const lbl = el("text", { x: padL - 6, y: y + 4, "text-anchor": "end", class: "chart-axis-text" });
    lbl.textContent = String(Math.round(maxY * ratio));
    svg.appendChild(lbl);
  }

  // Threshold reference line
  const threshY = padT + innerH * (1 - Math.min(1, zoneThresh / maxY));
  svg.appendChild(el("line", { x1: padL, y1: threshY, x2: W - padR, y2: threshY, class: "chart-threshold-line" }));
  const tLbl = el("text", { x: W - padR, y: Math.max(12, threshY - 5), "text-anchor": "end", class: "chart-axis-text" });
  tLbl.textContent = `Min ${zoneThresh}`;
  svg.appendChild(tLbl);

  const slotW = innerW / zones.length;
  const barW = Math.max(22, Math.min(44, slotW * 0.28));

  zones.forEach((z, idx) => {
    const cx = padL + slotW * idx + slotW / 2;
    const count = Number(z.count || 0);
    const gapPct = Math.round(Number(z.max_gap_ratio || 0) * 1000) / 10;
    const countH = (count / maxY) * innerH;
    const gapH = (gapPct / 100) * innerH;

    const cBar = el("rect", {
      x: cx - barW - 3,
      y: padT + innerH - countH,
      width: barW,
      height: Math.max(2, countH),
      rx: 4,
      tabindex: "0",
      class: z.is_low_stock || count === 0 ? "chart-bar-alert" : "chart-bar-primary",
    });
    bindHoverTip(cBar, container, tip, `${z.zone_name}: ${count} visible items (zone min ${zoneThresh})`);
    svg.appendChild(cBar);

    const gBar = el("rect", {
      x: cx + 3,
      y: padT + innerH - gapH,
      width: Math.max(14, barW * 0.72),
      height: Math.max(2, gapH),
      rx: 4,
      tabindex: "0",
      class: z.has_empty_gap ? "chart-bar-tangerine" : "chart-bar-navy-muted",
    });
    bindHoverTip(gBar, container, tip, `${z.zone_name}: ${gapPct.toFixed(1)}% max horizontal gap`);
    svg.appendChild(gBar);

    const lbl = el("text", { x: cx, y: H - 10, "text-anchor": "middle", class: "chart-axis-text" });
    lbl.textContent = `${z.zone_name} (${count})`;
    svg.appendChild(lbl);
  });

  container.appendChild(svg);
}

/**
 * 3. Model Benchmark Chart — Validation vs Held-Out Test vs Shard-0 Baseline mAP@0.5 / MAE.
 */
export function renderModelBenchmarkChart(container, evalData) {
  container.replaceChildren();
  const fullVal = evalData?.full_dataset?.validation?.detection;
  const fullTest = evalData?.full_dataset?.test?.test_detection;
  const shard0 = evalData?.shard0_baseline?.test_detection;

  const series = [];
  if (fullTest) {
    series.push({
      label: "Full Test (2,935)",
      map50: Number(fullTest.map_50 || 0),
      map5095: Number(fullTest.map_50_95 || 0),
      primary: true,
    });
  }
  if (fullVal) {
    series.push({
      label: "Full Val (587)",
      map50: Number(fullVal.map_50 || 0),
      map5095: Number(fullVal.map_50_95 || 0),
      primary: false,
    });
  }
  if (shard0) {
    series.push({
      label: "Shard-0 Test (420)",
      map50: Number(shard0.map_50 || 0),
      map5095: Number(shard0.map_50_95 || 0),
      primary: false,
    });
  }

  if (series.length === 0) {
    container.innerHTML = `<div class="chart-empty"><p class="scope-note">No verified evaluation summary JSON files found locally yet.</p></div>`;
    return;
  }

  const W = 540;
  const H = 210;
  const padL = 46;
  const padR = 20;
  const padT = 18;
  const padB = 34;
  const innerW = W - padL - padR;
  const innerH = H - padT - padB;

  const svg = createSvg(W, H, "Separated Validation vs Held-Out Test mAP comparison chart");
  const tip = ensureTooltip(container);

  for (let i = 0; i <= 5; i++) {
    const val = i * 0.2;
    const y = padT + innerH * (1 - val);
    svg.appendChild(el("line", { x1: padL, y1: y, x2: W - padR, y2: y, class: "chart-grid" }));
    const lbl = el("text", { x: padL - 6, y: y + 4, "text-anchor": "end", class: "chart-axis-text" });
    lbl.textContent = val.toFixed(1);
    svg.appendChild(lbl);
  }

  const slotW = innerW / series.length;
  const barW = Math.min(38, slotW * 0.26);

  series.forEach((s, idx) => {
    const cx = padL + slotW * idx + slotW / 2;
    const h1 = s.map50 * innerH;
    const h2 = s.map5095 * innerH;

    const b1 = el("rect", {
      x: cx - barW - 3,
      y: padT + innerH - h1,
      width: barW,
      height: Math.max(2, h1),
      rx: 4,
      tabindex: "0",
      class: s.primary ? "chart-bar-primary" : "chart-bar-navy",
    });
    bindHoverTip(b1, container, tip, `${s.label} — mAP@0.50: ${s.map50.toFixed(4)}`);
    svg.appendChild(b1);

    const b2 = el("rect", {
      x: cx + 3,
      y: padT + innerH - h2,
      width: barW,
      height: Math.max(2, h2),
      rx: 4,
      tabindex: "0",
      class: "chart-bar-tangerine",
    });
    bindHoverTip(b2, container, tip, `${s.label} — mAP@0.50:0.95: ${s.map5095.toFixed(4)}`);
    svg.appendChild(b2);

    const lbl = el("text", { x: cx, y: H - 10, "text-anchor": "middle", class: "chart-axis-text" });
    lbl.textContent = s.label;
    svg.appendChild(lbl);
  });

  container.appendChild(svg);
}

/**
 * 4. System Monitoring Latency Telemetry Chart (Per-run latency with P50 / P95 lines).
 */
export function renderLatencyChart(container, historyItems, monitoring) {
  container.replaceChildren();
  const rows = [...(historyItems || [])].slice(0, 14).reverse();
  if (rows.length === 0) {
    container.innerHTML = `<div class="chart-empty"><p class="scope-note">No latency telemetry logged yet. Run predictions to observe P50 and P95 timing.</p></div>`;
    return;
  }

  const W = 540;
  const H = 200;
  const padL = 50;
  const padR = 20;
  const padT = 18;
  const padB = 30;
  const innerW = W - padL - padR;
  const innerH = H - padT - padB;
  const p50 = Number(monitoring?.summary?.latency_p50_ms || 0);
  const maxMs = Math.max(50, p50 * 1.3, ...rows.map((r) => Number(r.latency_ms || 0)));

  const svg = createSvg(W, H, "Inference latency across persisted API requests");
  const tip = ensureTooltip(container);

  for (let i = 0; i <= 4; i++) {
    const ratio = i / 4;
    const y = padT + innerH * (1 - ratio);
    svg.appendChild(el("line", { x1: padL, y1: y, x2: W - padR, y2: y, class: "chart-grid" }));
    const lbl = el("text", { x: padL - 6, y: y + 4, "text-anchor": "end", class: "chart-axis-text" });
    lbl.textContent = `${Math.round(maxMs * ratio)}ms`;
    svg.appendChild(lbl);
  }

  if (p50 > 0) {
    const y50 = padT + innerH * (1 - p50 / maxMs);
    svg.appendChild(el("line", { x1: padL, y1: y50, x2: W - padR, y2: y50, class: "chart-threshold-line" }));
  }

  const stepX = innerW / rows.length;
  const pts = rows.map((r, idx) => {
    const ms = Number(r.latency_ms || 0);
    const x = padL + stepX * idx + stepX / 2;
    const y = padT + innerH * (1 - Math.min(1, ms / maxMs));
    return { x, y, r, ms };
  });

  if (pts.length >= 2) {
    svg.appendChild(
      el("polyline", {
        fill: "none",
        points: pts.map((p) => `${p.x},${p.y}`).join(" "),
        class: "chart-line-primary",
      })
    );
  }
  pts.forEach((p, idx) => {
    const isSlow = p50 > 0 && p.ms > p50 * 2.5;
    const dot = el("circle", {
      cx: p.x,
      cy: p.y,
      r: 4.5,
      tabindex: "0",
      class: isSlow ? "chart-dot-accent" : "chart-dot-primary",
    });
    bindHoverTip(dot, container, tip, `${p.r.filename}: ${p.ms.toFixed(1)} ms (${p.r.model_version})`);
    svg.appendChild(dot);

    const lbl = el("text", { x: p.x, y: H - 8, "text-anchor": "middle", class: "chart-axis-text" });
    lbl.textContent = `#${idx + 1}`;
    svg.appendChild(lbl);
  });

  container.appendChild(svg);
}
