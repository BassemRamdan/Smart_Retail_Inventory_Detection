const form = document.getElementById("analyze-form");
const photoInput = document.getElementById("photo-input");
const dropzone = document.getElementById("dropzone");
const fileNameLabel = document.getElementById("file-name-label");
const photoError = document.getElementById("photo-error");

const confInput = document.getElementById("conf-input");
const confOutput = document.getElementById("conf-output");
const iouInput = document.getElementById("iou-input");
const iouOutput = document.getElementById("iou-output");
const lowStockInput = document.getElementById("low-stock-input");
const submitBtn = document.getElementById("submit-btn");
const formStatus = document.getElementById("form-status");

const healthBadge = document.getElementById("api-health");
const healthText = document.getElementById("health-text");
const themeBtn = document.getElementById("theme-toggle-btn");
const themeLabel = document.getElementById("theme-label");

const loadingPanel = document.getElementById("loading-panel");
const alertBanner = document.getElementById("alert-banner");
const canvas = document.getElementById("overlay-canvas");
const canvasEmptyHint = document.getElementById("canvas-empty-hint");
const canvasCaption = document.getElementById("canvas-caption");
const zonesTbody = document.getElementById("zones-tbody");
const gapBars = document.getElementById("gap-bars");

const toggleBoxesBtn = document.getElementById("toggle-boxes-btn");
const toggleLabelsBtn = document.getElementById("toggle-labels-btn");
const toggleZonesBtn = document.getElementById("toggle-zones-btn");

const samplesSection = document.getElementById("samples-section");
const samplesList = document.getElementById("samples-list");

const feedbackCard = document.getElementById("feedback-card");
const feedbackForm = document.getElementById("feedback-form");
const trueCountInput = document.getElementById("true-count-input");
const feedbackStatus = document.getElementById("feedback-status");

const openMonitoringBtn = document.getElementById("open-monitoring-btn");
const closeMonitoringBtn = document.getElementById("close-monitoring-btn");
const monitoringDialog = document.getElementById("monitoring-dialog");
const monitoringContent = document.getElementById("monitoring-content");

let currentFile = null;
let loadedImage = null;
let lastResult = null;
let showBoxes = true;
let showScores = false;
let showZones = true;

// Theme cycle: auto -> light -> dark
const THEME_MODES = ["auto", "light", "dark"];
let themeIndex = 0;
themeBtn.addEventListener("click", () => {
  themeIndex = (themeIndex + 1) % THEME_MODES.length;
  const mode = THEME_MODES[themeIndex];
  document.documentElement.classList.add("theme-switching");
  if (mode === "auto") {
    document.documentElement.removeAttribute("data-theme");
  } else {
    document.documentElement.setAttribute("data-theme", mode);
  }
  void document.documentElement.offsetHeight;
  document.documentElement.classList.remove("theme-switching");
  themeBtn.setAttribute("aria-pressed", String(mode !== "auto"));
  themeLabel.textContent = `Theme: ${mode[0].toUpperCase()}${mode.slice(1)}`;
});

confInput.addEventListener("input", () => {
  confOutput.textContent = Number(confInput.value).toFixed(2);
});

iouInput.addEventListener("input", () => {
  iouOutput.textContent = Number(iouInput.value).toFixed(2);
});

function setSelectedFile(file, labelText) {
  currentFile = file;
  fileNameLabel.textContent = labelText || file.name;
  photoError.hidden = true;
  photoError.textContent = "";
  photoInput.removeAttribute("aria-invalid");

  const previewUrl = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    loadedImage = img;
    lastResult = null;
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    canvas.getContext("2d").drawImage(img, 0, 0);
    canvasEmptyHint.hidden = true;
    document.getElementById("image-dims-label").textContent = `${img.naturalWidth} × ${img.naturalHeight} px`;
    URL.revokeObjectURL(previewUrl);
  };
  img.onerror = () => URL.revokeObjectURL(previewUrl);
  img.src = previewUrl;
}

photoInput.addEventListener("change", () => {
  if (photoInput.files && photoInput.files[0]) {
    setSelectedFile(photoInput.files[0]);
    document.querySelectorAll(".sample-chip").forEach((b) => b.setAttribute("aria-pressed", "false"));
  }
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.dataset.drag = "true";
});
dropzone.addEventListener("dragleave", () => {
  delete dropzone.dataset.drag;
});
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  delete dropzone.dataset.drag;
  const dropped = e.dataTransfer?.files?.[0];
  if (dropped) {
    setSelectedFile(dropped);
    document.querySelectorAll(".sample-chip").forEach((b) => b.setAttribute("aria-pressed", "false"));
  }
});

async function refreshHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    healthBadge.dataset.ready = String(Boolean(data.model_loaded));
    healthText.textContent = data.model_loaded
      ? `Model Ready (${data.backend})`
      : `Weights Pending (${data.backend})`;
  } catch {
    healthBadge.dataset.ready = "false";
    healthText.textContent = "API unreachable";
  }
}

async function loadSamples() {
  try {
    const res = await fetch("/samples");
    const data = await res.json();
    const list = data.samples || [];
    if (list.length === 0) return;
    samplesSection.hidden = false;
    samplesList.replaceChildren();
    list.forEach((name, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-chip";
      btn.textContent = `Sample ${idx + 1}`;
      btn.title = name;
      btn.setAttribute("aria-pressed", "false");
      btn.addEventListener("click", async () => {
        const imgRes = await fetch(`/samples/${encodeURIComponent(name)}`);
        const blob = await imgRes.blob();
        const sampleFile = new File([blob], name, { type: blob.type || "image/jpeg" });
        setSelectedFile(sampleFile, name);
        document.querySelectorAll(".sample-chip").forEach((b) => b.setAttribute("aria-pressed", "false"));
        btn.setAttribute("aria-pressed", "true");
        formStatus.textContent = `Loaded ${name}. Click Run Shelf Analysis.`;
      });
      samplesList.appendChild(btn);
    });
  } catch {
    // Optional demo samples unavailable
  }
}

function redrawCanvas() {
  if (!loadedImage || !lastResult) return;
  canvas.width = loadedImage.naturalWidth;
  canvas.height = loadedImage.naturalHeight;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(loadedImage, 0, 0);

  const lineBase = Math.max(2, Math.round(canvas.width / 500));

  if (showZones) {
    ctx.save();
    ctx.strokeStyle = "#f59e0b";
    ctx.setLineDash([10, 7]);
    ctx.lineWidth = Math.max(2, lineBase);
    for (const z of lastResult.zones || []) {
      if (z.zone_index > 0) {
        ctx.beginPath();
        ctx.moveTo(z.x_start, 0);
        ctx.lineTo(z.x_start, canvas.height);
        ctx.stroke();
      }
      if (z.has_empty_gap) {
        ctx.fillStyle = "rgba(239, 68, 68, 0.10)";
        ctx.fillRect(z.x_start, 0, z.x_end - z.x_start, canvas.height);
      }
    }
    ctx.restore();
  }

  if (showBoxes) {
    ctx.save();
    ctx.lineWidth = lineBase;
    const fontPx = Math.max(12, Math.round(canvas.width / 70));
    ctx.font = `600 ${fontPx}px "Spline Sans Mono", monospace`;
    for (const box of lastResult.detections || []) {
      const w = box.x2 - box.x1;
      const h = box.y2 - box.y1;
      ctx.strokeStyle = "#10b981";
      ctx.strokeRect(box.x1, box.y1, w, h);

      if (showScores) {
        const tag = `${(box.confidence * 100).toFixed(0)}%`;
        const textW = ctx.measureText(tag).width + 8;
        const labelH = fontPx + 6;
        const labelY = Math.max(0, box.y1 - labelH);
        ctx.fillStyle = "rgba(16, 185, 129, 0.92)";
        ctx.fillRect(box.x1, labelY, textW, labelH);
        ctx.fillStyle = "#041f17";
        ctx.fillText(tag, box.x1 + 4, labelY + fontPx);
      }
    }
    ctx.restore();
  }
}

function bindSwitch(btn, setter) {
  btn.addEventListener("click", () => {
    const next = btn.getAttribute("aria-checked") !== "true";
    btn.setAttribute("aria-checked", String(next));
    setter(next);
    redrawCanvas();
  });
}

bindSwitch(toggleBoxesBtn, (v) => {
  showBoxes = v;
});
bindSwitch(toggleLabelsBtn, (v) => {
  showScores = v;
});
bindSwitch(toggleZonesBtn, (v) => {
  showZones = v;
});

function renderZones(zones) {
  zonesTbody.replaceChildren();
  gapBars.replaceChildren();

  if (!zones || zones.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 4;
    td.className = "empty-cell";
    td.textContent = "No zone data returned.";
    tr.appendChild(td);
    zonesTbody.appendChild(tr);
    return;
  }

  for (const z of zones) {
    const tr = document.createElement("tr");
    const flagText = z.count === 0 ? "EMPTY" : z.is_low_stock ? "LOW STOCK" : "OK";
    const flagState = z.count === 0 ? "empty" : z.is_low_stock ? "low" : "ok";

    const nameTd = document.createElement("td");
    nameTd.textContent = z.zone_name;

    const countTd = document.createElement("td");
    countTd.textContent = String(z.count);

    const flagTd = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = "status-badge";
    badge.dataset.stock = flagState;
    badge.textContent = flagText;
    flagTd.appendChild(badge);

    const gapTd = document.createElement("td");
    gapTd.textContent = `${(z.max_gap_ratio * 100).toFixed(1)}%${z.has_empty_gap ? " (Gap)" : ""}`;

    tr.append(nameTd, countTd, flagTd, gapTd);
    zonesTbody.appendChild(tr);

    // Horizontal distribution bar
    const row = document.createElement("div");
    row.className = "gap-bar-row";
    const meta = document.createElement("div");
    meta.className = "gap-bar-meta";
    const lbl = document.createElement("span");
    lbl.textContent = `${z.zone_name} Zone (${z.count} items)`;
    const pct = document.createElement("span");
    pct.className = "mono-meta";
    pct.textContent = `${(z.max_gap_ratio * 100).toFixed(1)}%`;
    meta.append(lbl, pct);

    const track = document.createElement("div");
    track.className = "gap-bar-track";
    const fill = document.createElement("div");
    fill.className = "gap-bar-fill";
    fill.dataset.flagged = String(Boolean(z.has_empty_gap || z.is_low_stock));
    fill.style.width = z.max_gap_ratio <= 0 ? "0%" : `${Math.min(100, Math.max(2, z.max_gap_ratio * 100))}%`;
    track.appendChild(fill);

    row.append(meta, track);
    gapBars.appendChild(row);
  }
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!currentFile && (!photoInput.files || photoInput.files.length === 0)) {
    photoError.textContent = "Please choose a shelf photo or pick a sample before running analysis.";
    photoError.hidden = false;
    photoInput.setAttribute("aria-invalid", "true");
    dropzone.focus();
    return;
  }

  const fileToSend = currentFile || photoInput.files[0];
  const body = new FormData();
  body.append("file", fileToSend, fileToSend.name);
  body.append("low_stock_threshold", lowStockInput.value);
  body.append("conf_threshold", confInput.value);
  body.append("iou_threshold", iouInput.value);
  body.append("zone_count", document.getElementById("zone-input").value);

  submitBtn.disabled = true;
  loadingPanel.hidden = false;
  formStatus.textContent = "Running shelf inference…";

  const previewUrl = URL.createObjectURL(fileToSend);
  try {
    const response = await fetch("/predict", { method: "POST", body });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || `Request failed with status ${response.status}`);
    }

    lastResult = data;
    await new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        loadedImage = img;
        resolve();
      };
      img.onerror = reject;
      img.src = previewUrl;
    });

    canvasEmptyHint.hidden = true;
    redrawCanvas();

    document.getElementById("metric-count").textContent = String(data.total_count);
    document.getElementById("metric-count-sub").textContent = `across ${data.zones.length} zones`;
    const statusBadge = document.getElementById("metric-status");
    statusBadge.dataset.stock = data.stock_status;
    statusBadge.textContent = data.stock_status.toUpperCase();
    document.getElementById("metric-threshold-sub").textContent = `threshold ${data.low_stock_threshold}`;
    document.getElementById("metric-conf").textContent = `${(data.confidence_stats.mean * 100).toFixed(1)}%`;
    document.getElementById("metric-uncertain-sub").textContent = `${data.confidence_stats.uncertain_count} uncertain`;
    document.getElementById("metric-latency").textContent = `${data.latency_ms} ms`;
    document.getElementById("metric-backend-sub").textContent = data.backend;
    document.getElementById("model-version-pill").textContent = `${data.backend} · ${data.model_version}`;
    document.getElementById("image-dims-label").textContent = `${data.image_width} × ${data.image_height} px`;
    const zoneMin = Math.max(3, Math.ceil(data.low_stock_threshold / Math.max(1, data.zones.length)));
    document.getElementById("zone-thresh-note").textContent = `zone min: ${zoneMin} · total: ${data.low_stock_threshold}`;
    document.getElementById("workspace-subtitle").textContent = `Inspected ${fileToSend.name} — ${data.total_count} visible products detected.`;
    document.getElementById("stage-footer-meta").textContent = data.queued_for_review ? "Queued for human review" : "Telemetry logged";

    alertBanner.hidden = false;
    alertBanner.dataset.state = data.stock_status;
    if (data.is_low_stock || (data.flagged_zones && data.flagged_zones.length > 0)) {
      const zones = data.flagged_zones?.length ? ` Flagged zones: ${data.flagged_zones.join(", ")}.` : "";
      alertBanner.textContent = `${data.stock_status === "empty" ? "EMPTY SHELF" : "LOW-STOCK ALERT"}: ${data.total_count} visible items (threshold: ${data.low_stock_threshold}).${zones}`;
    } else {
      alertBanner.textContent = `Stock OK: ${data.total_count} visible items across all zones (threshold: ${data.low_stock_threshold}).`;
    }

    canvasCaption.textContent = `Detected ${data.total_count} visible items across ${data.zones.length} shelf zones.`;
    renderZones(data.zones);

    feedbackCard.hidden = false;
    trueCountInput.value = String(data.total_count);
    feedbackStatus.textContent = "";
    formStatus.textContent = "Shelf analysis complete.";
  } catch (err) {
    formStatus.textContent = `Error: ${err.message}`;
  } finally {
    URL.revokeObjectURL(previewUrl);
    loadingPanel.hidden = true;
    submitBtn.disabled = false;
  }
});

feedbackForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!lastResult || !lastResult.event_id) return;
  try {
    const res = await fetch("/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        event_id: lastResult.event_id,
        predicted_count: lastResult.total_count,
        true_count: Number(trueCountInput.value),
        notes: "Submitted via web audit UI",
      }),
    });
    const out = await res.json();
    if (!res.ok) throw new Error(out.detail || "Feedback error");
    feedbackStatus.textContent = `Saved feedback (absolute error: ${out.abs_error} items).`;
  } catch (err) {
    feedbackStatus.textContent = `Error: ${err.message}`;
  }
});

openMonitoringBtn.addEventListener("click", async () => {
  monitoringDialog.showModal();
  monitoringContent.textContent = "Loading telemetry…";
  try {
    const res = await fetch("/monitoring");
    const data = await res.json();
    const s = data.summary || {};
    const d = data.drift || {};
    monitoringContent.replaceChildren();

    const grid = document.createElement("div");
    grid.className = "mon-grid";
    const items = [
      ["Total Requests", String(s.total_requests ?? 0)],
      ["P50 Latency", `${s.latency_p50_ms ?? 0} ms`],
      ["P95 Latency", `${s.latency_p95_ms ?? 0} ms`],
      ["Mean Confidence", `${((s.mean_confidence ?? 0) * 100).toFixed(1)}%`],
      ["Low-Stock Rate", `${((s.low_stock_rate ?? 0) * 100).toFixed(1)}%`],
      ["Live Count MAE", s.live_counting_mae != null ? String(s.live_counting_mae) : "No feedback yet"],
    ];
    for (const [label, val] of items) {
      const box = document.createElement("div");
      box.className = "mon-stat";
      const sp = document.createElement("span");
      sp.textContent = label;
      const st = document.createElement("strong");
      st.textContent = val;
      box.append(sp, st);
      grid.appendChild(box);
    }

    const driftNote = document.createElement("p");
    driftNote.className = "hint";
    driftNote.textContent = `Drift status: ${d.status || "no_data"}${d.alerts?.length ? " — " + d.alerts.join(" ") : ""}`;

    monitoringContent.append(grid, driftNote);
  } catch (err) {
    monitoringContent.textContent = `Could not load monitoring telemetry: ${err.message}`;
  }
});

closeMonitoringBtn.addEventListener("click", () => {
  monitoringDialog.close();
});

refreshHealth();
loadSamples();
