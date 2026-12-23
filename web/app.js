const form = document.getElementById("analyze-form");
const photoInput = document.getElementById("photo-input");
const photoError = document.getElementById("photo-error");
const confInput = document.getElementById("conf-input");
const confOutput = document.getElementById("conf-output");
const iouInput = document.getElementById("iou-input");
const iouOutput = document.getElementById("iou-output");
const submitBtn = document.getElementById("submit-btn");
const formStatus = document.getElementById("form-status");
const healthBadge = document.getElementById("api-health");
const alertBanner = document.getElementById("alert-banner");
const canvas = document.getElementById("overlay-canvas");
const canvasCaption = document.getElementById("canvas-caption");
const zonesTbody = document.getElementById("zones-tbody");

confInput.addEventListener("input", () => {
  confOutput.textContent = Number(confInput.value).toFixed(2);
});

iouInput.addEventListener("input", () => {
  iouOutput.textContent = Number(iouInput.value).toFixed(2);
});

photoInput.addEventListener("change", () => {
  photoError.hidden = true;
  photoError.textContent = "";
  photoInput.removeAttribute("aria-invalid");
});

async function refreshHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    healthBadge.textContent = data.model_loaded
      ? `Model Ready (${data.backend})`
      : `API Running (Weights Pending: ${data.backend})`;
  } catch {
    healthBadge.textContent = "API unreachable";
  }
}

function drawOverlay(imageUrl, result) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(img, 0, 0);

      // Draw zone dividers
      ctx.save();
      ctx.strokeStyle = "rgba(255, 255, 255, 0.7)";
      ctx.setLineDash([8, 6]);
      ctx.lineWidth = 2;
      for (const z of result.zones || []) {
        if (z.zone_index > 0) {
          ctx.beginPath();
          ctx.moveTo(z.x_start, 0);
          ctx.lineTo(z.x_start, canvas.height);
          ctx.stroke();
        }
      }
      ctx.restore();

      // Draw bounding boxes
      ctx.lineWidth = Math.max(2, Math.round(canvas.width / 400));
      ctx.font = `bold ${Math.max(12, Math.round(canvas.width / 65))}px system-ui, sans-serif`;
      for (const box of result.detections || []) {
        const w = box.x2 - box.x1;
        const h = box.y2 - box.y1;
        ctx.strokeStyle = "#00e676";
        ctx.strokeRect(box.x1, box.y1, w, h);

        const tag = `${box.label} ${(box.confidence * 100).toFixed(0)}%`;
        const textW = ctx.measureText(tag).width + 8;
        const labelY = Math.max(0, box.y1 - 20);
        ctx.fillStyle = "rgba(0, 0, 0, 0.75)";
        ctx.fillRect(box.x1, labelY, textW, 20);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(tag, box.x1 + 4, labelY + 15);
      }
      resolve();
    };
    img.onerror = reject;
    img.src = imageUrl;
  });
}

function renderZonesTable(zones) {
  zonesTbody.replaceChildren();
  if (!zones || zones.length === 0) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 4;
    cell.textContent = "No zone data returned.";
    row.appendChild(cell);
    zonesTbody.appendChild(row);
    return;
  }
  for (const z of zones) {
    const row = document.createElement("tr");
    const cells = [
      z.zone_name,
      String(z.count),
      z.is_low_stock ? "Low Stock" : "OK",
      `${(z.max_gap_ratio * 100).toFixed(1)}%${z.has_empty_gap ? " (Empty Gap)" : ""}`,
    ];
    for (const val of cells) {
      const td = document.createElement("td");
      td.textContent = val;
      row.appendChild(td);
    }
    zonesTbody.appendChild(row);
  }
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!photoInput.files || photoInput.files.length === 0) {
    photoError.textContent = "Please choose a shelf photo before running analysis.";
    photoError.hidden = false;
    photoInput.setAttribute("aria-invalid", "true");
    photoInput.focus();
    return;
  }

  submitBtn.disabled = true;
  formStatus.textContent = "Analyzing shelf image…";
  const file = photoInput.files[0];
  const previewUrl = URL.createObjectURL(file);

  try {
    const response = await fetch("/predict", {
      method: "POST",
      body: new FormData(form),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || `Request failed with status ${response.status}`);
    }

    document.getElementById("metric-count").textContent = String(data.total_count);
    document.getElementById("metric-status").textContent = data.stock_status.toUpperCase();
    document.getElementById("metric-conf").textContent = `${(data.confidence_stats.mean * 100).toFixed(1)}%`;
    document.getElementById("metric-latency").textContent = `${data.latency_ms} ms`;

    alertBanner.hidden = false;
    alertBanner.dataset.state = data.stock_status;
    if (data.is_low_stock) {
      const zones = data.flagged_zones?.length ? ` Flagged zones: ${data.flagged_zones.join(", ")}.` : "";
      alertBanner.textContent = `LOW-STOCK ALERT: ${data.total_count} visible items (threshold: ${data.low_stock_threshold}).${zones}`;
    } else {
      alertBanner.textContent = `Stock OK: ${data.total_count} visible items (threshold: ${data.low_stock_threshold}).`;
    }

    await drawOverlay(previewUrl, data);
    canvasCaption.textContent = `Detected ${data.total_count} visible items across ${data.zones.length} shelf zones (${data.image_width}×${data.image_height}px).`;
    renderZonesTable(data.zones);
    formStatus.textContent = "Analysis complete.";
  } catch (err) {
    formStatus.textContent = `Error: ${err.message}`;
  } finally {
    URL.revokeObjectURL(previewUrl);
    submitBtn.disabled = false;
  }
});

refreshHealth();
