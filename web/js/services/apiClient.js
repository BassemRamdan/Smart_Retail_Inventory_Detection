/**
 * Isolated HTTP API client for Retail Vision FastAPI endpoints.
 * Keeps all network I/O outside UI components and view renderers.
 */

async function parseJsonOrThrow(response) {
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  if (!response.ok) {
    const detail = payload && payload.detail ? payload.detail : `Request failed (${response.status})`;
    throw new Error(detail);
  }
  return payload;
}

export async function fetchHealth() {
  const res = await fetch("/health");
  return parseJsonOrThrow(res);
}

export async function fetchSamples() {
  const res = await fetch("/samples");
  return parseJsonOrThrow(res);
}

export async function fetchSampleFile(filename) {
  const res = await fetch(`/samples/${encodeURIComponent(filename)}`);
  if (!res.ok) {
    throw new Error(`Could not load sample '${filename}' (${res.status})`);
  }
  const blob = await res.blob();
  return new File([blob], filename, { type: blob.type || "image/jpeg" });
}

export async function runPrediction({
  file,
  lowStockThreshold,
  confThreshold,
  iouThreshold,
  maxDet,
  zoneCount,
}) {
  const body = new FormData();
  body.append("file", file, file.name);
  body.append("low_stock_threshold", String(lowStockThreshold));
  body.append("conf_threshold", String(confThreshold));
  body.append("iou_threshold", String(iouThreshold));
  if (maxDet !== undefined && maxDet !== null && String(maxDet).trim() !== "") {
    body.append("max_det", String(maxDet));
  }
  body.append("zone_count", String(zoneCount));

  const res = await fetch("/predict", { method: "POST", body });
  return parseJsonOrThrow(res);
}

export async function fetchHistory(limit = 50) {
  const res = await fetch(`/history?limit=${encodeURIComponent(limit)}`);
  return parseJsonOrThrow(res);
}

export async function fetchHistoryDetail(eventId) {
  const res = await fetch(`/history/${encodeURIComponent(eventId)}`);
  return parseJsonOrThrow(res);
}

export async function fetchHistoryImageFile(eventId, filename) {
  const res = await fetch(`/history/${encodeURIComponent(eventId)}/image`);
  if (!res.ok) {
    throw new Error(`Could not fetch saved image for run '${eventId}'`);
  }
  const blob = await res.blob();
  return new File([blob], filename || `${eventId}.jpg`, { type: blob.type || "image/jpeg" });
}

export async function fetchAlerts(limit = 100) {
  const res = await fetch(`/alerts?limit=${encodeURIComponent(limit)}`);
  return parseJsonOrThrow(res);
}

export async function fetchModelInfo() {
  const res = await fetch("/model-info");
  return parseJsonOrThrow(res);
}

export async function fetchMonitoring() {
  const res = await fetch("/monitoring");
  return parseJsonOrThrow(res);
}

export async function submitFeedback({ eventId, predictedCount, trueCount, notes }) {
  const res = await fetch("/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      event_id: eventId,
      predicted_count: Number(predictedCount),
      true_count: Number(trueCount),
      notes: notes || "",
    }),
  });
  return parseJsonOrThrow(res);
}
