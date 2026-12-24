/**
 * 2. Image Analysis View — drag/drop upload, samples, threshold tuning, side-by-side interactive box inspector & PNG export.
 */

import { getState, setState } from "../state/store.js";
import { fetchSampleFile, runPrediction, submitFeedback } from "../services/apiClient.js";
import { downloadAnnotatedCanvasPng, hitTestDetection, renderComparisonCanvases } from "../components/canvasViewer.js";
import { makeStatusBadge } from "../components/zoneTable.js";
import { showToast } from "../components/toast.js";

export function loadImageElement(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      resolve({ img, objectUrl: url });
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("Selected file could not be decoded as an image."));
    };
    img.src = url;
  });
}

export function initAnalysisView({ onAnalysisComplete, onFeedbackSaved }) {
  const form = document.getElementById("analyze-form");
  const photoInput = document.getElementById("photo-input");
  const dropzone = document.getElementById("dropzone");
  const fileNameLabel = document.getElementById("file-name-label");
  const photoError = document.getElementById("photo-error");

  const samplesStrip = document.getElementById("samples-strip");
  const samplesList = document.getElementById("samples-list");

  const lowStockInput = document.getElementById("low-stock-input");
  const confInput = document.getElementById("conf-input");
  const confOutput = document.getElementById("conf-output");
  const iouInput = document.getElementById("iou-input");
  const iouOutput = document.getElementById("iou-output");
  const maxDetInput = document.getElementById("max-det-input");
  const zoneInput = document.getElementById("zone-input");
  const submitBtn = document.getElementById("submit-analysis-btn");
  const formStatus = document.getElementById("form-status");

  const loadingPanel = document.getElementById("analysis-loading-panel");
  const alertBanner = document.getElementById("analysis-alert-banner");
  const anCount = document.getElementById("an-total-count");
  const anConf = document.getElementById("an-mean-conf");
  const anUncertain = document.getElementById("an-uncertain");
  const anLatency = document.getElementById("an-latency");
  const anModelVer = document.getElementById("an-model-ver");

  const toggleBoxesBtn = document.getElementById("toggle-boxes-btn");
  const toggleScoresBtn = document.getElementById("toggle-scores-btn");
  const toggleZonesBtn = document.getElementById("toggle-zones-btn");
  const hoverReadout = document.getElementById("hover-box-readout");
  const downloadBtn = document.getElementById("download-annotated-btn");

  const originalFrame = document.getElementById("original-frame");
  const originalCanvas = document.getElementById("original-canvas");
  const originalEmpty = document.getElementById("original-empty");
  const originalDimsMeta = document.getElementById("original-dims-meta");

  const annotatedFrame = document.getElementById("annotated-frame");
  const annotatedCanvas = document.getElementById("annotated-canvas");
  const annotatedEmpty = document.getElementById("annotated-empty");
  const annotatedMeta = document.getElementById("annotated-meta");

  const fbCard = document.getElementById("an-feedback-card");
  const fbForm = document.getElementById("an-feedback-form");
  const fbTrueInput = document.getElementById("an-true-count");
  const fbStatus = document.getElementById("an-fb-status");

  let currentObjectUrl = null;
  let defaultsApplied = false;

  confInput?.addEventListener("input", () => {
    confOutput.textContent = Number(confInput.value).toFixed(2);
  });
  iouInput?.addEventListener("input", () => {
    iouOutput.textContent = Number(iouInput.value).toFixed(2);
  });

  async function selectLocalFile(file, label, existingResult = null) {
    photoError.hidden = true;
    photoError.textContent = "";
    photoInput.removeAttribute("aria-invalid");
    fileNameLabel.textContent = label || file.name;

    try {
      const { img, objectUrl } = await loadImageElement(file);
      if (currentObjectUrl) URL.revokeObjectURL(currentObjectUrl);
      currentObjectUrl = objectUrl;

      if (existingResult) {
        if (existingResult.low_stock_threshold !== undefined && lowStockInput) {
          lowStockInput.value = String(existingResult.low_stock_threshold);
        }
        if (Array.isArray(existingResult.zones) && zoneInput) {
          zoneInput.value = String(existingResult.zones.length);
        }
        if (formStatus) {
          formStatus.textContent = `Loaded historical audit: ${existingResult.total_count ?? 0} visible products across ${existingResult.zones?.length ?? 3} zones.`;
        }
      } else if (formStatus) {
        formStatus.textContent = `Ready to inspect ${label || file.name} (${img.naturalWidth} × ${img.naturalHeight} px).`;
      }

      setState({
        activeFile: file,
        activeFilename: label || file.name,
        loadedImage: img,
        latestResult: existingResult,
        zoomPercent: 100,
        highlightedBoxIndex: -1,
      });
    } catch (err) {
      photoError.textContent = err.message;
      photoError.hidden = false;
      showToast(err.message, "error");
    }
  }

  photoInput?.addEventListener("change", () => {
    if (photoInput.files?.[0]) {
      document.querySelectorAll(".sample-pill").forEach((b) => b.setAttribute("aria-pressed", "false"));
      selectLocalFile(photoInput.files[0]);
    }
  });

  dropzone?.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.dataset.drag = "true";
  });
  dropzone?.addEventListener("dragleave", () => {
    delete dropzone.dataset.drag;
  });
  dropzone?.addEventListener("drop", (e) => {
    e.preventDefault();
    delete dropzone.dataset.drag;
    const dropped = e.dataTransfer?.files?.[0];
    if (dropped) {
      document.querySelectorAll(".sample-pill").forEach((b) => b.setAttribute("aria-pressed", "false"));
      selectLocalFile(dropped);
    }
  });

  annotatedCanvas?.addEventListener("mousemove", (e) => {
    const st = getState();
    const hit = hitTestDetection(annotatedCanvas, e.clientX, e.clientY, st.latestResult);
    const nextIdx = hit ? hit.index : -1;
    if (hoverReadout) {
      if (hit) {
        const b = hit.box;
        const w = Math.round(b.x2 - b.x1);
        const h = Math.round(b.y2 - b.y1);
        const cx = (b.x1 + b.x2) / 2;
        const zone = (st.latestResult?.zones || []).find((z) => cx >= z.x_start && cx <= z.x_end);
        hoverReadout.textContent = `Item #${hit.index + 1}: ${(b.confidence * 100).toFixed(1)}% · ${zone ? zone.zone_name : "Shelf"} · ${w}×${h}px`;
      } else {
        hoverReadout.textContent = "Hover detected box to inspect";
      }
    }
    if (nextIdx !== st.highlightedBoxIndex) {
      setState({ highlightedBoxIndex: nextIdx });
    }
  });

  annotatedCanvas?.addEventListener("mouseleave", () => {
    if (hoverReadout) hoverReadout.textContent = "Hover detected box to inspect";
    if (getState().highlightedBoxIndex !== -1) {
      setState({ highlightedBoxIndex: -1 });
    }
  });

  function bindOverlayToggle(btn, key) {
    btn?.addEventListener("click", () => {
      const st = getState();
      const next = !st[key];
      btn.setAttribute("aria-pressed", String(next));
      setState({ [key]: next });
    });
  }
  bindOverlayToggle(toggleBoxesBtn, "showBoxes");
  bindOverlayToggle(toggleScoresBtn, "showScores");
  bindOverlayToggle(toggleZonesBtn, "showZones");

  document.querySelectorAll("[data-zoom]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const val = btn.getAttribute("data-zoom");
      const nextZoom = val === "reset" ? 100 : Number(val);
      setState({ zoomPercent: nextZoom });
      document.querySelectorAll("[data-zoom]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b.getAttribute("data-zoom") === String(nextZoom)));
      });
    });
  });

  downloadBtn?.addEventListener("click", () => {
    const st = getState();
    const ok = downloadAnnotatedCanvasPng(annotatedCanvas, st.activeFilename || "shelf_analysis");
    if (!ok) {
      showToast("Run shelf analysis first before downloading the annotated image.", "error");
    } else {
      showToast("Downloaded annotated PNG.", "success");
    }
  });

  async function executeInference(overrideThreshold = null) {
    const st = getState();
    const file = st.activeFile;
    if (!file) {
      photoError.textContent = "Choose or drop a shelf photo (or click a sample) before running analysis.";
      photoError.hidden = false;
      photoInput.setAttribute("aria-invalid", "true");
      dropzone?.focus();
      return;
    }

    if (overrideThreshold !== null) {
      lowStockInput.value = String(overrideThreshold);
    }

    submitBtn.disabled = true;
    loadingPanel.hidden = false;
    formStatus.textContent = "Running EXIF normalization, YOLO detection, and zone gap inspection…";
    setState({ isAnalyzing: true });

    try {
      const res = await runPrediction({
        file,
        lowStockThreshold: lowStockInput.value,
        confThreshold: confInput.value,
        iouThreshold: iouInput.value,
        maxDet: maxDetInput?.value,
        zoneCount: zoneInput.value,
      });
      setState({ latestResult: res, isAnalyzing: false, highlightedBoxIndex: -1 });
      formStatus.textContent = `Complete: ${res.total_count} visible products across ${res.zones.length} zones (${res.latency_ms} ms).`;
      showToast(`Detected ${res.total_count} visible items.`, "success");
      if (onAnalysisComplete) await onAnalysisComplete(res);
    } catch (err) {
      setState({ isAnalyzing: false });
      formStatus.textContent = `Error: ${err.message}`;
      showToast(err.message, "error");
    } finally {
      loadingPanel.hidden = true;
      submitBtn.disabled = false;
    }
  }

  form?.addEventListener("submit", async (e) => {
    e.preventDefault();
    await executeInference();
  });

  fbForm?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const res = getState().latestResult;
    if (!res?.event_id) return;
    try {
      const out = await submitFeedback({
        eventId: res.event_id,
        predictedCount: res.total_count,
        trueCount: Number(fbTrueInput.value),
        notes: "Submitted via Image Analysis panel",
      });
      fbStatus.textContent = `Saved feedback (abs error: ${out.abs_error} items).`;
      showToast("Feedback saved to MLOps telemetry.", "success");
      if (onFeedbackSaved) await onFeedbackSaved();
    } catch (err) {
      fbStatus.textContent = `Error: ${err.message}`;
      showToast(err.message, "error");
    }
  });

  function renderSamples(samples) {
    if (!samplesStrip || !samplesList) return;
    if (!samples || samples.length === 0) {
      samplesStrip.hidden = true;
      return;
    }
    samplesStrip.hidden = false;
    samplesList.replaceChildren();
    samples.forEach((name, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-pill";
      btn.textContent = `Sample ${idx + 1}`;
      btn.title = name;
      btn.setAttribute("aria-pressed", String(getState().activeFilename === name));
      btn.addEventListener("click", async () => {
        try {
          const sampleFile = await fetchSampleFile(name);
          await selectLocalFile(sampleFile, name);
          samplesList.querySelectorAll(".sample-pill").forEach((b) => b.setAttribute("aria-pressed", "false"));
          btn.setAttribute("aria-pressed", "true");
          formStatus.textContent = `Loaded sample ${name}. Click Run Shelf Analysis.`;
        } catch (err) {
          showToast(err.message, "error");
        }
      });
      samplesList.appendChild(btn);
    });
  }

  function render() {
    const st = getState();

    const m = st.modelInfo?.active_model;
    if (m && !defaultsApplied) {
      defaultsApplied = true;
      lowStockInput.value = String(m.low_stock_threshold ?? 10);
      confInput.value = String(m.conf_threshold ?? 0.20);
      confOutput.textContent = Number(confInput.value).toFixed(2);
      iouInput.value = String(m.iou_threshold ?? 0.40);
      iouOutput.textContent = Number(iouInput.value).toFixed(2);
      if (maxDetInput) maxDetInput.value = String(m.max_det ?? 718);
      zoneInput.value = String(m.zone_count ?? 3);
    }

    renderSamples(st.samples);

    const img = st.loadedImage;
    const res = st.latestResult;

    originalDimsMeta.textContent = img ? `${img.naturalWidth} × ${img.naturalHeight} px` : "No photo loaded";
    annotatedMeta.textContent = res
      ? `${res.total_count} visible · ${(res.confidence_stats?.mean * 100 || 0).toFixed(1)}% conf · Zoom ${st.zoomPercent}%`
      : `Zoom ${st.zoomPercent}%`;

    renderComparisonCanvases({
      originalCanvas,
      annotatedCanvas,
      originalFrame,
      annotatedFrame,
      originalEmpty,
      annotatedEmpty,
      loadedImage: img,
      result: res,
      showBoxes: st.showBoxes,
      showScores: st.showScores,
      showZones: st.showZones,
      zoomPercent: st.zoomPercent,
      highlightedIndex: st.highlightedBoxIndex,
    });

    if (res) {
      anCount.textContent = String(res.total_count);
      anConf.textContent = `${((res.confidence_stats?.mean ?? 0) * 100).toFixed(1)}%`;
      anUncertain.textContent = `${res.confidence_stats?.uncertain_count ?? 0} uncertain`;
      anLatency.textContent = `${res.latency_ms} ms`;
      anModelVer.textContent = `${res.backend} · ${res.model_version}`;

      alertBanner.hidden = false;
      alertBanner.dataset.state = res.stock_status || "ok";
      const zoneNames = res.flagged_zones?.length ? ` · Flagged zones: ${res.flagged_zones.join(", ")}` : "";
      const prefix = res.stock_status === "empty" ? "EMPTY SHELF" : res.is_low_stock ? "LOW-STOCK ALERT" : "STOCK OK";
      alertBanner.replaceChildren();
      const textSpan = document.createElement("span");
      textSpan.textContent = `${prefix}: ${res.total_count} visible items detected (threshold: ${res.low_stock_threshold})${zoneNames}.`;
      alertBanner.append(textSpan, makeStatusBadge(res.stock_status || "ok", (res.stock_status || "ok").toUpperCase()));

      if (res.event_id) {
        fbCard.hidden = false;
        fbTrueInput.value = String(res.total_count);
      } else {
        fbCard.hidden = true;
      }
    } else {
      anCount.textContent = "—";
      anConf.textContent = "—";
      anUncertain.textContent = "mean box score";
      anLatency.textContent = "—";
      anModelVer.textContent = "—";
      alertBanner.hidden = true;
      fbCard.hidden = true;
    }
  }

  return { render, selectLocalFile, executeInference };
}
