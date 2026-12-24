/**
 * Side-by-side Original photo vs Annotated Prediction canvas renderer with interactive box inspection & PNG download.
 */

export function applyZoomToCanvas(canvasEl, frameEl, img, zoomPercent) {
  if (!canvasEl || !frameEl || !img) return;
  const frameW = Math.max(260, frameEl.clientWidth - 4);
  const maxFitH = Math.min(500, Math.max(320, Math.round(window.innerHeight * 0.56)));
  const fitScale = Math.min(frameW / img.naturalWidth, maxFitH / img.naturalHeight);
  const scale = fitScale * (Math.max(50, zoomPercent) / 100);
  canvasEl.style.width = `${Math.round(img.naturalWidth * scale)}px`;
  canvasEl.style.height = `${Math.round(img.naturalHeight * scale)}px`;
}

export function hitTestDetection(canvasEl, clientX, clientY, result) {
  if (!canvasEl || !result || !Array.isArray(result.detections) || canvasEl.width <= 1) {
    return null;
  }
  const rect = canvasEl.getBoundingClientRect();
  if (!rect.width || !rect.height) return null;
  const x = ((clientX - rect.left) * canvasEl.width) / rect.width;
  const y = ((clientY - rect.top) * canvasEl.height) / rect.height;

  // Prefer smallest box containing cursor so dense packed items remain inspectable
  let best = null;
  let bestArea = Infinity;
  for (let i = 0; i < result.detections.length; i++) {
    const b = result.detections[i];
    if (x >= b.x1 && x <= b.x2 && y >= b.y1 && y <= b.y2) {
      const area = (b.x2 - b.x1) * (b.y2 - b.y1);
      if (area < bestArea) {
        bestArea = area;
        best = { index: i, box: b };
      }
    }
  }
  return best;
}

export function renderComparisonCanvases({
  originalCanvas,
  annotatedCanvas,
  originalFrame,
  annotatedFrame,
  originalEmpty,
  annotatedEmpty,
  loadedImage,
  result,
  showBoxes,
  showScores,
  showZones,
  zoomPercent,
  highlightedIndex = -1,
}) {
  if (!loadedImage) {
    if (originalEmpty) originalEmpty.hidden = false;
    if (annotatedEmpty) annotatedEmpty.hidden = false;
    if (originalCanvas) {
      originalCanvas.width = 1;
      originalCanvas.height = 1;
    }
    if (annotatedCanvas) {
      annotatedCanvas.width = 1;
      annotatedCanvas.height = 1;
    }
    return;
  }

  if (originalEmpty) originalEmpty.hidden = true;

  originalCanvas.width = loadedImage.naturalWidth;
  originalCanvas.height = loadedImage.naturalHeight;
  const origCtx = originalCanvas.getContext("2d");
  origCtx.clearRect(0, 0, originalCanvas.width, originalCanvas.height);
  origCtx.drawImage(loadedImage, 0, 0);
  applyZoomToCanvas(originalCanvas, originalFrame, loadedImage, zoomPercent);

  if (!result) {
    if (annotatedEmpty) {
      annotatedEmpty.hidden = false;
      annotatedEmpty.textContent = "Click Run Shelf Analysis to generate bounding boxes, zone dividers, and visible counts.";
    }
    annotatedCanvas.width = 1;
    annotatedCanvas.height = 1;
    return;
  }

  if (annotatedEmpty) annotatedEmpty.hidden = true;
  annotatedCanvas.width = loadedImage.naturalWidth;
  annotatedCanvas.height = loadedImage.naturalHeight;
  const ctx = annotatedCanvas.getContext("2d");
  ctx.clearRect(0, 0, annotatedCanvas.width, annotatedCanvas.height);
  ctx.drawImage(loadedImage, 0, 0);

  const lineBase = Math.max(2, Math.round(annotatedCanvas.width / 460));

  if (showZones) {
    ctx.save();
    ctx.strokeStyle = "#f28c45";
    ctx.setLineDash([12, 8]);
    ctx.lineWidth = Math.max(2, lineBase);
    for (const z of result.zones || []) {
      if (z.zone_index > 0) {
        ctx.beginPath();
        ctx.moveTo(z.x_start, 0);
        ctx.lineTo(z.x_start, annotatedCanvas.height);
        ctx.stroke();
      }
      if (z.has_empty_gap || z.is_low_stock) {
        ctx.fillStyle = "rgba(242, 140, 69, 0.14)";
        ctx.fillRect(z.x_start, 0, z.x_end - z.x_start, annotatedCanvas.height);
      }
    }
    ctx.restore();
  }

  if (showBoxes) {
    ctx.save();
    const fontPx = Math.max(12, Math.round(annotatedCanvas.width / 68));
    ctx.font = `600 ${fontPx}px "IBM Plex Mono", monospace`;
    (result.detections || []).forEach((box, idx) => {
      const w = box.x2 - box.x1;
      const h = box.y2 - box.y1;
      const isFocused = idx === highlightedIndex;

      // Crisp white under-stroke makes Electric Cobalt boxes visible over dark or colorful SKUs
      ctx.lineWidth = isFocused ? lineBase + 2.5 : lineBase + 1;
      ctx.strokeStyle = "rgba(255, 255, 255, 0.72)";
      ctx.strokeRect(box.x1, box.y1, w, h);

      ctx.lineWidth = isFocused ? lineBase + 1.5 : lineBase;
      ctx.strokeStyle = isFocused ? "#f28c45" : "#4169e1";
      ctx.strokeRect(box.x1, box.y1, w, h);

      if (showScores || isFocused) {
        const tag = `${(box.confidence * 100).toFixed(0)}%`;
        const textW = ctx.measureText(tag).width + 8;
        const labelH = fontPx + 6;
        const labelY = Math.max(0, box.y1 - labelH);
        ctx.fillStyle = isFocused ? "#f28c45" : "#172b4d";
        ctx.fillRect(box.x1, labelY, textW, labelH);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(tag, box.x1 + 4, labelY + fontPx);
      }
    });
    ctx.restore();
  }

  applyZoomToCanvas(annotatedCanvas, annotatedFrame, loadedImage, zoomPercent);
}

export function downloadAnnotatedCanvasPng(annotatedCanvas, filename) {
  if (!annotatedCanvas || annotatedCanvas.width <= 1) return false;
  const stem = (filename || "shelf_audit").replace(/\.[^.]+$/, "");
  try {
    const dataUrl = annotatedCanvas.toDataURL("image/png");
    const link = document.createElement("a");
    link.href = dataUrl;
    link.download = `${stem}_annotated.png`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    return true;
  } catch {
    return false;
  }
}
