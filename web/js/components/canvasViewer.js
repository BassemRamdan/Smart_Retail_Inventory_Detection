/**
 * Side-by-side Original photo vs Annotated Prediction canvas renderer with zoom & PNG download.
 */

export function applyZoomToCanvas(canvasEl, frameEl, img, zoomPercent) {
  if (!canvasEl || !frameEl || !img) return;
  const frameW = Math.max(260, frameEl.clientWidth - 4);
  const frameH = Math.max(220, frameEl.clientHeight - 4);
  const fitScale = Math.min(frameW / img.naturalWidth, frameH / img.naturalHeight);
  const scale = fitScale * (Math.max(50, zoomPercent) / 100);
  canvasEl.style.width = `${Math.round(img.naturalWidth * scale)}px`;
  canvasEl.style.height = `${Math.round(img.naturalHeight * scale)}px`;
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

  const lineBase = Math.max(2, Math.round(annotatedCanvas.width / 500));

  if (showZones) {
    ctx.save();
    ctx.strokeStyle = "#f59e0b";
    ctx.setLineDash([12, 8]);
    ctx.lineWidth = Math.max(2, lineBase);
    for (const z of result.zones || []) {
      if (z.zone_index > 0) {
        ctx.beginPath();
        ctx.moveTo(z.x_start, 0);
        ctx.lineTo(z.x_start, annotatedCanvas.height);
        ctx.stroke();
      }
      if (z.has_empty_gap) {
        ctx.fillStyle = "rgba(239, 68, 68, 0.14)";
        ctx.fillRect(z.x_start, 0, z.x_end - z.x_start, annotatedCanvas.height);
      }
    }
    ctx.restore();
  }

  if (showBoxes) {
    ctx.save();
    ctx.lineWidth = lineBase;
    const fontPx = Math.max(12, Math.round(annotatedCanvas.width / 68));
    ctx.font = `600 ${fontPx}px "Spline Sans Mono", monospace`;
    for (const box of result.detections || []) {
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

  applyZoomToCanvas(annotatedCanvas, annotatedFrame, loadedImage, zoomPercent);
}

export function downloadAnnotatedCanvasPng(annotatedCanvas, filename) {
  if (!annotatedCanvas || annotatedCanvas.width <= 1) return false;
  annotatedCanvas.toBlob((blob) => {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    const stem = (filename || "shelf_audit").replace(/\.[^.]+$/, "");
    link.href = url;
    link.download = `${stem}_annotated.png`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }, "image/png");
  return true;
}
