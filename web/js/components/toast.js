/**
 * Accessible status toast notification helper (polite live region).
 */

let hideTimer = null;

export function showToast(message, kind = "info") {
  const el = document.getElementById("toast-banner");
  if (!el) return;
  el.textContent = message;
  el.dataset.kind = kind;
  el.hidden = false;

  if (hideTimer) clearTimeout(hideTimer);
  hideTimer = setTimeout(() => {
    el.hidden = true;
  }, 4200);
}
