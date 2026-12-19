/* TerraVise workspace interactions. The FastAPI backend serves this file and /api/ask. */
window.VIGYAAN_API_BASE = window.location.origin;

const HISTORY_KEY = "terravise.analysis-history.v1";
const PREFERENCES_KEY = "terravise.preferences.v1";
const MAX_HISTORY_ITEMS = 50;
const MAX_NOTIFICATIONS = 8;
const MAX_IMAGES = 2;
const HEALTH_TIMEOUT_MS = 10000;
const ANALYSIS_TIMEOUT_MS = 180000;

const SUGGESTED_PROMPTS = [
  { label: "Climate & Weather", prompt: "What weather-related patterns are visible in this satellite image?" },
  { label: "Disaster Signals", prompt: "Identify visible signs of flood or wildfire impact in this satellite image." },
  { label: "Satellite Insights", prompt: "Describe the main land cover and infrastructure visible in this image." },
  { label: "Biodiversity", prompt: "What vegetation or natural habitat is visible in this satellite image?" },
  { label: "Earth Maps", prompt: "Describe the geographic features and land cover visible in this image." },
  { label: "Research & Explain", prompt: "Summarize the visible evidence in this satellite image." },
];

const VIEW_COPY = {
  home: ["Home", "Check the local service and jump into an image analysis."],
  explore: ["Explore", "Choose a supported image question and continue in Chat."],
  geography: ["Geography", "Ask about land cover, terrain, water, roads, and built features in an uploaded image."],
  environment: ["Environment", "Ask what environmental features are visible. Results describe image evidence; they are not live forecasts or measurements."],
  satellite: ["Satellite Data", "Choose a single-image, change-detection, or optical–SAR workflow."],
  research: ["Research", "Review the latest analysis report or run an analysis to create one."],
  knowledge: ["Knowledge Base", "See what this local image-analysis workspace supports and what each result means."],
  analytics: ["Analytics", "Usage counts are calculated from this browser’s saved query history."],
  history: ["History", "Reuse a recent question. Query history stays in this browser and does not include uploaded image files."],
  settings: ["Settings", "Set local preferences for image uploads, motion, and trace display."],
};

function readStorage(key, fallback) {
  try {
    const value = JSON.parse(window.localStorage.getItem(key));
    return value ?? fallback;
  } catch (_error) {
    return fallback;
  }
}

function prefersReducedMotion() {
  return window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
}

const storedHistory = readStorage(HISTORY_KEY, []);
const storedPreferences = readStorage(PREFERENCES_KEY, {});

function sanitizeHistoryItem(item) {
  if (!item || typeof item.query !== "string") return null;
  // Deliberately drop any legacy `answer` field: full answers are not kept
  // in browser history, only the question and small run metadata.
  return {
    query: item.query,
    task: typeof item.task === "string" ? item.task : "analysis",
    success: Boolean(item.success),
    confidence: Number.isFinite(item.confidence) ? item.confidence : null,
    modelUsed: typeof item.modelUsed === "string" ? item.modelUsed : undefined,
    latencyMs: Number.isFinite(item.latencyMs) ? item.latencyMs : null,
    createdAt: typeof item.createdAt === "string" && !Number.isNaN(Date.parse(item.createdAt))
      ? item.createdAt
      : new Date().toISOString(),
  };
}

const appState = {
  history: Array.isArray(storedHistory)
    ? storedHistory.map(sanitizeHistoryItem).filter(Boolean)
    : [],
  notifications: [],
  report: null,
  preferences: {
    defaultModality: "Optical",
    reduceMotion: prefersReducedMotion(),
    showTraceByDefault: false,
    ...(storedPreferences && typeof storedPreferences === "object" && !Array.isArray(storedPreferences)
      ? storedPreferences
      : {}),
  },
  backendOnline: null,
  currentView: "chat",
  healthCheckInFlight: null,
  toastTimer: null,
  inputRevision: 0,
  requestInFlight: false,
};

try {
  window.localStorage.setItem(HISTORY_KEY, JSON.stringify(appState.history));
} catch (_error) {
  // Storage may be unavailable; the in-memory history is already sanitized.
}

if (!["Optical", "SAR"].includes(appState.preferences.defaultModality)) appState.preferences.defaultModality = "Optical";
appState.preferences.reduceMotion = Boolean(appState.preferences.reduceMotion);
appState.preferences.showTraceByDefault = Boolean(appState.preferences.showTraceByDefault);

function taskLabel(task) {
  const labels = {
    vqa: "Visual question answering",
    captioning: "Captioning",
    grounding: "Grounding",
    change_detection: "Change detection",
    optical_sar: "Optical–SAR fusion",
  };
  return labels[task] || (task ? String(task).replaceAll("_", " ") : "Analysis");
}

function createElement(tagName, className, text) {
  const element = document.createElement(tagName);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function createButton(label, className, action, extra = {}) {
  const button = createElement("button", className, label);
  button.type = "button";
  if (action) button.dataset.action = action;
  Object.entries(extra).forEach(([key, value]) => {
    button.dataset[key] = value;
  });
  return button;
}


function bumpInputRevision() {
  appState.inputRevision += 1;
}

function invalidateReport() {
  appState.report = null;
  const download = document.getElementById("ask-report-download");
  if (download) download.hidden = true;
  document.querySelectorAll('[data-action="download-report"]').forEach((button) => {
    button.disabled = true;
  });
}

async function fetchWithTimeout(url, options = {}, timeoutMs = ANALYSIS_TIMEOUT_MS) {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } catch (error) {
    if (error?.name === "AbortError") {
      const timeoutError = new Error(
        `The request timed out after ${Math.round(timeoutMs / 1000)} seconds. The service may still be busy; check it and try again.`,
      );
      timeoutError.code = "timeout";
      throw timeoutError;
    }
    const networkError = new Error(
      "Couldn't reach the analysis service. Check that the local FastAPI app is running, then retry.",
    );
    networkError.code = "network";
    networkError.cause = error;
    throw networkError;
  } finally {
    window.clearTimeout(timer);
  }
}

function describeErrorDetail(detail) {
  if (!detail) return "";
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((entry) => {
        if (typeof entry === "string") return entry;
        const where = Array.isArray(entry?.loc) ? entry.loc.join(".") : "";
        const message = entry?.msg || entry?.message || "";
        return [where, message].filter(Boolean).join(": ");
      })
      .filter(Boolean)
      .join("; ");
  }
  if (typeof detail === "object") return detail.message || detail.error || "";
  return String(detail);
}

// Parse an API response defensively: JSON error/detail, FastAPI validation
// arrays, non-JSON bodies, and empty bodies all become a readable message.
async function parseApiResponse(response) {
  const text = await response.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch (_error) {
      data = null;
    }
  }
  if (!response.ok) {
    const detail = describeErrorDetail(data?.error) || describeErrorDetail(data?.detail);
    const message = detail
      || (text && data === null
        ? `The service returned an unexpected non-JSON response (HTTP ${response.status}).`
        : `The request failed (HTTP ${response.status}). Check the image and question, then try again.`);
    const error = new Error(message);
    error.code = "http";
    error.status = response.status;
    error.data = data;
    throw error;
  }
  if (!data || typeof data !== "object") {
    const error = new Error("The service returned an unreadable response. Please try again.");
    error.code = "bad-response";
    throw error;
  }
  return data;
}

function collectWarnings(data, trace) {
  const warnings = [];
  [data?.warnings, trace?.warnings].forEach((list) => {
    if (Array.isArray(list)) {
      list.forEach((warning) => {
        const text = typeof warning === "string" ? warning : describeErrorDetail(warning);
        if (text && !warnings.includes(text)) warnings.push(text);
      });
    }
  });
  return warnings;
}

// A missing/blocked fusion checkpoint returns HTTP 200 with an explanatory
// answer; surface it as a warning, never as a successful prediction.
function isBlockedFusion(data, trace) {
  const status = String(data?.status || trace?.status || "").toLowerCase();
  if (["blocked", "warning", "unavailable", "not_loaded"].includes(status)) return true;
  const answer = String(data?.answer || "");
  const definition = String(data?.confidence_definition || "");
  return /checkpoint is not loaded|checkpoint.*missing|no inference was executed/i.test(`${answer} ${definition}`);
}

function updateBackendStatus(online, detail = "") {
  appState.backendOnline = online;
  const statusText = document.getElementById("system-status-text");
  const statusPill = document.querySelector(".status-pill");
  const workspaceStatus = document.getElementById("workspace-backend-status");
  if (statusText) statusText.textContent = online ? "SERVICE AVAILABLE" : "SERVICE UNAVAILABLE";
  if (statusPill) {
    statusPill.classList.toggle("is-offline", !online);
    statusPill.classList.remove("is-checking");
    statusPill.title = detail || (online ? "FastAPI health check passed." : "FastAPI health check failed.");
  }
  if (workspaceStatus) workspaceStatus.textContent = online ? "Available" : "Unavailable";
}

function checkBackendHealth(options = {}) {
  if (appState.healthCheckInFlight) return appState.healthCheckInFlight;
  appState.healthCheckInFlight = runHealthCheck(options)
    .finally(() => { appState.healthCheckInFlight = null; });
  return appState.healthCheckInFlight;
}

async function runHealthCheck({ quiet = false } = {}) {
  const statusText = document.getElementById("system-status-text");
  const statusPill = document.querySelector(".status-pill");
  if (statusText) statusText.textContent = "CHECKING SERVICE";
  statusPill?.classList.add("is-checking");
  statusPill?.classList.remove("is-offline");
  try {
    const response = await fetchWithTimeout(
      `${window.VIGYAAN_API_BASE}/api/health`,
      { method: "GET" },
      HEALTH_TIMEOUT_MS,
    );
    const payload = await parseApiResponse(response);
    if (payload.status !== "ok") throw new Error(describeErrorDetail(payload.detail) || "Health check failed.");
    updateBackendStatus(true, `${payload.service || "FastAPI"} is available.`);
    if (!quiet) {
      recordNotification("Backend health check passed.", "success");
      showToast("Backend is available.", "success");
    }
    return true;
  } catch (error) {
    updateBackendStatus(false, error.message || "Could not reach the local FastAPI service.");
    if (!quiet) {
      recordNotification("Backend health check failed. Start the FastAPI app and try again.", "error");
      showToast("Backend is unavailable. Start the FastAPI app and retry.", "error");
    }
    return false;
  }
}

function saveHistory(item) {
  const clean = sanitizeHistoryItem(item);
  if (!clean) return;
  appState.history = [clean, ...appState.history].slice(0, MAX_HISTORY_ITEMS);
  try {
    window.localStorage.setItem(HISTORY_KEY, JSON.stringify(appState.history));
  } catch (_error) {
    showToast("This browser could not save query history. The analysis result is still available.", "warning");
  }
  updateWorkspaceSummary();
}

function savePreferences() {
  try {
    window.localStorage.setItem(PREFERENCES_KEY, JSON.stringify(appState.preferences));
  } catch (_error) {
    showToast("This browser could not save your preferences.", "warning");
  }
}

function updateWorkspaceSummary() {
  const count = document.getElementById("workspace-analysis-count");
  const lastTask = document.getElementById("workspace-last-task");
  if (count) count.textContent = String(appState.history.length);
  if (lastTask) lastTask.textContent = appState.history[0] ? taskLabel(appState.history[0].task) : "None yet";
}

function showToast(message, kind = "info") {
  const toast = document.getElementById("app-toast");
  if (!toast) return;
  toast.dataset.kind = kind;
  toast.hidden = false;
  toast.textContent = "";
  window.setTimeout(() => { toast.textContent = message; }, 30);
  window.clearTimeout(appState.toastTimer);
  appState.toastTimer = window.setTimeout(() => {
    toast.hidden = true;
  }, 4200);
}

function recordNotification(message, kind = "info") {
  appState.notifications.unshift({ message, kind, createdAt: new Date().toISOString() });
  appState.notifications = appState.notifications.slice(0, MAX_NOTIFICATIONS);
  renderNotifications();
}

function renderNotifications() {
  const list = document.getElementById("notification-list");
  const empty = document.getElementById("notifications-empty");
  const count = document.getElementById("notification-count");
  if (!list) return;
  list.replaceChildren();
  if (empty) empty.hidden = appState.notifications.length > 0;
  if (count) {
    count.hidden = appState.notifications.length === 0;
    count.textContent = appState.notifications.length > 9 ? "9+" : String(appState.notifications.length);
  }
  appState.notifications.forEach((item) => {
    const row = createElement("li", `notification-item is-${item.kind}`);
    row.append(createElement("span", "notification-mark", item.kind === "success" || item.kind === "info" ? "•" : "!"));
    const copy = createElement("div", "notification-copy");
    copy.append(createElement("p", "", item.message));
    const time = createElement("time", "", new Date(item.createdAt).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }));
    time.dateTime = item.createdAt;
    copy.append(time);
    row.append(copy);
    list.append(row);
  });
}

function setPopover(button, panel, open) {
  if (!button || !panel) return;
  panel.hidden = !open;
  button.setAttribute("aria-expanded", String(open));
}

function closePopovers() {
  setPopover(document.getElementById("notifications-button"), document.getElementById("notifications-popover"), false);
  setPopover(document.getElementById("workspace-info-button"), document.getElementById("workspace-info-popover"), false);
}

function wirePopovers() {
  const pairs = [
    [document.getElementById("notifications-button"), document.getElementById("notifications-popover")],
    [document.getElementById("workspace-info-button"), document.getElementById("workspace-info-popover")],
  ];
  pairs.forEach(([button, panel]) => {
    button?.addEventListener("click", () => {
      const open = button.getAttribute("aria-expanded") !== "true";
      closePopovers();
      setPopover(button, panel, open);
    });
  });
  document.getElementById("clear-notifications")?.addEventListener("click", () => {
    appState.notifications = [];
    renderNotifications();
  });
  document.addEventListener("click", (event) => {
    if (!event.target.closest(".popover-anchor")) closePopovers();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    const openButton = pairs.find(([button]) => button?.getAttribute("aria-expanded") === "true")?.[0];
    closePopovers();
    openButton?.focus();
  });
  document.querySelectorAll("[data-open-view]").forEach((button) => {
    button.addEventListener("click", () => {
      showView(button.dataset.openView);
      closePopovers();
    });
  });
}

function buildReportDownload() {
  if (!appState.report) {
    showToast("Run an analysis first to create a report.", "info");
    return;
  }
  const blob = new Blob([JSON.stringify(appState.report, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = createElement("a");
  link.href = url;
  link.download = "satquery_report.json";
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  recordNotification("Downloaded satquery_report.json.", "success");
  showToast("Report downloaded.", "success");
}

function wireAskForm() {
  const form = document.getElementById("ask-form");
  const input = document.getElementById("ask-input");
  const answerBox = document.getElementById("ask-answer");
  const answerQuestion = document.getElementById("ask-answer-question");
  const answerText = document.getElementById("ask-answer-text");
  const answerHeading = document.getElementById("ask-answer-heading");
  const answerClose = document.getElementById("ask-answer-close");
  const liveStatus = document.getElementById("ask-live-status");
  const summarySection = document.getElementById("ask-result-summary");
  const summaryBanner = document.getElementById("ask-result-banner");
  const summaryList = document.getElementById("ask-summary-list");
  const warningList = document.getElementById("ask-warning-list");
  const imageInput = document.getElementById("ask-images");
  const attachButton = document.getElementById("attach-images-btn");
  const uploadButton = document.getElementById("upload-images-btn");
  const fileSummary = document.getElementById("file-summary");
  const compatibilityStatus = document.getElementById("compatibility-status");
  const selectedFilesList = document.getElementById("selected-files");
  const modalityControls = document.getElementById("modality-controls");
  const modalityA = document.getElementById("modality-a");
  const modalityB = document.getElementById("modality-b");
  const modalityALabel = document.getElementById("modality-a-label");
  const modalityBLabel = document.getElementById("modality-b-label");
  const modalityBField = document.getElementById("modality-b-field");
  const confidenceSection = document.getElementById("ask-confidence-section");
  const confidenceText = document.getElementById("ask-confidence-text");
  const evidenceSection = document.getElementById("ask-evidence-section");
  const evidenceImage = document.getElementById("ask-answer-evidence");
  const evidenceEmpty = document.getElementById("ask-evidence-empty");
  const traceWrap = document.getElementById("ask-answer-trace-wrap");
  const traceText = document.getElementById("ask-answer-trace");
  const reportDownload = document.getElementById("ask-report-download");
  if (!form || !input) return;

  function announce(message) {
    if (!liveStatus) return;
    // Clear first so repeated identical messages are re-announced.
    liveStatus.textContent = "";
    window.setTimeout(() => {
      liveStatus.textContent = message;
    }, 30);
  }

  function focusAnswerPanel() {
    if (!answerBox) return;
    answerBox.scrollIntoView({
      block: "nearest",
      behavior: appState.preferences.reduceMotion || prefersReducedMotion() ? "auto" : "smooth",
    });
    answerBox.focus({ preventScroll: true });
  }

  function resetResultSections() {
    if (summarySection) summarySection.hidden = true;
    if (summaryBanner) {
      summaryBanner.hidden = true;
      summaryBanner.textContent = "";
      summaryBanner.className = "ask-result-banner";
    }
    summaryList?.replaceChildren();
    if (warningList) {
      warningList.hidden = true;
      warningList.replaceChildren();
    }
    confidenceSection.hidden = true;
    evidenceSection.hidden = true;
    evidenceImage.hidden = true;
    evidenceImage.removeAttribute("src");
    evidenceEmpty.hidden = true;
    traceWrap.hidden = true;
    reportDownload.hidden = true;
  }

  function showAnswer(question, text, heading = "Answer") {
    if (!answerBox) return;
    answerQuestion.textContent = `Question: ${question}`;
    if (answerHeading) answerHeading.textContent = heading;
    answerText.textContent = text;
    resetResultSections();
    answerBox.hidden = false;
  }

  function renderSummary({ task, model, router, warnings, banner, bannerKind }) {
    if (!summarySection || !summaryList) return;
    summaryList.replaceChildren();
    const rows = [
      ["Task", taskLabel(task)],
      ["Model", model || "Not reported"],
      ["Router", router || "Not reported"],
    ];
    rows.forEach(([label, value]) => {
      const row = createElement("div", "ask-summary-row");
      row.append(createElement("dt", "", label), createElement("dd", "", value));
      summaryList.append(row);
    });
    if (banner && summaryBanner) {
      summaryBanner.textContent = banner;
      summaryBanner.className = `ask-result-banner is-${bannerKind || "warning"}`;
      summaryBanner.hidden = false;
    }
    if (warningList) {
      warningList.replaceChildren();
      warnings.forEach((warning) => warningList.append(createElement("li", "", warning)));
      warningList.hidden = warnings.length === 0;
    }
    summarySection.hidden = false;
  }

  function routerSummary(trace) {
    const score = trace.router_score ?? trace.router_confidence;
    const method = trace.router_score_method || trace.router_method || "";
    if (typeof score !== "number" || !Number.isFinite(score)) {
      return method ? `Method: ${method}` : "Not reported";
    }
    return `Score ${score.toFixed(3)}${method ? ` (${method})` : ""} — routing similarity, not answer correctness`;
  }

  function selectedFiles() {
    return imageInput ? Array.from(imageInput.files || []) : [];
  }

  function selectedModalities() {
    return [modalityA?.value || appState.preferences.defaultModality, modalityB?.value || "Optical"];
  }

  // Reflect the ordered selection immediately (visible status area under the
  // search bar, not only inside the closed drawer) and reject >2 files
  // instead of silently analysing the first two.
  const SUPPORTED_EXTENSIONS = [".tif", ".tiff", ".png", ".jpg", ".jpeg"];

  function unsupportedFiles(files) {
    return files.filter((file) => !SUPPORTED_EXTENSIONS.some(
      (extension) => file.name.toLowerCase().endsWith(extension),
    ));
  }

  function updateImageCompatibility() {
    const files = selectedFiles();
    const count = files.length;
    const modalities = selectedModalities();
    const tooMany = count > MAX_IMAGES;
    const unsupported = unsupportedFiles(files);

    if (fileSummary) {
      fileSummary.textContent = count === 0
        ? "Upload 1 image, or 2 for change/fusion"
        : tooMany
          ? `${count} images selected — too many (maximum ${MAX_IMAGES})`
          : `${count} image${count === 1 ? "" : "s"} selected`;
    }

    if (selectedFilesList) {
      selectedFilesList.replaceChildren();
      files.forEach((file, index) => {
        const modality = index < MAX_IMAGES ? ` — ${modalities[index]}` : " — not accepted";
        selectedFilesList.append(createElement("li", "", `Image ${index + 1}: ${file.name}${modality}`));
      });
      selectedFilesList.hidden = count === 0;
    }

    if (modalityControls) modalityControls.hidden = count === 0 || tooMany || unsupported.length > 0;
    if (modalityBField) modalityBField.hidden = count < 2;
    if (modalityALabel) {
      modalityALabel.textContent = files[0] ? `Image 1 modality (${files[0].name})` : "Image 1 modality";
    }
    if (modalityBLabel) {
      modalityBLabel.textContent = files[1] ? `Image 2 modality (${files[1].name})` : "Image 2 modality";
    }
    [modalityA, modalityB].forEach((select) => {
      if (select) select.disabled = tooMany || unsupported.length > 0;
    });

    if (!compatibilityStatus) return;
    compatibilityStatus.classList.toggle("is-error", tooMany || unsupported.length > 0);
    if (unsupported.length > 0) {
      compatibilityStatus.textContent = `Unsupported file type: ${unsupported.map((file) => file.name).join(", ")}. `
        + "Choose .tif, .tiff, .png, .jpg, or .jpeg images. Nothing will be submitted until then.";
    } else if (count === 0) {
      compatibilityStatus.textContent = "Select an image to see compatible analyses.";
    } else if (tooMany) {
      compatibilityStatus.textContent = `Too many images: ${count} selected, but at most ${MAX_IMAGES} can be analysed. `
        + "Remove the extra file(s) and select 1 image, or exactly 2 in order. Nothing will be submitted until then.";
    } else if (count === 1) {
      compatibilityStatus.textContent = `Image 1 (${files[0].name}, ${modalities[0]}) selected — ready for VQA, captioning, or grounding.`;
    } else if (modalities.includes("Optical") && modalities.includes("SAR")) {
      compatibilityStatus.textContent = `Image 1 (${files[0].name}, ${modalities[0]}) + Image 2 (${files[1].name}, ${modalities[1]}) — ready for optical–SAR fusion.`;
    } else {
      compatibilityStatus.textContent = `Image 1 (${files[0].name}, ${modalities[0]}) + Image 2 (${files[1].name}, ${modalities[1]}) — ready for change detection. Choose one Optical and one SAR for fusion.`;
    }
  }

  function onInputsChanged() {
    bumpInputRevision();
    invalidateReport();
    updateImageCompatibility();
  }

  [attachButton, uploadButton].forEach((button) => {
    button?.addEventListener("click", () => imageInput?.click());
  });
  imageInput?.addEventListener("change", () => {
    onInputsChanged();
    if (selectedFiles().length > MAX_IMAGES) {
      showToast(`Select at most ${MAX_IMAGES} images. The extra file(s) were not accepted for analysis.`, "error");
      recordNotification("Too many images selected; analysis blocked until at most two are chosen.", "error");
    } else if (unsupportedFiles(selectedFiles()).length > 0) {
      showToast("Unsupported file type. Choose .tif, .tiff, .png, .jpg, or .jpeg images.", "error");
      recordNotification("Unsupported image type selected; analysis blocked.", "error");
    }
  });
  [modalityA, modalityB].forEach((select) => select?.addEventListener("change", onInputsChanged));
  input.addEventListener("input", () => {
    bumpInputRevision();
    if (appState.report && input.value.trim() !== appState.report.query) invalidateReport();
  });
  updateImageCompatibility();

  answerClose?.addEventListener("click", () => {
    answerBox.hidden = true;
    input.focus();
  });
  answerBox?.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      answerBox.hidden = true;
      input.focus();
    }
  });
  reportDownload?.addEventListener("click", buildReportDownload);

  if (evidenceImage) {
    evidenceImage.addEventListener("error", () => {
      if (evidenceImage.hidden || !evidenceImage.getAttribute("src")) return;
      evidenceImage.hidden = true;
      evidenceEmpty.textContent = "Visual evidence was returned but could not be displayed in this browser. "
        + "It is still included in the downloadable report.";
      evidenceEmpty.hidden = false;
    });
    evidenceImage.addEventListener("load", () => {
      if (evidenceImage.getAttribute("src")) {
        evidenceImage.hidden = false;
        evidenceEmpty.hidden = true;
      }
    });
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (appState.requestInFlight) return;
    // Snapshot everything being submitted so later typing/selection changes
    // cannot rewrite what this run (and its report) refers to.
    const submittedQuery = input.value.trim();
    const submittedFiles = selectedFiles();
    const submittedModalities = selectedModalities();
    const submittedRevision = appState.inputRevision;

    if (!submittedQuery) {
      input.focus();
      showToast("Enter a question to start an analysis.", "warning");
      return;
    }
    if (submittedFiles.length > MAX_IMAGES) {
      updateImageCompatibility();
      announce(`Too many images selected. Select at most ${MAX_IMAGES} images before submitting.`);
      showToast(`Select at most ${MAX_IMAGES} images before submitting.`, "error");
      (attachButton || input).focus();
      return;
    }
    if (unsupportedFiles(submittedFiles).length > 0) {
      updateImageCompatibility();
      announce("Unsupported file type selected. Choose .tif, .tiff, .png, .jpg, or .jpeg images before submitting.");
      showToast("Unsupported file type. Choose .tif, .tiff, .png, .jpg, or .jpeg images.", "error");
      (attachButton || input).focus();
      return;
    }

    invalidateReport();
    showAnswer(submittedQuery, "Analyzing image…", "Analysis in progress");
    announce("Analysis started.");
    const submitButton = form.querySelector("button[type='submit']");
    if (submitButton) submitButton.disabled = true;
    form.setAttribute("aria-busy", "true");
    answerBox?.setAttribute("aria-busy", "true");
    appState.requestInFlight = true;

    try {
      const body = new FormData();
      body.append("query", submittedQuery);
      submittedFiles.forEach((file, index) => body.append(`image${index + 1}`, file));
      body.append("modality1", submittedModalities[0]);
      body.append("modality2", submittedModalities[1]);

      const response = await fetchWithTimeout(
        `${window.VIGYAAN_API_BASE}/api/ask`,
        { method: "POST", body },
        ANALYSIS_TIMEOUT_MS,
      );
      const data = await parseApiResponse(response);
      const trace = data.trace && typeof data.trace === "object" ? data.trace : {};
      const answer = typeof data.answer === "string" && data.answer ? data.answer : "Analysis completed.";
      const warnings = collectWarnings(data, trace);
      const blocked = isBlockedFusion(data, trace);
      if (blocked && !warnings.some((warning) => /checkpoint/i.test(warning))) {
        warnings.unshift("Optical–SAR fusion is blocked because its checkpoint is not loaded; no fusion prediction was made.");
      }

      showAnswer(submittedQuery, answer, blocked ? "Result — action needed" : "Answer");
      renderSummary({
        task: trace.task_detected,
        model: trace.model_used,
        router: routerSummary(trace),
        warnings,
        banner: blocked
          ? "Warning: fusion checkpoint unavailable — this is not a fusion prediction."
          : warnings.length
            ? "Completed with warnings — see below."
            : "",
        bannerKind: "warning",
      });

      const confidenceDefinition = data.confidence_definition || "No confidence explanation was returned.";
      confidenceText.textContent = typeof data.confidence === "number" && Number.isFinite(data.confidence)
        ? `${data.confidence.toFixed(3)} — ${confidenceDefinition}`
        : `Not reported — ${confidenceDefinition}`;
      confidenceSection.hidden = false;

      evidenceSection.hidden = false;
      if (typeof data.evidence_image === "string" && data.evidence_image) {
        const names = submittedFiles.map((file) => file.name).join(" and ");
        evidenceImage.alt = `Visual evidence for ${taskLabel(trace.task_detected)}`
          + (names ? ` from ${names}` : "")
          + `, answering: ${submittedQuery}`;
        evidenceEmpty.hidden = true;
        evidenceImage.hidden = true; // load handler reveals it
        evidenceImage.src = data.evidence_image;
      } else {
        evidenceImage.hidden = true;
        evidenceImage.removeAttribute("src");
        evidenceEmpty.textContent = blocked
          ? "No visual evidence: fusion did not run because the checkpoint is unavailable."
          : "No visual evidence was returned for this analysis.";
        evidenceEmpty.hidden = false;
      }
      traceText.textContent = JSON.stringify(trace, null, 2);
      traceWrap.hidden = false;
      traceWrap.open = Boolean(appState.preferences.showTraceByDefault);

      if (submittedRevision === appState.inputRevision) {
        appState.report = {
          generated_at: new Date().toISOString(),
          query: submittedQuery,
          inputs: submittedFiles.map((file, index) => ({
            order: index + 1,
            filename: file.name,
            modality: submittedModalities[index],
          })),
          response: data,
        };
        reportDownload.hidden = false;
      } else {
        // Inputs changed mid-flight: do not offer a report that no longer
        // matches what is on screen.
        invalidateReport();
        announce("Analysis finished, but the question or inputs changed during the run, so the report download was cleared. Resubmit to create a matching report.");
      }

      saveHistory({
        query: submittedQuery,
        task: trace.task_detected || "analysis",
        success: !blocked,
        confidence: typeof data.confidence === "number" ? data.confidence : null,
        modelUsed: trace.model_used || "Unknown",
        latencyMs: trace.latency_ms ?? null,
        createdAt: new Date().toISOString(),
      });
      if (blocked) {
        recordNotification("Optical–SAR fusion blocked: checkpoint not loaded.", "warning");
        showToast("Fusion checkpoint unavailable — see the warning in the result panel.", "warning");
        announce("Analysis finished with a warning: the optical–SAR fusion checkpoint is not loaded, so no fusion prediction was made.");
      } else if (warnings.length) {
        recordNotification(`${taskLabel(trace.task_detected)} completed with warnings.`, "warning");
        showToast("Analysis complete with warnings. See the result summary.", "warning");
        announce(`Analysis complete with ${warnings.length} warning${warnings.length === 1 ? "" : "s"}.`);
      } else {
        recordNotification(`${taskLabel(trace.task_detected)} completed.`, "success");
        showToast("Analysis complete.", "success");
        announce("Analysis complete.");
      }
      // Only clear the box if it still holds the submitted question; never
      // erase a newer question typed while the analysis was running.
      if (input.value.trim() === submittedQuery) input.value = "";
      focusAnswerPanel();
    } catch (error) {
      console.error("TerraVise request failed:", error);
      invalidateReport();
      const message = error?.message || "The analysis could not be completed. Check the image and try again.";
      showAnswer(submittedQuery, message, "Analysis could not be completed");
      renderSummary({
        task: "request",
        model: "Not reported",
        router: "Not reported",
        warnings: [],
        banner: error?.code === "timeout"
          ? "Warning: the request timed out; no result was produced."
          : "Warning: no result was produced for this submission.",
        bannerKind: "error",
      });
      saveHistory({
        query: submittedQuery,
        task: error?.code === "network" || error?.code === "timeout" ? "connection" : "request",
        success: false,
        createdAt: new Date().toISOString(),
      });
      recordNotification(message, "error");
      showToast("Analysis needs attention. See the result panel for details.", "error");
      announce(`Analysis failed. ${message}`);
      focusAnswerPanel();
    } finally {
      appState.requestInFlight = false;
      if (submitButton) submitButton.disabled = false;
      form.removeAttribute("aria-busy");
      answerBox?.removeAttribute("aria-busy");
    }
  });

  document.querySelectorAll("[data-prompt]").forEach((button) => {
    button.addEventListener("click", () => {
      input.value = button.dataset.prompt;
      input.dispatchEvent(new Event("input", { bubbles: true }));
      input.focus();
      showToast("Prompt added. Attach an image, then submit it.", "info");
    });
  });
}

function appendParagraph(parent, text, className = "view-copy") {
  parent.append(createElement("p", className, text));
}

function promptButton(prompt, label = "Use prompt") {
  const button = createButton(label, "view-prompt-button", "prompt", { prompt });
  return button;
}

function renderPromptList(parent, prompts) {
  const list = createElement("div", "view-prompt-list");
  prompts.forEach((item) => {
    const row = createElement("div", "view-prompt-row");
    const copy = createElement("p", "", item.prompt);
    row.append(copy, promptButton(item.prompt, item.label || "Use prompt"));
    list.append(row);
  });
  parent.append(list);
}

function appendViewSection(parent, title, copy) {
  const section = createElement("section", "workspace-section");
  section.append(createElement("h3", "", title));
  if (copy) appendParagraph(section, copy);
  parent.append(section);
  return section;
}

function renderHome(parent) {
  const section = appendViewSection(parent, "Start an image analysis", "Choose a workflow, add the required image files, then submit a question in Chat.");
  renderPromptList(section, [
    { label: "Ask about one image", prompt: "How many buildings are visible in this satellite image?" },
    { label: "Compare two images", prompt: "What changed between these two satellite images?" },
    { label: "Combine optical and SAR", prompt: "Use the optical and SAR images together to describe the land cover." },
  ]);
  const actions = createElement("div", "view-actions");
  actions.append(createButton("Check backend", "secondary-action", "check-health"));
  parent.append(actions);
}

function renderExplore(parent) {
  const section = appendViewSection(parent, "Suggested questions", "These prompts are shortcuts into the existing VQA, captioning, grounding, and paired-image workflows.");
  renderPromptList(section, SUGGESTED_PROMPTS);
}

function renderThematicPrompts(parent, prompts) {
  const section = appendViewSection(parent, "Try a question", "These questions need an uploaded image. The model answers from visible image content and does not query live weather or map services.");
  renderPromptList(section, prompts.map((prompt) => ({ prompt })));
}

function renderSatellite(parent) {
  const section = appendViewSection(parent, "Choose an image workflow", "The backend supports one-image analysis, two-image change detection, and optical–SAR fusion through the existing /api/ask endpoint.");
  renderPromptList(section, [
    { label: "Single-image VQA", prompt: "How many buildings are visible in this satellite image?" },
    { label: "Ground an object", prompt: "Highlight the river in this satellite image." },
    { label: "Change detection (2 images)", prompt: "What changed between these two satellite images?" },
    { label: "Optical–SAR fusion (2 images)", prompt: "Use the optical and SAR images together to describe land cover." },
  ]);
  appendParagraph(section, "For two images, set each image’s modality in the upload drawer. Fusion requires one Optical and one SAR image; change detection compares a pair of images.", "view-note");
}

function renderResearch(parent) {
  const section = appendViewSection(parent, "Analysis report", "The JSON report contains the submitted question, the ordered input filenames and modalities, and the complete API response from the most recent analysis in this page. Changing the question or inputs clears it so a stale report is never downloaded.");
  const download = createButton("Download satquery_report.json", "secondary-action", "download-report");
  download.disabled = !appState.report;
  section.append(download);
  if (!appState.report) appendParagraph(section, "Run an analysis in Chat to enable the report download.", "view-empty-state");
  else appendParagraph(section, `Latest report: “${appState.report.query}” (${taskLabel(appState.report.response?.trace?.task_detected)}).`, "view-report-summary");
}

function renderKnowledge(parent) {
  const section = appendViewSection(parent, "Supported analysis tools", "Upload image data before asking a question. Results include an answer, confidence explanation, visual evidence when available, and an execution trace.");
  const list = createElement("ul", "capability-list");
  [
    ["Visual question answering", "Ask a question about one uploaded image."],
    ["Captioning", "Generate a short description of one uploaded image."],
    ["Grounding", "Locate a text-described region with CLIP patch similarity."],
    ["Change detection", "Compare two uploaded images."],
    ["Optical–SAR fusion", "Analyze an Optical + SAR pair when the fusion checkpoint is installed."],
  ].forEach(([title, detail]) => {
    const item = createElement("li", "capability-item");
    item.append(createElement("strong", "", title), createElement("span", "", detail));
    list.append(item);
  });
  section.append(list);
}

function renderAnalytics(parent) {
  const section = appendViewSection(parent, "This browser", "Counts use locally saved question metadata only. Uploaded image files are never stored in history.");
  const counts = appState.history.reduce((result, item) => {
    const key = item.task || "analysis";
    result[key] = (result[key] || 0) + 1;
    return result;
  }, {});
  const summary = createElement("dl", "analytics-list");
  const rows = [
    ["Saved queries", String(appState.history.length)],
    ["Completed analyses", String(appState.history.filter((item) => item.success).length)],
    ["Most recent task", appState.history[0] ? taskLabel(appState.history[0].task) : "None yet"],
    ["Last response time", appState.history[0]?.latencyMs != null ? `${Number(appState.history[0].latencyMs).toFixed(0)} ms` : "Not available"],
  ];
  rows.forEach(([label, value]) => {
    const row = createElement("div", "analytics-row");
    row.append(createElement("dt", "", label), createElement("dd", "", value));
    summary.append(row);
  });
  section.append(summary);
  const taskSection = appendViewSection(parent, "Tool usage", "Number of saved queries by detected route.");
  const taskList = createElement("ul", "usage-list");
  const entries = Object.entries(counts);
  if (!entries.length) taskList.append(createElement("li", "view-empty-state", "No queries have been saved in this browser yet."));
  entries.forEach(([task, count]) => taskList.append(createElement("li", "", `${taskLabel(task)}: ${count}`)));
  taskSection.append(taskList);
}

function renderHistory(parent) {
  const section = appendViewSection(parent, "Recent questions", "Choose a saved question to put it back in Chat. Image files are not saved.");
  if (!appState.history.length) {
    appendParagraph(section, "Your submitted questions will appear here after the first analysis.", "view-empty-state");
    return;
  }
  const list = createElement("ul", "history-list");
  appState.history.slice(0, 30).forEach((item) => {
    const row = createElement("li", "history-item");
    const copy = createElement("div", "history-copy");
    copy.append(createElement("p", "history-question", item.query));
    const meta = [taskLabel(item.task), new Date(item.createdAt).toLocaleString()];
    if (item.success) meta.push("Completed");
    else meta.push("Needs attention");
    copy.append(createElement("p", "history-meta", meta.join(" · ")));
    row.append(copy, createButton("Use question", "secondary-action", "history-prompt", { prompt: item.query }));
    list.append(row);
  });
  section.append(list);
  section.append(createButton("Clear saved history", "quiet-action", "clear-history"));
}

function renderSettings(parent) {
  const section = appendViewSection(parent, "Analysis preferences", "Preferences are stored in this browser only.");
  const settings = createElement("div", "settings-list");

  const modalityRow = createElement("label", "setting-row");
  const modalityCopy = createElement("span", "setting-copy");
  modalityCopy.append(createElement("strong", "", "Default image modality"), createElement("small", "", "Used for new uploads until you change the modality in the upload drawer."));
  const modalitySelect = document.createElement("select");
  modalitySelect.id = "setting-default-modality";
  ["Optical", "SAR"].forEach((value) => {
    const option = createElement("option", "", value);
    option.value = value;
    option.selected = appState.preferences.defaultModality === value;
    modalitySelect.append(option);
  });
  modalityRow.append(modalityCopy, modalitySelect);
  settings.append(modalityRow);

  settings.append(createPreferenceToggle(
    "Reduce decorative motion",
    "Apply reduced-motion styles to the workspace.",
    "reduceMotion",
  ));
  settings.append(createPreferenceToggle(
    "Open execution trace after each result",
    "Show the trace details expanded when an analysis completes.",
    "showTraceByDefault",
  ));
  section.append(settings);
  appendParagraph(section, "Saved history includes your question and small run metadata only — not the full answer and not uploaded image contents.", "privacy-note");

  const actions = createElement("div", "view-actions");
  const healthButton = createButton("Check backend connection", "secondary-action", "check-health");
  const clearButton = createButton("Clear saved history", "quiet-action", "clear-history");
  actions.append(healthButton, clearButton);
  section.append(actions);

  modalitySelect.addEventListener("change", () => {
    appState.preferences.defaultModality = modalitySelect.value;
    savePreferences();
    const primarySelect = document.getElementById("modality-a");
    if (primarySelect && primarySelect.value !== modalitySelect.value) {
      primarySelect.value = modalitySelect.value;
      primarySelect.dispatchEvent(new Event("change", { bubbles: true }));
    }
    showToast(`Default modality set to ${modalitySelect.value}.`, "success");
  });
}

function createPreferenceToggle(title, description, key) {
  const row = createElement("label", "setting-row");
  const copy = createElement("span", "setting-copy");
  copy.append(createElement("strong", "", title), createElement("small", "", description));
  const checkbox = document.createElement("input");
  checkbox.type = "checkbox";
  checkbox.checked = Boolean(appState.preferences[key]);
  checkbox.addEventListener("change", () => {
    appState.preferences[key] = checkbox.checked;
    savePreferences();
    if (key === "reduceMotion") document.body.classList.toggle("reduce-motion", checkbox.checked);
    showToast(`${title} ${checkbox.checked ? "enabled" : "disabled"}.`, "success");
  });
  row.append(copy, checkbox);
  return row;
}

function renderViewContent(view) {
  const content = document.getElementById("workspace-view-content");
  if (!content) return;
  content.replaceChildren();
  const renderers = {
    home: renderHome,
    explore: renderExplore,
    geography: (target) => renderThematicPrompts(target, [
      "Which land-cover types are visible in this image?",
      "Is there a river or coastline in the image?",
      "What roads, buildings, or other infrastructure can you see?",
    ]),
    environment: (target) => renderThematicPrompts(target, [
      "What vegetation or natural habitat is visible in this satellite image?",
      "Are there visible signs of flooding or wildfire impact?",
      "Describe the visible water and land-cover features.",
    ]),
    satellite: renderSatellite,
    research: renderResearch,
    knowledge: renderKnowledge,
    analytics: renderAnalytics,
    history: renderHistory,
    settings: renderSettings,
  };
  (renderers[view] || renderHome)(content);
}

function showView(view, { focus = true } = {}) {
  if (view !== "chat" && !VIEW_COPY[view]) view = "home";
  appState.currentView = view;
  const chat = view === "chat";
  try {
    window.history.replaceState(null, "", chat ? window.location.pathname + window.location.search : `#${view}`);
  } catch (_error) { /* hash sync is cosmetic */ }
  const workspace = document.getElementById("workspace-view");
  const canvasContent = document.querySelector(".canvas-content");
  const leftStack = document.querySelector(".left-stack");
  const rightStack = document.querySelector(".right-stack");
  document.querySelectorAll(".nav-link").forEach((link) => {
    const active = link.dataset.view === view;
    link.classList.toggle("active", active);
    if (active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  if (workspace) workspace.hidden = chat;
  if (leftStack) leftStack.hidden = !chat;
  if (rightStack) rightStack.hidden = !chat;
  if (!chat) document.getElementById("ask-answer").hidden = true;
  canvasContent?.classList.toggle("has-workspace-view", !chat);

  if (!chat) {
    const copy = VIEW_COPY[view] || VIEW_COPY.home;
    document.getElementById("workspace-view-title").textContent = copy[0];
    document.getElementById("workspace-view-summary").textContent = copy[1];
    renderViewContent(view);
    if (focus) workspace?.focus({ preventScroll: true });
  } else if (focus) {
    document.getElementById("ask-input")?.focus({ preventScroll: true });
  }
}

function wireNav() {
  document.querySelectorAll(".nav-link").forEach((link) => {
    link.addEventListener("click", (event) => {
      event.preventDefault();
      showView(link.dataset.view);
      closePopovers();
    });
  });
  document.getElementById("workspace-chat-button")?.addEventListener("click", () => showView("chat"));

  document.getElementById("workspace-view-content")?.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-action]");
    if (!button) return;
    switch (button.dataset.action) {
      case "prompt": {
        const input = document.getElementById("ask-input");
        input.value = button.dataset.prompt;
        input.dispatchEvent(new Event("input", { bubbles: true }));
        showView("chat");
        input.focus();
        showToast("Prompt added. Attach the required image file, then submit it.", "info");
        break;
      }
      case "check-health":
        await checkBackendHealth();
        break;
      case "download-report":
        buildReportDownload();
        break;
      case "history-prompt": {
        const input = document.getElementById("ask-input");
        input.value = button.dataset.prompt;
        input.dispatchEvent(new Event("input", { bubbles: true }));
        showView("chat");
        input.focus();
        showToast("Saved question added. Attach an image before submitting.", "info");
        break;
      }
      case "clear-history":
        if (window.confirm("Clear saved questions from this browser?")) {
          appState.history = [];
          window.localStorage.removeItem(HISTORY_KEY);
          updateWorkspaceSummary();
          showView(appState.currentView === "chat" ? "history" : appState.currentView, { focus: false });
          showToast("Saved history cleared.", "success");
        }
        break;
      default:
        break;
    }
  });
}

function wirePreviewControl() {
  const select = document.getElementById("preview-mode");
  const image = document.querySelector(".sat-preview img");
  const status = document.getElementById("preview-mode-status");
  const modes = {
    original: ["none", "Showing the original artwork."],
    grayscale: ["grayscale(1)", "Showing a grayscale preview of the artwork."],
    contrast: ["contrast(1.28) saturate(0.8)", "Showing a higher-contrast preview of the artwork."],
  };
  select?.addEventListener("change", () => {
    const [filter, message] = modes[select.value] || modes.original;
    if (image) image.style.filter = filter;
    if (status) status.textContent = message;
  });
}

function applyPreferences() {
  document.body.classList.toggle("reduce-motion", Boolean(appState.preferences.reduceMotion));
  const modalityA = document.getElementById("modality-a");
  const modalityB = document.getElementById("modality-b");
  if (modalityA) modalityA.value = appState.preferences.defaultModality;
  if (modalityB) modalityB.value = appState.preferences.defaultModality;
}

function wireGlobalActions() {
  document.addEventListener("click", (event) => {
    const action = event.target.closest("[data-action]");
    if (!action || action.closest("#workspace-view-content")) return;
    if (action.dataset.action === "check-health") checkBackendHealth();
    if (action.dataset.action === "download-report") buildReportDownload();
  });
  document.getElementById("ask-input")?.addEventListener("keydown", (event) => {
    if (event.key === "Escape") document.getElementById("ask-answer").hidden = true;
  });
}

document.addEventListener("DOMContentLoaded", () => {
  applyPreferences();
  updateWorkspaceSummary();
  renderNotifications();
  wireAskForm();
  wireNav();
  wirePopovers();
  wirePreviewControl();
  wireGlobalActions();
  const initialView = window.location.hash.replace("#", "");
  if (initialView && initialView !== "chat" && VIEW_COPY[initialView]) {
    showView(initialView, { focus: false });
  }
  checkBackendHealth({ quiet: true });
});
