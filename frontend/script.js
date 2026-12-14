/* TerraVise workspace interactions. The FastAPI backend serves this file and /api/ask. */
window.VIGYAAN_API_BASE = window.location.origin;

const HISTORY_KEY = "terravise.analysis-history.v1";
const PREFERENCES_KEY = "terravise.preferences.v1";
const MAX_HISTORY_ITEMS = 50;
const MAX_NOTIFICATIONS = 8;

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

const appState = {
  history: Array.isArray(storedHistory)
    ? storedHistory.filter((item) => item && typeof item.query === "string")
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
  toastTimer: null,
};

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

function updateBackendStatus(online, detail = "") {
  appState.backendOnline = online;
  const statusText = document.getElementById("system-status-text");
  const statusPill = document.querySelector(".status-pill");
  const workspaceStatus = document.getElementById("workspace-backend-status");
  if (statusText) statusText.textContent = online ? "SYSTEM ONLINE" : "SERVICE OFFLINE";
  if (statusPill) {
    statusPill.classList.toggle("is-offline", !online);
    statusPill.classList.remove("is-checking");
    statusPill.title = detail || (online ? "FastAPI health check passed." : "FastAPI health check failed.");
  }
  if (workspaceStatus) workspaceStatus.textContent = online ? "Available" : "Unavailable";
}

async function checkBackendHealth({ quiet = false } = {}) {
  const statusText = document.getElementById("system-status-text");
  const statusPill = document.querySelector(".status-pill");
  if (statusText) statusText.textContent = "CHECKING SERVICE";
  statusPill?.classList.add("is-checking");
  statusPill?.classList.remove("is-offline");
  try {
    const response = await fetch(`${window.VIGYAAN_API_BASE}/api/health`, { method: "GET" });
    const payload = await response.json();
    if (!response.ok || payload.status !== "ok") throw new Error(payload.detail || "Health check failed.");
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
  appState.history = [item, ...appState.history].slice(0, MAX_HISTORY_ITEMS);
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
  toast.textContent = message;
  toast.dataset.kind = kind;
  toast.hidden = false;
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
    row.append(createElement("span", "notification-mark", item.kind === "error" ? "!" : "•"));
    const copy = createElement("div", "notification-copy");
    copy.append(createElement("p", "", item.message));
    copy.append(createElement("time", "", new Date(item.createdAt).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })));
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
    if (event.key === "Escape") closePopovers();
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
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
  recordNotification("Downloaded satquery_report.json.", "success");
  showToast("Report downloaded.", "success");
}

function wireAskForm() {
  const form = document.getElementById("ask-form");
  const input = document.getElementById("ask-input");
  const answerBox = document.getElementById("ask-answer");
  const answerQuestion = document.getElementById("ask-answer-question");
  const answerText = document.getElementById("ask-answer-text");
  const answerClose = document.getElementById("ask-answer-close");
  const imageInput = document.getElementById("ask-images");
  const fileSummary = document.getElementById("file-summary");
  const compatibilityStatus = document.getElementById("compatibility-status");
  const modalityControls = document.getElementById("modality-controls");
  const modalityA = document.getElementById("modality-a");
  const modalityB = document.getElementById("modality-b");
  const confidenceSection = document.getElementById("ask-confidence-section");
  const confidenceText = document.getElementById("ask-confidence-text");
  const evidenceSection = document.getElementById("ask-evidence-section");
  const evidenceImage = document.getElementById("ask-answer-evidence");
  const evidenceEmpty = document.getElementById("ask-evidence-empty");
  const traceWrap = document.getElementById("ask-answer-trace-wrap");
  const traceText = document.getElementById("ask-answer-trace");
  const reportDownload = document.getElementById("ask-report-download");
  if (!form || !input) return;

  function showAnswer(question, text) {
    if (!answerBox) return;
    answerQuestion.textContent = question;
    answerText.textContent = text;
    confidenceSection.hidden = true;
    evidenceSection.hidden = true;
    evidenceImage.hidden = true;
    evidenceImage.removeAttribute("src");
    evidenceEmpty.hidden = true;
    traceWrap.hidden = true;
    reportDownload.hidden = true;
    answerBox.hidden = false;
  }

  function updateImageCompatibility() {
    const count = imageInput?.files.length || 0;
    const usedCount = Math.min(count, 2);
    const selectedModalities = [modalityA?.value || "Optical", modalityB?.value || "Optical"];

    if (fileSummary) {
      fileSummary.textContent = count === 0
        ? "Upload 1 image, or 2 for change/fusion"
        : `${usedCount} image${usedCount === 1 ? "" : "s"} selected${count > 2 ? " (first two will be used)" : ""}`;
    }
    if (modalityControls) modalityControls.hidden = count < 2;
    if (!compatibilityStatus) return;

    if (count === 0) {
      compatibilityStatus.textContent = "Select an image to see compatible analyses.";
    } else if (count === 1) {
      compatibilityStatus.textContent = `1 ${selectedModalities[0]} image selected — ready for VQA, Captioning, or Grounding.`;
    } else if (selectedModalities.slice(0, 2).includes("Optical") && selectedModalities.slice(0, 2).includes("SAR")) {
      compatibilityStatus.textContent = "2 images (Optical + SAR) — ready for Sensor Fusion.";
    } else {
      compatibilityStatus.textContent = "2 images selected — ready for Change Detection. Choose Optical + SAR for Sensor Fusion.";
    }
    if (count > 2) compatibilityStatus.textContent += " The first two selected will be used.";
  }

  imageInput?.addEventListener("change", updateImageCompatibility);
  [modalityA, modalityB].forEach((select) => select?.addEventListener("change", updateImageCompatibility));
  updateImageCompatibility();

  answerClose?.addEventListener("click", () => {
    answerBox.hidden = true;
    input.focus();
  });
  reportDownload?.addEventListener("click", buildReportDownload);

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const query = input.value.trim();
    if (!query) {
      input.focus();
      showToast("Enter a question to start an analysis.", "warning");
      return;
    }

    showAnswer(query, "Analyzing image…");
    const submitButton = form.querySelector("button[type='submit']");
    submitButton.disabled = true;
    form.setAttribute("aria-busy", "true");

    try {
      const body = new FormData();
      body.append("query", query);
      if (imageInput?.files[0]) body.append("image1", imageInput.files[0]);
      if (imageInput?.files[1]) body.append("image2", imageInput.files[1]);
      body.append("modality1", modalityA?.value || appState.preferences.defaultModality);
      body.append("modality2", modalityB?.value || "Optical");

      const response = await fetch(`${window.VIGYAAN_API_BASE}/api/ask`, { method: "POST", body });
      const data = await response.json();
      if (!response.ok) {
        const message = data.error || "The analysis could not be completed. Check the image and try again.";
        showAnswer(query, message);
        saveHistory({ query, task: "request", answer: message, success: false, createdAt: new Date().toISOString() });
        recordNotification(message, "error");
        showToast("Analysis needs attention. See the result panel for details.", "error");
        return;
      }

      const answer = data.answer || "Analysis completed.";
      const confidenceDefinition = data.confidence_definition || "No confidence explanation was returned.";
      const trace = data.trace || {};
      showAnswer(query, answer);
      confidenceText.textContent = data.confidence !== null && data.confidence !== undefined
        ? `${Number(data.confidence).toFixed(3)} — ${confidenceDefinition}`
        : `Not reported — ${confidenceDefinition}`;
      confidenceSection.hidden = false;

      evidenceSection.hidden = false;
      if (data.evidence_image) {
        evidenceImage.src = data.evidence_image;
        evidenceImage.hidden = false;
        evidenceEmpty.hidden = true;
      } else {
        evidenceImage.hidden = true;
        evidenceEmpty.textContent = "No visual evidence was returned for this analysis.";
        evidenceEmpty.hidden = false;
      }
      traceText.textContent = JSON.stringify(trace, null, 2);
      traceWrap.hidden = false;
      traceWrap.open = Boolean(appState.preferences.showTraceByDefault);

      appState.report = {
        answer,
        confidence: data.confidence ?? null,
        confidence_definition: confidenceDefinition,
        execution_trace: trace,
      };
      reportDownload.hidden = false;

      saveHistory({
        query,
        task: trace.task_detected || "analysis",
        answer,
        success: true,
        confidence: data.confidence ?? null,
        modelUsed: trace.model_used || "Unknown",
        latencyMs: trace.latency_ms ?? null,
        createdAt: new Date().toISOString(),
      });
      recordNotification(`${taskLabel(trace.task_detected)} completed.`, "success");
      showToast("Analysis complete.", "success");
      input.value = "";
    } catch (error) {
      console.error("TerraVise request failed:", error);
      const message = "Couldn't reach the analysis service. Check that FastAPI is running, then retry.";
      showAnswer(query, message);
      saveHistory({ query, task: "connection", answer: message, success: false, createdAt: new Date().toISOString() });
      recordNotification("Could not reach the analysis service.", "error");
      showToast(message, "error");
    } finally {
      submitButton.disabled = false;
      form.removeAttribute("aria-busy");
    }
  });

  document.querySelectorAll("[data-prompt]").forEach((button) => {
    button.addEventListener("click", () => {
      input.value = button.dataset.prompt;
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
  section.append(createElement("h2", "", title));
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
  const section = appendViewSection(parent, "Analysis report", "A JSON report contains the answer, confidence definition, and execution trace from the most recent successful analysis in this page.");
  const download = createButton("Download satquery_report.json", "secondary-action", "download-report");
  download.disabled = !appState.report;
  section.append(download);
  if (!appState.report) appendParagraph(section, "Run an analysis in Chat to enable the report download.", "view-empty-state");
  else appendParagraph(section, `Latest answer: ${appState.report.answer}`, "view-report-summary");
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
  appendParagraph(section, "Saved history includes your question and a short answer summary. Uploaded image contents are not stored in browser history.", "privacy-note");

  const actions = createElement("div", "view-actions");
  const healthButton = createButton("Check backend connection", "secondary-action", "check-health");
  const clearButton = createButton("Clear saved history", "quiet-action", "clear-history");
  actions.append(healthButton, clearButton);
  section.append(actions);

  modalitySelect.addEventListener("change", () => {
    appState.preferences.defaultModality = modalitySelect.value;
    savePreferences();
    const modalityA = document.getElementById("modality-a");
    const modalityB = document.getElementById("modality-b");
    if (modalityA) modalityA.value = modalitySelect.value;
    if (modalityB) modalityB.value = modalitySelect.value;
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

function showView(view) {
  const chat = view === "chat";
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
    workspace?.focus({ preventScroll: true });
  } else {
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
          showView("history");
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
  checkBackendHealth({ quiet: true });
});
