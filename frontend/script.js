import { intent, reportSource, explain, manualAnswer } from "./findings.js";
import { inspect } from "./inspect.js";
import { quickReply, history as chatHistory, localChat } from "./dialogue.js";
import { chooseArea, mark, cellRegion } from "./focus.js";
import { scenes, modes, pages, measurements } from "./catalog.js";
import { read, write, reports } from "./storage.js?v=20261223-review";

const device = document.body.dataset.runtime === "device" ? await import("./device.js") : null;
const $ = (s) => document.querySelector(s);
const icon = (id) =>
  `<svg aria-hidden="true"><use href="assets/icons.svg#${id}"/></svg>`;
const esc = (value) =>
  String(value).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const btn = (act, glyph, label = "", title = label, cls = "") =>
  `<button type="button" class="${cls}" data-act="${act}" aria-label="${esc(title)}" title="${esc(title)}">${glyph ? icon(glyph) : ""}${label}</button>`;
const date = (t) =>
  new Date(t).toLocaleString(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  });
const profile = {
  name: "Explorer",
  history: true,
  reduced: false,
  ...read("prefs", {}),
};
let events = read("events", []),
  records = [],
  turns = [],
  scrollTurnId = null,
  health,
  view,
  current,
  attachments = [],
  mode = "auto",
  question = "",
  busy = false,
  loading = false,
  error = "",
  timer,
  request,
  comparePosition = 50,
  lastNavRect = null,
  navAnimations = [],
  optionRects = new WeakMap();
const content = $("#content"),
  dialog = $("#dialog"),
  mobile = matchMedia("(max-width: 820px)");
const reducedMotion = () =>
  profile.reduced || matchMedia("(prefers-reduced-motion: reduce)").matches;

function syncRailAccessibility() {
  const rail = $("#rail");
  const open = mobile.matches
    ? document.body.classList.contains("menu")
    : !document.body.classList.contains("collapsed");
  rail.inert = !open;
  if (open) rail.removeAttribute("aria-hidden");
  else rail.setAttribute("aria-hidden", "true");
  $("#collapse").setAttribute("aria-expanded", String(open));
  return open;
}
function setDrawer(open, restoreFocus = false) {
  const wasOpen = document.body.classList.contains("menu");
  open = open && mobile.matches;
  document.body.classList.toggle("menu", open);
  const rail = $("#rail");
  $("main").inert = open;
  $("#mobile-nav").inert = open;
  if (open) {
    rail.setAttribute("role", "dialog");
    rail.setAttribute("aria-modal", "true");
    rail.setAttribute("aria-label", "Navigation");
  } else {
    rail.removeAttribute("role");
    rail.removeAttribute("aria-modal");
    rail.setAttribute("aria-label", "Sidebar");
  }
  if (!open && wasOpen && (restoreFocus || rail.contains(document.activeElement))) $("#collapse").focus();
  syncRailAccessibility();
  if (open && !wasOpen) {
    positionNavIndicator({ animate: false });
    $("#drawer-close")?.focus({ preventScroll: true });
    // During a visibility transition, the browser can initially refuse focus.
    const focusDrawer = () => {
      if (document.body.classList.contains("menu") && !rail.contains(document.activeElement))
        $("#drawer-close")?.focus({ preventScroll: true });
    };
    requestAnimationFrame(focusDrawer);
    setTimeout(focusDrawer, 320);
  }
}

function toast(message) {
  clearTimeout(timer);
  $("#toast").textContent = message;
  timer = setTimeout(() => ($("#toast").textContent = ""), 3500);
}
function persist(k, v) {
  if (!write(k, v))
    toast("Local storage unavailable. Changes apply to this tab only.");
}
function notify(message, id) {
  events.unshift({ message, id, time: Date.now(), read: false });
  events.length = Math.min(30, events.length);
  persist("events", events);
  badge();
}
function badge() {
  const count = events.filter((e) => !e.read).length;
  $("#bell").classList.toggle("unread", !!count);
  $("#bell").setAttribute("aria-label", `Notifications, ${count} unread`);
}
function modal(title, html, cls = "") {
  setDrawer(false);
  dialog.className = cls;
  dialog.innerHTML = `<div class="row"><h2>${esc(title)}</h2>${btn("close", "x", "", "Close")}</div>${html}`;
  dialog.setAttribute("aria-label", title);
  if (!dialog.open) dialog.showModal();
}
function measureNavTarget() {
  const rail = $("#rail");
  const active = rail?.querySelector(
    'nav a[aria-current="page"], .foot a[aria-current="page"]',
  );
  if (!rail || !active) return null;
  const railRect = rail.getBoundingClientRect();
  const linkRect = active.getBoundingClientRect();
  if (!railRect.width || !linkRect.width || !linkRect.height) return null;
  return {
    x: Math.round((linkRect.left - railRect.left + rail.scrollLeft) * 100) / 100,
    y: Math.round((linkRect.top - railRect.top + rail.scrollTop) * 100) / 100,
    w: Math.round(linkRect.width * 100) / 100,
    h: Math.round(linkRect.height * 100) / 100,
  };
}
function applyNavRect(indicator, rect) {
  indicator.style.width = rect.w + "px";
  indicator.style.height = rect.h + "px";
  indicator.style.transform = `translate3d(${rect.x}px, ${rect.y}px, 0)`;
}
function stopNavAnimations() {
  navAnimations.forEach((a) => a.cancel());
  navAnimations = [];
}
function positionNavIndicator({ animate = false } = {}) {
  const rail = $("#rail");
  const indicator = rail?.querySelector(".nav-liquid-indicator");
  const capsule = indicator?.querySelector(".nav-liquid-capsule");
  const gooLayer = rail?.querySelector(".nav-liquid-goo-layer");
  const originDroplet = gooLayer?.querySelector(".nav-liquid-origin");
  const targetDroplet = gooLayer?.querySelector(".nav-liquid-target");
  if (!indicator || !capsule) return;
  stopNavAnimations();
  const target = measureNavTarget();
  if (!target) {
    indicator.style.opacity = "0";
    if (gooLayer) gooLayer.style.opacity = "0";
    return;
  }
  indicator.style.opacity = "1";
  applyNavRect(indicator, target);
  if (gooLayer) gooLayer.style.opacity = "0";

  const deltaY = lastNavRect ? target.y - lastNavRect.y : 0;
  const deltaX = lastNavRect ? target.x - lastNavRect.x : 0;
  const shouldAnimate =
    animate &&
    !reducedMotion() &&
    lastNavRect &&
    (Math.abs(deltaY) > 0.5 ||
      Math.abs(deltaX) > 0.5 ||
      Math.abs(target.h - lastNavRect.h) > 0.5);
  if (!shouldAnimate || typeof indicator.animate !== "function") {
    lastNavRect = target;
    return;
  }

  const jumpSteps = Math.abs(deltaY) / Math.max(target.h, 1);
  const duration = Math.round(Math.min(520, Math.max(440, 425 + jumpSteps * 18)));
  const dir = deltaY >= 0 ? 1 : -1;
  const stretchY = Math.min(1.24, 1.12 + jumpSteps * 0.025);
  const taperX = Math.max(0.95, 0.975 - jumpSteps * 0.005);
  const overshootY = dir * Math.min(5, Math.max(3, 2.8 + jumpSteps * 0.45));
  const reboundY = -dir * Math.min(1.4, Math.max(0.5, 0.4 + jumpSteps * 0.18));

  const startTransform = `translate3d(${lastNavRect.x}px, ${lastNavRect.y}px, 0)`;
  const overTransform = `translate3d(${target.x}px, ${target.y + overshootY}px, 0)`;
  const reboundTransform = `translate3d(${target.x}px, ${target.y + reboundY}px, 0)`;
  const endTransform = `translate3d(${target.x}px, ${target.y}px, 0)`;

  const glideAnim = indicator.animate(
    [
      {
        transform: startTransform,
        width: lastNavRect.w + "px",
        height: lastNavRect.h + "px",
        offset: 0,
        easing: "cubic-bezier(0.22, 1, 0.36, 1)",
      },
      {
        transform: overTransform,
        width: target.w + "px",
        height: target.h + "px",
        offset: 0.58,
        easing: "cubic-bezier(0.28, 1.15, 0.58, 1)",
      },
      {
        transform: reboundTransform,
        offset: 0.82,
        easing: "cubic-bezier(0.25, 1, 0.5, 1)",
      },
      {
        transform: endTransform,
        width: target.w + "px",
        height: target.h + "px",
        offset: 1,
      },
    ],
    { duration, fill: "none" },
  );

  const restShadow =
    "inset 0 1px 1px rgba(188, 222, 255, 0.14), inset 1px 0 1px rgba(165, 208, 255, 0.07), inset -1px 0 1px rgba(145, 195, 248, 0.05), inset 0 -1px 1.5px rgba(135, 190, 245, 0.08), inset 0 6px 14px -8px rgba(190, 225, 255, 0.12), inset 0 -8px 16px -8px rgba(0, 0, 0, 0.54), inset 0 0 20px rgba(120, 182, 240, 0.05), 0 10px 26px -6px rgba(0, 0, 0, 0.68), 0 2px 8px -2px rgba(0, 0, 0, 0.42)";
  const pulseShadow =
    "inset 0 1px 1.5px rgba(202, 232, 255, 0.24), inset 1px 0 1.5px rgba(175, 215, 255, 0.14), inset -1px 0 1.5px rgba(155, 202, 250, 0.1), inset 0 -1px 2px rgba(145, 200, 252, 0.16), inset 0 8px 18px -6px rgba(200, 232, 255, 0.18), inset 0 -8px 18px -8px rgba(0, 0, 0, 0.5), inset 0 0 24px rgba(132, 192, 248, 0.11), 0 12px 28px -6px rgba(0, 0, 0, 0.72), 0 3px 10px -2px rgba(0, 0, 0, 0.46)";

  const blobAnim = capsule.animate(
    [
      {
        transform: "scale3d(1, 1, 1)",
        boxShadow: restShadow,
        offset: 0,
        easing: "cubic-bezier(0.22, 1, 0.36, 1)",
      },
      {
        transform: `scale3d(${taperX}, ${stretchY}, 1)`,
        boxShadow: pulseShadow,
        offset: 0.34,
        easing: "cubic-bezier(0.32, 0.94, 0.6, 1)",
      },
      {
        transform: "scale3d(1.03, 0.94, 1)",
        boxShadow: pulseShadow,
        offset: 0.64,
        easing: "cubic-bezier(0.25, 1.15, 0.5, 1)",
      },
      {
        transform: "scale3d(0.99, 1.02, 1)",
        boxShadow: restShadow,
        offset: 0.84,
        easing: "cubic-bezier(0.25, 1, 0.5, 1)",
      },
      {
        transform: "scale3d(1, 1, 1)",
        boxShadow: restShadow,
        offset: 1,
      },
    ],
    { duration, fill: "none" },
  );

  navAnimations.push(glideAnim, blobAnim);

  if (gooLayer && originDroplet && targetDroplet) {
    gooLayer.style.height = Math.max(rail.scrollHeight, rail.clientHeight) + "px";
    applyNavRect(originDroplet, lastNavRect);
    applyNavRect(targetDroplet, target);
    const pullY = lastNavRect.y + deltaY * 0.22;
    const pullTransform = `translate3d(${lastNavRect.x + deltaX * 0.22}px, ${pullY}px, 0)`;
    const bridgeOut = `translate3d(${lastNavRect.x + deltaX * 0.32}px, ${lastNavRect.y + deltaY * 0.32}px, 0)`;
    const bridgePeak = jumpSteps > 1.5 ? 0.28 : 0.22;

    navAnimations.push(
      gooLayer.animate(
        [
          { opacity: 0, offset: 0 },
          { opacity: 0.32, offset: 0.14 },
          { opacity: 0.24, offset: 0.64 },
          { opacity: 0, offset: 1 },
        ],
        { duration, fill: "none", easing: "ease-out" },
      ),
      originDroplet.animate(
        [
          {
            transform: `${startTransform} scale3d(0.98, 0.98, 1)`,
            opacity: 0.95,
            offset: 0,
            easing: "cubic-bezier(0.22, 1, 0.36, 1)",
          },
          {
            transform: `${pullTransform} scale3d(0.84, 0.96, 1)`,
            opacity: 0.92,
            offset: bridgePeak,
            easing: "cubic-bezier(0.4, 0, 0.2, 1)",
          },
          {
            transform: `${endTransform} scale3d(0.55, 0.62, 1)`,
            opacity: 0.45,
            offset: 0.72,
          },
          {
            transform: `${endTransform} scale3d(0.4, 0.4, 1)`,
            opacity: 0,
            offset: 1,
          },
        ],
        { duration, fill: "none" },
      ),
      targetDroplet.animate(
        [
          {
            transform: `${bridgeOut} scale3d(0.82, ${Math.min(1.18, 1.04 + jumpSteps * 0.025)}, 1)`,
            width: target.w + "px",
            height: target.h + "px",
            offset: 0,
            easing: "cubic-bezier(0.22, 1, 0.36, 1)",
          },
          {
            transform: `${overTransform} scale3d(${taperX}, ${Math.min(1.22, stretchY)}, 1)`,
            offset: 0.56,
            easing: "cubic-bezier(0.28, 1.15, 0.58, 1)",
          },
          {
            transform: `${endTransform} scale3d(1, 1, 1)`,
            offset: 1,
          },
        ],
        { duration, fill: "none" },
      ),
    );
  }

  const activeIcon = rail.querySelector(
    'nav a[aria-current="page"] svg, .foot a[aria-current="page"] svg',
  );
  if (activeIcon) {
    navAnimations.push(
      activeIcon.animate(
        [
          { transform: "scale(0.96)", offset: 0 },
          { transform: "scale(1.03)", offset: 0.45 },
          { transform: "scale(1)", offset: 1 },
        ],
        {
          duration: 280,
          delay: 90,
          easing: "cubic-bezier(0.22, 1.25, 0.36, 1)",
          fill: "none",
        },
      ),
    );
  }
  lastNavRect = target;
}
function nav(animate = false) {
  const rail = $("#rail");
  const existingPill = rail.querySelector(".nav-liquid-indicator");
  if (existingPill && existingPill.style.opacity !== "0") {
    const railRect = rail.getBoundingClientRect();
    const pillRect = existingPill.getBoundingClientRect();
    if (railRect.width && pillRect.width && pillRect.height) {
      lastNavRect = {
        x:
          Math.round((pillRect.left - railRect.left + rail.scrollLeft) * 100) /
          100,
        y:
          Math.round((pillRect.top - railRect.top + rail.scrollTop) * 100) /
          100,
        w: Math.round(pillRect.width * 100) / 100,
        h: Math.round(pillRect.height * 100) / 100,
      };
    }
  }
  stopNavAnimations();
  const link = (key) =>
    `<a href="#${key}" ${key === view ? 'aria-current="page"' : ""}>${icon(pages[key][1])}<span>${pages[key][0]}</span></a>`;
  const name = esc(profile.name);
  rail.innerHTML =
    `<div class="nav-liquid-goo-layer" aria-hidden="true"><div class="nav-liquid-droplet nav-liquid-origin"></div><div class="nav-liquid-droplet nav-liquid-target"></div></div>
 <div class="nav-liquid-indicator" aria-hidden="true"><div class="nav-liquid-capsule"></div></div>
 <a href="#analysis" class="brand" aria-label="TerraVise"><img src="assets/mark.svg" alt=""><img class="brand-wordmark" src="assets/wordmark.svg" alt="TerraVise"></a>
 <button class="drawer-close" id="drawer-close" aria-label="Close menu">${icon("x")}</button>
 <button class="new" data-act="new">${icon("plus")}New analysis<kbd>⌘ K</kbd></button>
 <nav aria-label="Workspace navigation"><small>Workspace</small>${["analysis", "library", "compare", "analytics"].map(link).join("")}
 <small>Personal</small>${link("history")}${link("saved")}</nav>
 <div class="foot">${link("guide")}${link("settings")}
 <button class="profile" data-act="profile"><b class="avatar">${esc(Array.from(profile.name)[0].toUpperCase())}</b><span>${name}<em>Local profile</em></span>${icon("chevrons-up-down")}</button></div>`;
  $("#mobile-nav").innerHTML = [
    ["analysis", "Analyze"], ["library", "Library"], ["compare", "Compare"],
    ["history", "History"],
  ].map(([key, label]) =>
    `<a href="#${key}" ${key === view ? 'aria-current="page"' : ""}>${icon(pages[key][1])}<span>${label}</span></a>`
  ).join("");
  $("#drawer-close").onclick = () => setDrawer(false, true);
  $("#page").textContent = pages[view][0];
  document.title = pages[view][0] + " · TerraVise";
  document.body.classList.toggle("reduced", profile.reduced);
  positionNavIndicator({ animate });
}
function go(key) {
  dialog.close();
  if (location.hash === "#" + key) render();
  else location.hash = key;
}
function render() {
  const key = location.hash.slice(1);
  const changed = view !== undefined;
  view = Object.hasOwn(pages, key) ? key : "analysis";
  document.body.dataset.view = view;
  setDrawer(false);
  dialog.close();
  nav(changed);
  window.scrollTo(0, 0);
  draw();
}
function draw() {
  if (view === "analysis") {
    content.className = turns.length ? "wrap chat-view" : "home";
    content.innerHTML = turns.length ? chatThread() : home();
    const nextThread = $("#chat-thread");
    if (nextThread) {
      if (scrollTurnId != null) {
        const added = nextThread.querySelector(
          `[data-turn-id="${scrollTurnId}"]`,
        );
        scrollTurnId = null;
        if (added) {
          requestAnimationFrame(() => {
            if (added.isConnected) added.scrollIntoView({
              behavior: reducedMotion() ? "auto" : "smooth",
              block: "start",
            });
          });
        }
      }
    }
    const input = $("#question");
    if (input) {
      input.value = question;
      resize(input);
    }
    return;
  }
  content.className = "wrap";
  const body = {
    library,
    compare,
    settings,
    history: list,
    saved: list,
    analytics,
    guide,
  }[view]();
  content.innerHTML = `<h1>${pages[view][0]}</h1>${body}`;
  if (view === "library") tiffCards();
  if (view === "settings" && device) showModelStorage();
  const guideList = content.querySelector(".mode-list");
  if (guideList) {
    optionRects.delete(guideList);
    positionOptionIndicator(guideList, { animate: false });
  }
}
function card(s) {
  const i = scenes.indexOf(s);
  return `<button class="scene" data-act="sample:${i}" title="Load ${s.title}"><img alt="" loading="lazy" decoding="async" ${s.urls[0].endsWith(".tif") ? `data-tif="${i}"` : `src="${s.urls[0]}"`}>
 <span class="jump">${icon("arrow-up-right")}</span><strong>${s.title}</strong><span class="meta">${s.source} · ${s.date}</span></button>`;
}
function home() {
  return `<div class="hero"><div class="eyebrow">${icon("satellite")} ${device ? "On-device analysis" : "Earth observation"}</div>
 <h1>What would you like to explore?</h1>
 ${composer()}</div>
 <section class="examples"><div class="row"><h2>Try a sample</h2><a href="#library">View library ${icon("arrow-right")}</a></div>
 <div class="cards">${scenes.slice(0, 3).map(card).join("")}</div>
 <p class="credit">Imagery courtesy of NASA GIBS${device ? " and EuroSAT" : ""}</p></section>`;
}
function disabled(task) {
  if (task === "chat") return "";
  if (task==="scene" && health?.capabilities?.scene===false) return "Needs image model dependencies";
  if (task === "optical_sar" && health?.fusion_checkpoint === false)
    return "Needs fusion checkpoint";
  if (
    task !== "auto" &&
    !measurements.includes(task) &&
    health?.ai_dependencies === false
  )
    return "Needs AI dependencies";
  return "";
}
function attachmentRow(editable = true, items = attachments, turnId = null) {
  return `<div class="attachments">${items
    .map(
      (a, i) => `<div class="tile">
  <button type="button" data-act="${turnId != null ? `zoom:${turnId}:${i}` : `zoom:${i}`}" title="Inspect ${esc(a.name)}"><img src="${a.src}" alt="${esc(a.name)}">${mark(a.region)}</button>
  <div><strong>${items.length === 2 ? (i === 0 ? "A · " : "B · ") : ""}${esc(a.name)}</strong><em>${a.width} × ${a.height}</em>
  ${editable ? `<select data-mod="${i}" aria-label="Sensor for image ${i + 1}" ${busy || loading ? "disabled" : ""}><option>Optical</option><option ${a.modality === "SAR" ? "selected" : ""}>SAR</option></select>` : esc(a.modality)}</div>
  ${editable && !busy && !loading ? btn("remove:" + i, "x", "", "Remove " + a.name) : ""}</div>`,
    )
    .join("")}</div>`;
}
function quickTools(){
  if (loading || busy || !attachments.length || attachments.some(a => a.modality !== "Optical")) return "";
  if (attachments.length === 2) return `<div class="quick" aria-label="Compare images">
    ${btn("quick:aligned","scan-line","Align & compare")}
    ${btn("quick:difference", "columns-2", "Pixel difference")}
    ${btn("quick:green_change", "leaf", "Green cover change")}</div>`;
  const a=attachments[0]
  return `<div class="quick" aria-label="Image tools">
    ${btn("focus","focus",a.region?"Edit focus":"Focus area")}
    ${a.region?btn("unfocus","x","Full image"):""}
    ${disabled("scene")?"":btn("quick:scene","layers-2","Scene matches")}
    ${btn("quick:green","leaf","Green cover")}
    ${btn("quick:statistics","chart-no-axes-column","Statistics")}
    ${btn("quick:manual_count","map-pin","Count by hand")}
    </div>`
}
function isChat() {
  if (mode !== "auto") return mode === "chat";
  if (!attachments.length) return true;
  if (intent(question) && (reportSource(turns,attachments) || turns.at(-1)?.data.trace.task_detected==="chat")) return true;
  return !!quickReply(question,turns.at(-1)?.data.answer) &&
    !/this (image|scene|photo)|what is visible|what can you see/i.test(question);
}
const hasComposerInput = () => Boolean(question.trim() || attachments.length);
function syncSubmitState() {
  const submit = $(".tools .submit");
  if (submit) submit.classList.toggle("ready", hasComposerInput());
}
function composer() {
  const [name, glyph, desc, count] = modes[mode];
  const fixed =
    measurements.includes(mode) ||
    ["change_detection", "captioning", "optical_sar","scene"].includes(mode);
  return `<div class="composer glass">
 ${attachmentRow()}
 ${mode === "chat" && attachments.length ? "<em>Chat uses previous text only. Your images stay attached for later.</em>" : quickTools()}
 ${loading ? '<p role="status">Preparing previews…</p>' : ""}
 <textarea id="question" rows="1" maxlength="2000" aria-label="${fixed ? "Optional report title" : "Analysis question"}" placeholder="${fixed ? "Optional report title…" : mode === "chat" ? "Write a message…" : mode === "auto" ? !attachments.length ? "Ask anything or add a satellite image…" : device ? "Try “Classify this scene” or “Map green cover”…" : "Ask a specific question or request a measurement…" : desc + "…"}" ${busy ? "disabled" : ""}></textarea>
 <div class="tools">
 ${attachments.length < 2 ? btn("add", "paperclip", attachments.length ? "Add another" : "Add image", device ? "Attach PNG or JPEG" : "Attach PNG, JPEG or GeoTIFF", "attach") : ""}
 <button class="mode" data-act="mode">${icon(glyph)}${name}${icon("chevron-down")}</button>
 ${busy ? btn("cancel", "x", "Stop") : btn("submit", "arrow-up", "", "Run analysis", "submit" + (hasComposerInput() ? " ready" : ""))}</div></div>
 ${busy ? `<p id="progress" class="notice" role="status">${isChat() ? "Writing a reply…" : "Analyzing imagery…" + (device ? "" : " First model load can take a few minutes.")}</p>` : ""}
 ${!busy && !error && isChat() && !attachments.length && device && !turns.length ? '<p class="local-note">Chat runs on this device. Open-ended replies use a 397 MB model, saved when storage allows.</p>' : ""}
 ${error ? `<p class="notice warn" role="alert">${esc(error)}</p>` : disabled(mode) ? `<p class="notice">${disabled(mode)}. <a href="#guide">View setup</a></p>` : count ? `<p class="notice">${count === 2 ? (["composite", "optical_sar"].includes(mode) ? "One optical and one SAR image" : mode==="aligned"?"Two equal-sized optical images":"Two aligned images · Before, then after") : "One image"} · ${desc}${fixed ? " · Text sets the report title" : ""}</p>` : ""}`;
}
function library() {
  return `<p>Load a scene into Analysis or open a pair in Compare.</p>
 ${["Earth observation", "Change over time", "Optical + SAR"]
   .map(
     (label, i) =>
       `<section><h2>${label}</h2><div class="cards">${scenes
         .filter(
           (s) =>
             s.task === ["", "difference", "composite"][i] ||
             (!i && s.urls.length === 1),
         )
         .map(card)
         .join("")}</div></section>`,
   )
   .join("")}
 <p>Terra MODIS imagery courtesy of <a href="assets/scenes/NASA-GIBS.txt">NASA GIBS</a>. Paired samples from the TerraVise collection.</p>`;
}
function compare() {
  const [a, b] = attachments;
  const mixed = b && a.modality !== b.modality;
  return `<p>Slide between the original views. For small shifts, Align &amp; compare measures differences only where the images overlap. Use matching scales and orientations.</p>
 <div class="glass panel">${attachmentRow()}
 <div class="actions">${b ? btn("swap", "arrow-left-right", "Swap images") : btn("add", "paperclip", "Add images")}
 ${b && !mixed && a.modality==="Optical"?btn("quick:aligned","scan-line","Align & compare"):""}
 ${mixed ? btn("use:composite", "radar", "Radar composite") : b ? btn("use:difference", "layers-2", "Map differences") : ""}
 ${a ? btn("back", "arrow-right", "Analyze") : ""}</div>
 ${loading ? "Preparing previews…" : ""}
 ${
   b
     ? `<div class="split" style="--pos:${comparePosition}%">
 <img src="${a.src}" alt="First image"><img src="${b.src}" alt="Second image">
 <span class="split-label left">A</span><span class="split-label right">B</span><div class="divider">${icon("move-horizontal")}</div>
 <input type="range" value="${comparePosition}" aria-label="Reveal first image"></div>`
     : ""
 }
 </div><section><h2>Try a comparison</h2><div class="cards">${scenes
   .filter((s) => s.task === "difference")
   .map(card)
   .join("")}</div></section>`;
}
function buildReportPayload(data, query, inputs) {
  return {
    ...data,
    query,
    inputs: inputs.map(({ src, ...meta }) => meta),
  };
}
function normalizeTurn(r, live = false) {
  const timestamp = r.timestamp ?? r.id;
  return {
    ...r,
    chatId: r.chatId ?? r.id,
    timestamp,
    live,
  };
}
function chatThread() {
  return `<div class="chat-header row">
  <div class="chat-title"><h1>Analysis chat</h1><em>${turns.length} ${turns.length === 1 ? "turn" : "turns"}</em></div>${btn("new", "plus", "New analysis")}
 </div>
 <div id="chat-thread" class="chat-thread" role="log">
  ${turns.map((r) => report(r)).join("")}
 </div>
 <div class="chat-composer">${composer()}</div>`;
}
function rankedEvidence({ id, data }) {
  const { rankings, regions } = data;
  if (!rankings?.length) return "";
  const scoreName = data.ranking_label || "Cosine similarity";
  const local = regions?.length ? `<details>
    <summary>Explore ${regions.length} local matches</summary>
    <div class="region-grid">${regions.map((cell, i) =>
      `<button type="button" data-act="cell:${id}:${i}">
       <em>${esc(cell.position)}</em><strong>${esc(cell.label)}</strong>
       <span>${Number(cell.score).toFixed(3)}</span></button>`).join("")}
    </div>
    <p>Select a square to inspect that area. Neighboring crops overlap for context.</p>
    </details>` : "";
  return `<section class="candidates">
    <div class="row"><strong>Closest matches</strong><em>${esc(scoreName)}</em></div>
    ${rankings.map(({label,score}) => `<div class="rank"><span>${esc(label)}</span>
      <meter aria-label="${esc(label)}" value="${Number(score)}" min="${score < 0 ? -1 : 0}" max="1"></meter>
      <b>${Number(score).toFixed(3)}</b></div>`).join("")}
    ${local}</section>`;
}
function methodName(trace) {
  if (trace.context_model) return trace.context_model.startsWith("tanganke/") ? "BLIP + RESISC45" : "BLIP + RemoteCLIP";
  if (trace.model_used?.startsWith("tanganke/")) return "CLIP · RESISC45";
  if (trace.model_used?.startsWith("MVRL/remote-clip")) return "RemoteCLIP";
  return trace.model_used || "No inference";
}
function chatText(value) {
  // Escape user/model text before adding a small set of safe inline styles.
  return esc(value).replace(/\*\*([^*\n]+)\*\*/g, "<b>$1</b>")
    .replace(/`([^`\n]+)`/g, "<code>$1</code>");
}
function chatTurn(r,saveBtn) {
  const local=r.data.trace.model_used?.includes("Qwen3");
  const source=r.data.trace.source_report_id;
  const link=source && turns.some(t=>t.id===source) ? btn("source:"+source,"arrow-up","View source report") : "";
  return `<section class="chat-turn result conversation" data-turn-id="${r.id}">
    <div class="request"><p>${esc(r.question)}</p></div>
    <article><div class="row"><strong>${icon("orbit")} TerraVise</strong>${saveBtn}</div>
      <p class="answer">${chatText(r.data.answer)}</p>
      <em>${local ? "Qwen3 · Check important facts" : source ? "Report details" : "TerraVise guide"} · ${date(r.timestamp ?? r.id)}</em>
      <div class="actions">${link}${btn("copy:"+r.id,"copy","Copy answer")}${btn("export:"+r.id,"download","Download report")}${btn("edit:"+r.id,"square-pen","Reuse question")}</div>
    </article></section>`;
}
function report(r) {
  const {
    trace,
    metrics,
    answer,
    confidence,
    confidence_definition: definition,
    evidence_image: src,
  } = r.data;
  const task = trace.task_detected;
  const ts = r.timestamp ?? r.id;
  const saveBtn = btn(
    "save:" + r.id,
    "bookmark",
    r.saved ? "Saved" : "Save",
    "Toggle saved report",
    r.saved ? "selected" : "",
  );
  if (task === "chat") return chatTurn(r,saveBtn);
  return `<section class="chat-turn result" data-turn-id="${r.id}">
 <div class="row"><div class="turn-heading"><h2>${modes[task][0]}</h2><time datetime="${new Date(ts).toISOString()}">${date(ts)}</time></div>${saveBtn}</div>
 <div class="request">${attachmentRow(false, r.inputs, r.id)}<p>${esc(r.question)}</p></div>
 <article class="glass panel">
 <div class="row"><h2>${r.data.answer_status==="uncertain"?"Inconclusive":"Findings"}</h2><em class="method">${esc(methodName(trace))}</em></div>
 ${trace.region?`<em>Focus · ${trace.region.source_xyxy[2]-trace.region.source_xyxy[0]} × ${trace.region.source_xyxy[3]-trace.region.source_xyxy[1]} px · origin (${trace.region.source_xyxy.slice(0,2).join(", ")})</em>`:""}
 <p class="answer">${esc(answer)}</p>
 ${rankedEvidence(r)}
 ${
   metrics
     ? `<div class="metrics">${Object.entries(metrics)
         .map(([k, v]) => `<div><em>${esc(k)}</em>${esc(v)}</div>`)
         .join("")}</div>`
     : ""
 }
 ${src ? `<button type="button" class="evidence" data-act="evidence:${r.id}" aria-label="Inspect evidence"><img alt="Analysis evidence" src="${src}">${icon("maximize-2")}</button>` : ""}
 ${src && task!=="optical_sar"?`<div class="review-tools">
 ${btn("evidence:"+r.id,"scan-eye","Inspect & count")}
 ${btn("explain:"+r.id,"book-open","Explain result")}
 ${r.data.review?`<em>Manual count · ${r.data.review.count}</em>`:""}
 </div>`:""}
 <p>${confidence != null && src ? `<strong>Model score · ${confidence.toFixed(3)}</strong> &nbsp;` : ""}${esc(definition)}</p>
 ${trace.warnings.map((w) => `<p class="warn">${esc(w)}</p>`).join("")}
 <details ${profile.trace ? "open" : ""}><summary>Execution trace · ${(trace.latency_ms / 1000).toFixed(2)} s</summary>
 <pre>${esc(JSON.stringify(trace, null, 2))}</pre></details>
 <div class="actions">${btn("copy:" + r.id, "copy", "Copy answer")}${btn("export:" + r.id, "download", "Download report")}${src ? btn("png:" + r.id, "image", "Evidence") : ""}${btn("edit:" + r.id, "square-pen", "Reuse question")}</div>
 </article></section>`;
}
function historyEntries() {
  if (view === "saved") {
    return records
      .filter((r) => r.saved)
      .map((r) => ({ primary: r, group: [r] }));
  }
  const map = new Map();
  for (const r of records) {
    const key = r.chatId ?? r.id;
    if (!map.has(key)) map.set(key, []);
    map.get(key).push(r);
  }
  return Array.from(map.values()).map((items) => {
    const group = [...items].sort((a, b) => a.id - b.id);
    return { primary: group[group.length - 1], group };
  });
}
function list() {
  const saved = view === "saved";
  const rows = historyEntries();
  return `<p>${saved ? "Bookmarked reports in this browser." : "Reports stored on this device. Original files are not retained."}</p>
 ${
   rows.length
     ? `<input id="search" type="search" placeholder="Search questions, filenames and findings" aria-label="Search reports">
 <div id="rows">${rows
   .map(({ primary: r, group }) => {
     const lead = group[0];
     const chatId = r.chatId ?? r.id;
     const turnLabel = group.length > 1 ? `${group.length} turns · ` : "";
     return `<div class="entry glass">
 <button data-act="open:${r.id}">${icon(modes[r.data.trace.task_detected][1])}<span><strong>${esc(lead.question)}</strong><em>${turnLabel}${modes[r.data.trace.task_detected][0]} · ${date(r.id)}</em></span></button>
 ${btn("save:" + r.id, "bookmark", "", "Toggle saved report", r.saved ? "selected" : "")}${btn(group.length > 1 ? "delete-chat:" + chatId : "delete:" + r.id, "trash-2", "", group.length > 1 ? "Delete conversation" : "Delete report")}</div>`;
   })
   .join("")}</div><p id="empty" hidden>No matching reports</p>`
     : empty(
         saved
           ? "Save a result to find it here."
           : "Run an analysis to start your history.",
       )
 }`;
}
function empty(label) {
  return `<div class="glass panel"><p>${label}</p><a href="#analysis">Open Analysis ${icon("arrow-right")}</a></div>`;
}
function analytics() {
  if (!records.length)
    return empty("Your first report will start this dashboard.");
  const counts = {},
    n = records.length;
  let total = 0,
    inputs = 0;
  for (const r of records) {
    const t = r.data.trace;
    counts[t.task_detected] = (counts[t.task_detected] || 0) + 1;
    total += t.latency_ms;
    inputs += t.input_images;
  }
  return `<p>Based on reports stored in this browser, including saved results.</p>
 <div class="panel glass"><div class="metrics"><div><em>Reports</em>${n}</div><div><em>Images processed</em>${inputs}</div><div><em>Mean runtime</em>${(total / n / 1000).toFixed(2)} s</div></div>
 <h2>Tool usage</h2>${Object.entries(counts)
   .map(
     ([task, count]) =>
       `<p class="row">${modes[task][0]}<strong>${count}</strong></p><div class="tool-bar" data-tool="${esc(task)}" role="meter" aria-label="${esc(modes[task][0])}" aria-valuemin="0" aria-valuemax="${n}" aria-valuenow="${count}"><span class="tool-bar-fill" style="width:${((count / n) * 100).toFixed(2)}%"></span></div>`,
   )
   .join("")}
 <div class="actions">${btn("csv", "download", "Export metrics")}</div></div>`;
}
async function showModelStorage() {
  const node = $("#chat-storage");
  if(!node)return;
  try {
    const {cachedWeights}=await import("./assistant.js");
    const present=await cachedWeights();
    node.textContent=present===null?"Model storage is unavailable in this browser.":present
      ?"Qwen3 is saved in this browser (397 MB). Removing it leaves reports and settings intact."
      :"No saved chat model. Open-ended chat downloads 397 MB. Report explanations work without it.";
    node.parentElement.querySelector("button").hidden=!present;
  } catch {
    node.textContent="Couldn’t check the chat model storage.";
  }
}
function settings() {
  return `<p>Local workspace preferences</p><div class="glass panel">
 <div class="row">${esc(profile.name)}${btn("profile", "pencil", "Edit profile")}</div>
 ${[
   [
     "history",
     "Keep report history",
     "Stores questions, previews and results on this browser. You can still save individual reports when off.",
   ],
   [
     "trace",
     "Expand execution traces",
     "Show routing, model and timing details with every result.",
   ],
   [
     "reduced",
     "Reduce transparency",
     "Use more opaque panels and a dimmer background.",
   ],
 ]
   .map(
     ([key, title, copy]) =>
       `<label class="row setting"><span>${title}<em>${copy}</em></span><input type="checkbox" data-pref="${key}" ${profile[key] ? "checked" : ""}></label>`,
   )
   .join("")}
 ${device?`<div class="setting model-settings"><strong>Local chat model</strong><em id="chat-storage">Checking browser storage…</em>
 <button type="button" data-act="remove-model" hidden>${icon("trash-2")}Remove download</button></div>`:""}
 <div class="actions">${btn("health", "activity", "Check service")}${btn("clear", "trash-2", "Clear local reports")}</div></div>`;
}
function positionOptionIndicator(listEl, { animate = false } = {}) {
  const indicator = listEl?.querySelector(".option-liquid-indicator");
  const active = listEl?.querySelector('.option.selected, .option[aria-checked="true"]');
  if (!indicator || !active) {
    if (indicator) indicator.style.opacity = "0";
    return;
  }
  const listRect = listEl.getBoundingClientRect();
  const btnRect = active.getBoundingClientRect();
  if (!listRect.width || !btnRect.width || !btnRect.height) return;
  const target = {
    x: Math.round((btnRect.left - listRect.left + listEl.scrollLeft) * 100) / 100,
    y: Math.round((btnRect.top - listRect.top + listEl.scrollTop) * 100) / 100,
    w: Math.round(btnRect.width * 100) / 100,
    h: Math.round(btnRect.height * 100) / 100,
  };
  indicator.style.opacity = "1";
  indicator.classList.remove("is-stretching");
  const prev = optionRects.get(listEl);
  const shouldAnimate =
    animate &&
    !reducedMotion() &&
    prev &&
    (Math.abs(target.y - prev.y) > 0.5 || Math.abs(target.h - prev.h) > 0.5);
  if (!shouldAnimate) {
    indicator.style.transition = "none";
    applyNavRect(indicator, target);
    void indicator.offsetWidth;
    indicator.style.transition = "";
    optionRects.set(listEl, target);
    return;
  }
  indicator.style.transition = "none";
  applyNavRect(indicator, prev);
  void indicator.offsetWidth;
  const deltaY = target.y - prev.y;
  const jumpSteps = Math.abs(deltaY) / Math.max(target.h, 1);
  indicator.style.setProperty("--origin-y", deltaY > 0 ? "top" : "bottom");
  indicator.style.transition = "";
  requestAnimationFrame(() => {
    applyNavRect(indicator, target);
    if (jumpSteps > 1.25) indicator.classList.add("is-stretching");
    optionRects.set(listEl, target);
  });
}
function modeList() {
  return `<div class="mode-list" role="radiogroup" aria-label="Analysis tool">
 <div class="option-liquid-indicator" aria-hidden="true"><div class="option-liquid-capsule"></div></div>
 ${Object.entries(modes)
   .map(
     ([task, [name, glyph, desc, count]]) =>
       `<button type="button" role="radio" aria-checked="${task === mode}" class="option${task === mode ? " selected" : ""}" data-act="use:${task}">${icon(glyph)}<span>${name}<em>${desc}${count ? " · " + count + " image" + (count === 2 ? "s" : "") : ""}${disabled(task) ? " · " + disabled(task) : ""}</em></span>${task === mode ? icon("check") : ""}</button>`,
   )
   .join("")}</div>`;
}
function guide() {
  const reviewGuide=`<section class="glass panel"><h2>Check the evidence</h2>
    <p>Choose Explain result for a summary based on the report’s measurements. It needs no chat download. Choose Inspect &amp; count under a result. Switch between inputs and the result at the same zoom, or drag the slider to fade the overlay. Select Count and tap each feature once. Done adds your manual count and marker positions to the report. The PNG button exports a marked copy of the result. Markers refer to the displayed evidence grid.</p>
    <p>For equal-sized optical pairs, Align &amp; compare checks small horizontal and vertical shifts. It measures the common area and excludes non-overlapping borders. It can’t correct rotation, scale changes or differences in perspective. Check roads or other stable features in both layers before interpreting the orange mask.</p></section>`;
  if (device) return `<p>Add one or two PNG or JPEG images up to 25 MiB and 25 megapixels each. Images stay on this device. History saves previews and results in this browser unless disabled in Settings.</p>
  <section class="glass panel"><h2>Choose a tool</h2><p>Auto detect recognizes requests like “Classify this scene” and “Measure brightness”. With no attachment, ask any text question. Open-ended chat loads Qwen3 on your device. It can use the last four turns of text. Open-ended image questions and GeoTIFFs require the server edition.</p>${modeList()}</section>
  <section class="glass panel"><h2>Interpreting scene matches</h2><p>The ten labels come from <a href="assets/eurosat-license.txt">EuroSAT</a> by Helber and colleagues, using Copernicus Sentinel-2 imagery. Try a Sentinel-2 sample in the library. The small network classified 5,153 of 5,400 held-out tiles correctly. Results on other imagery may differ substantially.</p><p>Use square RGB tiles about 640 m across. The model always compares ten classes, so unrelated photos can receive high scores. MODIS samples illustrate color measurements at much larger scales.</p>
  <p>Use Focus area to crop before measuring. Green cover change shows newly green pixels in mint and losses in pink. Align images before comparing them. Visible green measures color only, and differences in lighting or season can appear as changes.</p></section>${reviewGuide}`;
  return `<p>Drop, paste or attach up to two PNG, JPEG or GeoTIFF files. Each can be up to 25 MiB and 25 megapixels. Files go to the analysis server for preview and processing.</p>
 <div class="panel glass"><h2>Choose a tool</h2><p>Auto detect uses your question. Select a tool for a specific measurement or model. For fixed measurements and captions the question is an optional report label.</p>${modeList()}</div>
 <section class="glass panel"><h2>Focus and scene matching</h2><p>Select an optical image, then choose Focus area to inspect a smaller part of the original. The outline applies to follow-up questions. Scene matches ranks 45 aerial categories with a fine-tuned CLIP model. RemoteCLIP supports comparisons between dates. The models download on first use. Scores compare labels and cannot establish the presence or count of objects. For aligned pairs, try “Has forest cover changed?” after the model is cached.</p><h2>Reading the evidence</h2>
 <p>Visible green is a color threshold, not NDVI. Pixel differences include changes in lighting. Compare aligned images at the same scale. Model scores have different meanings across tools. Verify all predictions against the original imagery.</p>
 <h2>Model setup</h2><p>On the server, install requirements-ai.txt for vision models and requirements-chat.txt for open-ended chat. With no attachments, Auto detect accepts regular conversation. Select Chat to discuss a previous result using text only. First use downloads public models. Fusion also requires models/optical_sar_fusion.pt. Image statistics, green cover and pixel difference work with the base installation.</p>
 <a href="/docs">API documentation ${icon("arrow-up-right")}</a></section>${reviewGuide}`;
}

async function post(path, body, signal) {
  if (device) return device.localPost(path, body, signal);
  const response = await fetch("/api/" + path, {
    method: "POST",
    body,
    signal,
  });
  const data = await response.json();
  if (!response.ok)
    throw Error(data.error || data.detail?.[0]?.msg || "Request failed");
  return data;
}
async function preview(file, modality = "Optical") {
  if (!/\.(jpe?g|png|tiff?)$/i.test(file.name))
    throw Error(device ? "Use a PNG or JPEG file." : "Use a PNG, JPEG or GeoTIFF file.");
  if (file.size > 25 * 1024 * 1024)
    throw Error("Each image can be up to 25 MiB.");
  const body = new FormData();
  body.append("image", file);
  body.append("modality", modality);
  return { ...(await post("preview", body)), name: file.name, file, modality };
}
async function sampleFile(url) {
  const res = await fetch(url);
  if (!res.ok) throw Error("Sample unavailable. Try another image.");
  return new File([await res.blob()], url.split("/").pop());
}
async function tiffCards() {
  for (const img of document.querySelectorAll("[data-tif]")) {
    try {
      img.src = (
        await preview(await sampleFile(scenes[img.dataset.tif].urls[0]))
      ).src;
    } catch {
      img.alt = "Preview unavailable";
    }
  }
}
async function attach(files, scene) {
  if (loading || busy) return;
  const before = scene ? [] : attachments;
  if (!scene && before.length + files.length > 2)
    return toast("Use at most two images. Remove one to replace it.");
  const start = view;
  loading = true;
  error = "";
  if (view === "analysis" || view === "compare") draw();
  try {
    if (scene) files = await Promise.all(scene.urls.map(sampleFile));
    const next = await Promise.all(
      Array.from(files, (file, i) =>
        preview(
          file,
          ["composite", "optical_sar"].includes(scene?.task || mode) &&
            before.length + i === 1
            ? "SAR"
            : "Optical",
        ),
      ),
    );
    attachments = [...before, ...next];
    if (mode === "chat") mode = "auto";
    if (attachments.length>1) attachments=attachments.map(a=>({...a,region:null}));
    if (scene) {
      // Single-image samples suggest a measurement in Auto, rather than
      // silently treating a newly typed question as a report title.
      mode = scene.urls.length === 1 ? "auto" : scene.task;
      question = modes[scene.task][2] + " · " + scene.title;
    }
    if (!scene && attachments.length === 2 && modes[mode][3] === 1) {
      mode =
        attachments[0].modality !== attachments[1].modality
          ? "composite"
          : "difference";
      question = "";
    }
    if (view === start && (!["analysis", "compare"].includes(view) || scene))
      go(scene?.task === "difference" ? "compare" : "analysis");
  } catch (e) {
    toast(e.message);
  } finally {
    loading = false;
    if (["analysis", "compare"].includes(view)) draw();
  }
}
function download(url, name) {
  const a = document.createElement("a");
  a.href = url;
  a.download = "terravise-" + name;
  a.click();
}
function fileExport(text, name, type) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  download(url, name);
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
async function storeReport(r) {
  try {
    const entry = await reports("put", r);
    records = [...records.filter((x) => x.id !== r.id), entry].sort(
      (a, b) => b.id - a.id,
    );
    return true;
  } catch {
    toast("Unable to save locally. Download the report to keep a copy.");
    return false;
  }
}
async function run(source=null) {
  const count = source?0:modes[mode][3];
  const chat = !!source||isChat();
  error = chat && !source && !question.trim()
    ? "Write a message to start a conversation."
    : !chat && !attachments.length
    ? "Attach an image or select a sample below."
    : count && attachments.length !== count
      ? `This tool requires ${count === 2 ? "two images" : "one image"}.`
      : !chat && !question.trim() && ["auto", "vqa", "grounding"].includes(mode)
        ? "Enter a question or select a measurement."
        : chat ? "" : disabled(mode);
  if (
    !error && !chat &&
    ["scene","vqa", "grounding", "green", "green_change", "aligned", "captioning", "change_detection"].includes(
      mode,
    ) &&
    attachments.some((a) => a.modality === "SAR")
  )
    error =
      "This tool uses optical images. Choose image statistics or a radar composite for SAR.";
  if (
    !error && !chat &&
    ["composite", "optical_sar"].includes(mode) &&
    attachments[0].modality === attachments[1].modality
  )
    error = "Set one image to SAR and the other to Optical.";
  if (error) {
    draw();
    return;
  }
  const query = source?"Explain this result":question.trim() || modes[mode][2];
  const explanation=chat && explain(source||reportSource(turns,attachments),query);
  const body = new FormData();
  body.append("task", chat ? "chat" : mode);
  body.append("query", query);
  if(chat)body.append("history",JSON.stringify(chatHistory(turns)));
  if(!chat && attachments.length===1 && attachments[0].region) body.append("region",JSON.stringify(attachments[0].region));
  if (!chat) attachments.forEach((a, i) => {
    body.append("image" + (i + 1), a.file);
    body.append("modality" + (i + 1), a.modality);
  });
  busy = true;
  draw();
  request = new AbortController();
  try {
    const update=(text,stream=false)=>{
      const node=$("#progress");
      if(node){
        node.textContent=text;
        node.classList.toggle("stream",stream);
        if (stream) node.scrollTop=node.scrollHeight;
      }
    };
    const data = explanation || (chat && device
      ? await localChat(query,turns,request.signal,update)
      : await post("ask", body, request.signal));
    if (!data.evidence_image && data.trace.task_detected === "optical_sar")
      throw Error(data.answer);
    const now = Date.now();
    const id = Math.max(now, ...turns.map(t => t.id + 1), ...(records.length ? [records[0].id + 1] : []));
    const chatId = turns[0]?.chatId ?? turns[0]?.id ?? id;
    const inputs = chat ? [] : attachments.map(({ file, ...rest }) => rest);
    const turn = {
      data,
      question: query,
      id,
      chatId,
      timestamp: id,
      inputs,
      saved: false,
      live: true,
    };
    current = turn;
    turns.push(turn);
    scrollTurnId = turn.id;
    if (!source) {
      question="";
      if (mode !== "chat") mode = "auto";
    }
    if (profile.history) await storeReport(turn);
    if (!chat) notify(modes[data.trace.task_detected][0] + " complete", turn.id);
  } catch (e) {
    if (e.name !== "AbortError") {
      error = e.message;
      if (!chat) notify("Analysis failed. Check your inputs and tool selection.");
    } else error = device ? "Analysis stopped." : "Stopped waiting. Server processing may continue.";
  } finally {
    busy = false;
    if (["analysis", "compare", "history", "analytics", "saved"].includes(view))
      draw();
  }
}
async function check(show = false) {
  if (device) {
    health = device.health;
    $("#status").textContent = "On device";
    $("#status").className = "online";
    if (show) modal("On-device edition", '<p>Chat and image analysis run on this device. Open-ended chat downloads Qwen3 on demand and can use the last four turns of text. Scene matching loads a small EuroSAT classifier on first use. Open-ended visual questions require the full server app.</p><a href="#guide">Field guide</a>');
    return;
  }
  const previous = health?.status;
  try {
    const res = await fetch("/api/health", {
      signal: AbortSignal.timeout(6000),
    });
    if (!res.ok) throw Error();
    health = await res.json();
  } catch {
    health = { status: "offline" };
  }
  const online = health.status === "ok";
  $("#status").textContent = online ? "System online" : "Offline";
  $("#status").className = online ? "online" : "";
  if (previous && previous !== health.status)
    notify(online ? "Service restored" : "Service offline");
  if (show)
    modal(
      "System status",
      `<p>${online ? "Analysis API connected" : "Could not reach the server."}</p>${online ? `<p>AI packages · ${health.ai_dependencies ? "Installed" : "Unavailable"}<br>Chat · ${health.capabilities?.chat?"Qwen3":"Guide only"}<br>RESISC45 · ${health.capabilities?.scene_classifier_cached?"Cached":health.capabilities?.scene?"Loads on demand":"Unavailable"}<br>RemoteCLIP · ${health.capabilities?.remote_clip_cached?"Cached":health.capabilities?.scene?"Loads on demand":"Unavailable"}<br>Local Qwen3-VL · ${health.capabilities?.qwen_local?"Configured":"Off"}<br>Fusion checkpoint · ${health.fusion_checkpoint ? "Present" : "Unavailable"}</p><em>Public model weights load on first use.</em>` : ""}<div class="actions">${btn("health", "refresh-cw", "Check again")}<a href="#guide">Field guide</a></div>`,
    );
}
function reset() {
  turns = [];
  scrollTurnId = null;
  attachments = [];
  mode = "auto";
  error = question = "";
  current = null;
  go("analysis");
}
function confirmation(label, act) {
  modal(
    label,
    `<p>This removes the selected reports and their evidence from this browser. This cannot be undone.</p><div class="actions">${btn("close", "", "Cancel")}${btn(act, "trash-2", "Delete")}</div>`,
  );
}
async function action(code) {
  const [key, arg, sub] = code.split(":");
  const id = Number(arg);
  const item =
    turns.find((r) => r.id === id) ||
    records.find((r) => r.id === id) ||
    (current?.id === id ? current : null);
  if (
    (busy || loading) &&
    [
      "new",
      "quick",
      "focus",
      "cell",
      "sample",
      "submit",
      "explain",
      "add",
      "open",
      "remove",
      "swap",
      "edit",
      "use",
      "mode",
      "back",
      "delete",
      "delete-chat",
      "clear",
      "remove-model",
      "delete-model",
      "erase",
      "erase-chat",
    ].includes(key)
  )
    return toast("Wait for the current request to finish.");
  switch (key) {
    case "new":
      reset();
      break;
    case "back":
    case "edit": {
      const target = item || current;
      if (key === "back" && current) {
        mode = "auto";
        question = "";
      }
      if (key === "edit" && target) {
        question = target.question;
        mode = target.data.trace.task_detected==="chat"?"chat":"auto";
      }
      error = "";
      if (view !== "analysis") go("analysis");
      else {
        draw();
        $("#question")?.focus();
      }
      break;
    }
    case "close":
      dialog.close();
      break;
    case "cell": {
      const region = cellRegion(item, Number(sub));
      const source = item.inputs[0];
      const active = attachments.length === 1 && attachments[0].modality === "Optical"
        && attachments[0].src === source.src && attachments[0].name === source.name
        && attachments[0].width === source.width && attachments[0].height === source.height;
      if (!active) {
        modal("Local match", `<div class="selection"><img src="${source.src}" alt="${esc(source.name)}">${mark(region)}</div><p>Reattach the original image to analyze this area.</p>`, "region-dialog");
        break;
      }
      chooseArea(dialog, modal, { ...source, region }, box => {
        attachments[0].region = box;
        error = "";
        draw();
        $(".chat-composer").scrollIntoView({block:"end"});
      });
      break;
    }
    case "focus":
      chooseArea(dialog,modal,attachments[0],box=>{attachments[0].region=box;error="";draw()})
      break;
    case "unfocus":
      attachments[0].region=null;draw();break;
    case "quick":
      if(view!=="analysis") go("analysis");
      mode=arg; question=modes[arg][2]; error="";
      await run()

      break;
    case "mode": {
      modal("Analysis tool", modeList());
      const modalList = dialog.querySelector(".mode-list");
      if (modalList) positionOptionIndicator(modalList, { animate: false });
      break;
    }
    case "use": {
      if (dialog.open && !reducedMotion()) {
        const listEl = dialog.querySelector(".mode-list");
        const chosen = listEl?.querySelector(`[data-act="use:${arg}"]`);
        if (listEl && chosen && mode !== arg) {
          if (listEl.dataset.selecting) return;
          listEl.dataset.selecting = "true";
          listEl.style.pointerEvents = "none";
          listEl.querySelectorAll(".option").forEach((o) => {
            const match = o === chosen;
            o.classList.toggle("selected", match);
            o.setAttribute("aria-checked", String(match));
            const existingCheck = o.querySelector('svg:last-child use[href$="#check"]')?.closest("svg");
            if (match && !existingCheck) o.insertAdjacentHTML("beforeend", icon("check"));
            else if (!match && existingCheck) existingCheck.remove();
          });
          positionOptionIndicator(listEl, { animate: true });
          await new Promise((r) => setTimeout(r, 230));
          if (!dialog.open || !listEl.isConnected) return;
        }
      }
      if (scenes.some(scene=>question===modes[scene.task][2]+" · "+scene.title)) question = "";
      mode = arg;
      error = "";
      if (view === "analysis") {
        dialog.close();
        draw();
        $("#question")?.focus();
      } else go("analysis");
      break;
    }
    case "sample":
      await attach([], scenes[id]);
      break;
    case "add": {
      const file = document.createElement("input");
      file.type = "file";
      file.multiple = attachments.length === 0;
      file.accept = device ? ".jpg,.jpeg,.png" : ".jpg,.jpeg,.png,.tif,.tiff";
      file.onchange = () => attach(file.files);
      file.click();
      break;
    }
    case "remove":
      attachments.splice(id, 1);
      if (scenes.some(scene=>question===modes[scene.task][2]+" · "+scene.title)) question = "";
      if (!attachments.length || modes[mode][3] > attachments.length) mode = "auto";
      error = "";
      draw();
      break;
    case "swap":
      attachments.reverse();
      comparePosition = 50;
      draw();
      break;
    case "explain":
      if (item) await run(item);
      break;
    case "source":
      content.querySelector(`[data-turn-id="${id}"]`)?.scrollIntoView({block:"start",behavior:reducedMotion()?"instant":"smooth"});
      break;
    case "submit":
      await run();
      break;
    case "cancel":
      request?.abort();
      break;
    case "zoom":
    case "evidence": {
      const turn = turns.find((r) => r.id === id) || current;
      if (key==="evidence" && turn?.data.evidence_image && turn.data.trace.task_detected!=="optical_sar") {
        await inspect({turn,dialog,modal,download,icon,save:async review=>{
          if(!turns.includes(turn))return;
          if (!review && !turn.data.review)return;
          if(turn.data.trace.task_detected==="manual_count")turn.data.answer=manualAnswer(review?.count);
          if(review) turn.data.review=review;
          else delete turn.data.review;
          const persistReview=turn.saved||records.some(entry=>entry.id===turn.id);
          const stored=persistReview && await storeReport(turn);
          draw();
          const trigger=content.querySelector(`[data-act="evidence:${turn.id}"]`);
          trigger?.focus({preventScroll:true});
          if(!persistReview) toast("Updated for this session. Save the report to keep your review.");
          else if(stored)toast("Review updated");
        }});
        break;
      }
      const a =
        key === "zoom"
          ? sub !== undefined
            ? turn?.inputs[Number(sub)]
            : attachments[id]
          : { src: turn?.data?.evidence_image, name: "Evidence" };
      if (!a?.src) return toast("Image no longer available.");
      modal(a.name, `<img src="${a.src}" alt="${esc(a.name)}">`, "viewer");
      break;
    }
    case "open":
      if (item) {
        const existing = turns.find((r) => r.id === id);
        if (existing) {
          current = existing;
          scrollTurnId = existing.id;
        } else {
          const chatId = item.chatId ?? item.id;
          const matching = records
            .filter((r) => (r.chatId ?? r.id) === chatId)
            .sort((a, b) => a.id - b.id);
          const targets = matching.length ? matching : [item];
          const loaded = (
            await Promise.all(targets.map((m) => reports("get", m.id)))
          )
            .filter(Boolean)
            .sort((a, b) => a.id - b.id)
            .map((s) => normalizeTurn(s, false));
          if (!loaded.length) return toast("Report no longer available.");
          turns = loaded;
          current = turns[turns.length - 1];
          attachments = [];
          question = "";
          mode = "auto";
          scrollTurnId = view === "saved" ? id : current.id;
        }
        go("analysis");
      } else toast("Report no longer available.");
      break;
    case "save": {
      if (!item) return toast("Report no longer available.");
      const saved = !item.saved;
      if (!saved && !profile.history) {
        confirmation("Remove saved report?", "erase:" + id);
        break;
      }
      const turn = turns.find((r) => r.id === id);
      const full =
        turn || (current?.id === id ? current : await reports("get", id));
      if (!full) return toast("Report no longer available.");
      if (await storeReport({ ...full, saved })) {
        if (turn) turn.saved = saved;
        if (current?.id === id) current.saved = saved;
        draw();
        toast(saved ? "Report saved" : "Removed from saved reports");
      }
      break;
    }
    case "delete":
      confirmation("Delete report?", "erase:" + id);
      break;
    case "delete-chat":
      confirmation("Delete conversation?", "erase-chat:" + id);
      break;
    case "remove-model":
      if(device) modal("Remove the chat download?",`<p>This removes the cached model from this browser. An active model can stay in memory until you close the tab. Future open-ended chats may download 397 MB again.</p>
        <div class="actions">${btn("close","","Cancel")}${btn("delete-model","trash-2","Remove download")}</div>`);
      break;
    case "delete-model":
      if(device){
        dialog.close();
        try {
          const {clearWeights}=await import("./assistant.js");
          toast(await clearWeights()?"Chat download removed":"No saved model found");
        } finally {
          await showModelStorage();
        }
      }
      break;
    case "clear":
      confirmation("Delete all local reports?", "erase");
      break;
    case "erase-chat": {
      const targetIds = new Set(
        records
          .filter((r) => (r.chatId ?? r.id) === id)
          .map((r) => r.id),
      );
      for (const t of turns) if ((t.chatId ?? t.id) === id) targetIds.add(t.id);
      await reports("deleteMany", [...targetIds]);
      records = records.filter((r) => !targetIds.has(r.id));
      turns = turns.filter((t) => (t.chatId ?? t.id) !== id);
      current = turns[turns.length - 1] ?? null;
      if (!busy && !turns.length) {
        attachments = [];
        mode = "auto";
        question = error = "";
      }
      events = events.filter((e) => !e.id || !targetIds.has(e.id));
      persist("events", events);
      badge();
      dialog.close();
      draw();
      break;
    }
    case "erase":
      if (arg) await reports("delete", id);
      else await reports("clear");
      records = records.filter((r) => arg && r.id !== id);
      turns = turns.filter((t) => arg && t.id !== id);
      current = turns[turns.length - 1] ?? null;
      if (!turns.length) {
        attachments = [];
        mode = "auto";
        question = error = "";
      }
      events = events.filter((e) => !e.id || (arg && e.id !== id));
      persist("events", events);
      badge();
      dialog.close();
      draw();
      break;
    case "copy": {
      const turn = turns.find((r) => r.id === id);
      if (!turn) return toast("Report no longer available.");
      await navigator.clipboard.writeText(turn.data.answer);
      toast("Answer copied");
      break;
    }
    case "export": {
      const turn = turns.find((r) => r.id === id);
      if (!turn) return toast("Report no longer available.");
      const payload = buildReportPayload(turn.data, turn.question, turn.inputs);
      fileExport(
        JSON.stringify(payload, null, 2),
        turn.id + ".json",
        "application/json",
      );
      break;
    }
    case "csv":
      fileExport(
        [
          "time,task,images,latency_ms",
          ...records.map(({ data: { trace: t } }) =>
            [
              t.timestamp_utc,
              t.task_detected,
              t.input_images,
              t.latency_ms,
            ].join(","),
          ),
        ].join("\n"),
        "metrics.csv",
        "text/csv",
      );
      break;
    case "png": {
      const turn = turns.find((r) => r.id === id) || current;
      download(turn.data.evidence_image, turn.id + ".png");
      break;
    }
    case "health":
      await check(true);
      break;
    case "profile":
      modal(
        "Local profile",
        `<form><label>Display name<input required type="text" maxlength="32" value="${esc(profile.name)}"></label><p>Profile and preferences stay in this browser.</p><div class="actions"><button>Save profile</button><a href="#settings">Settings</a></div></form>`,
      );
      break;
    case "dismiss":
      events = [];
    case "bell":
      modal(
        "Notifications",
        events.length
          ? events
              .map((e) => {
                const link =
                  records.some((r) => r.id === e.id) ||
                  turns.some((r) => r.id === e.id) ||
                  current?.id === e.id;
                const text = `<span>${esc(e.message)}<em>${date(e.time)}</em></span>`;
                return link
                  ? `<button class="option" data-act="open:${e.id}">${text}${icon("arrow-right")}</button>`
                  : `<div class="option">${text}</div>`;
              })
              .join("") + btn("dismiss", "trash-2", "Clear notifications")
          : "<p>No activity yet. Analysis results and service changes will appear here.</p>",
      );
      events.forEach((e) => (e.read = true));
      persist("events", events);
      badge();
      break;
  }
}
function resize(input) {
  input.style.height = "auto";
  input.style.height = input.scrollHeight + "px";
}
document.addEventListener("click", (e) => {
  const control = e.target.closest("[data-act]");
  if (control) {
    if (control.closest("#rail")) setDrawer(false);
    action(control.dataset.act).catch((err) => toast(err.message));
  }
  if (e.target.closest("a")) {
    dialog.close();
    setDrawer(false);
  }
});
dialog.addEventListener("click", (e) => {
  if (e.target === dialog && !dialog.matches(":hover")) dialog.close();
});
dialog.onsubmit = (e) => {
  e.preventDefault();
  const name = dialog.querySelector("input").value.trim();
  if (!name) return;
  profile.name = name;
  persist("prefs", profile);
  dialog.close();
  nav();
  if (view === "settings") draw();
};
document.addEventListener("input", (e) => {
  const el = e.target;
  if (el.id === "question") {
    question = el.value;
    resize(el);
    syncSubmitState();
  }
  if (el.matches(".split input[type=range]")) {
    comparePosition = el.value;
    $(".split").style.setProperty("--pos", el.value + "%");
  }
  if (el.id === "search") {
    const rows = historyEntries();
    const needle = el.value.toLowerCase();
    document.querySelectorAll(".entry").forEach((node, i) => {
      const haystack = rows[i].group
        .flatMap((r) => [
          r.question,
          r.data.answer,
          ...r.inputs.map((a) => a.name),
          modes[r.data.trace.task_detected][0],
        ])
        .join(" ")
        .toLowerCase();
      node.hidden = !haystack.includes(needle);
    });
    $("#empty").hidden = !!$(".entry:not([hidden])");
  }
});
document.addEventListener("change", async (e) => {
  const { pref, mod } = e.target.dataset;
  if (pref) {
    profile[pref] = e.target.checked;
    persist("prefs", profile);
    nav();
  }
  if (mod !== undefined) {
    loading = true;
    const { value } = e.target;
    draw();
    try {
      attachments[mod] = await preview(attachments[mod].file, value);
    } catch (err) {
      toast(err.message);
    } finally {
      loading = false;
      draw();
    }
  }
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && document.body.classList.contains("menu")) {
    setDrawer(false, true);
    return;
  }
  const option = e.target.closest('.mode-list [role="radio"]');
  if (option && ["ArrowDown", "ArrowUp", "ArrowRight", "ArrowLeft", "Home", "End"].includes(e.key)) {
    e.preventDefault();
    const items = Array.from(option.closest(".mode-list").querySelectorAll('[role="radio"]'));
    const i = items.indexOf(option);
    const next = e.key === "Home" ? 0 : e.key === "End" ? items.length - 1 :
      (i + (["ArrowDown", "ArrowRight"].includes(e.key) ? 1 : -1) + items.length) % items.length;
    items[next].focus();
    return;
  }
  if (dialog.open) return;
  if (
    e.key === "Enter" &&
    e.target.id === "question" &&
    !e.shiftKey &&
    !e.isComposing
  ) {
    e.preventDefault();
    action("submit");
  }
  if ((e.ctrlKey || e.metaKey) && e.key === "k") {
    e.preventDefault();
    action("new");
  }
});
document.addEventListener("dragover", (e) => {
  if (e.dataTransfer.types.includes("Files")) e.preventDefault();
});
document.addEventListener("drop", (e) => {
  e.preventDefault();
  if (e.dataTransfer.files.length && !dialog.open) attach(e.dataTransfer.files);
});
document.addEventListener("paste", (e) => {
  if (e.clipboardData.files.length && !dialog.open) {
    e.preventDefault();
    attach(e.clipboardData.files);
  }
});
$("#bell").innerHTML = icon("bell");
function syncNavigation() {
  setDrawer(false);
  syncRailAccessibility();
  $("#collapse").innerHTML = icon(mobile.matches ? "menu" : "panel-left");
}
$("#shade").onclick = () => setDrawer(false, true);
$("#collapse").onclick = () => {
  if (mobile.matches) setDrawer(!document.body.classList.contains("menu"), true);
  else {
    document.body.classList.toggle("collapsed");
    setDrawer(false);
    const open = syncRailAccessibility();
    if (open) positionNavIndicator({ animate: false });
  }
};
const railEl = $("#rail");
railEl.addEventListener("transitionend", (e) => {
  if (e.target !== railEl || e.propertyName !== "transform") return;
  const open = mobile.matches
    ? document.body.classList.contains("menu")
    : !document.body.classList.contains("collapsed");
  if (open) positionNavIndicator({ animate: false });
});
let hoveredNavLink = null;
railEl.addEventListener("pointermove", (e) => {
  if (reducedMotion() || e.pointerType === "touch") return;
  const link = e.target.closest("nav a, .foot a");
  if (hoveredNavLink && hoveredNavLink !== link) {
    hoveredNavLink.style.removeProperty("--gx");
    hoveredNavLink.style.removeProperty("--gy");
  }
  hoveredNavLink = link;
  if (!link) return;
  const rect = link.getBoundingClientRect();
  link.style.setProperty("--gx", `${e.clientX - rect.left}px`);
  link.style.setProperty("--gy", `${e.clientY - rect.top}px`);
});
railEl.addEventListener("pointerleave", () => {
  if (hoveredNavLink) {
    hoveredNavLink.style.removeProperty("--gx");
    hoveredNavLink.style.removeProperty("--gy");
    hoveredNavLink = null;
  }
});
let hoveredToolBtn = null;
function bindLiquidHover(container, selector) {
  let active = null;
  container.addEventListener("pointermove", (e) => {
    if (reducedMotion() || e.pointerType === "touch") return;
    const el = e.target.closest(selector);
    if (active && active !== el) {
      active.style.removeProperty("--gx");
      active.style.removeProperty("--gy");
    }
    active = el;
    hoveredToolBtn = el;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    el.style.setProperty("--gx", `${e.clientX - rect.left}px`);
    el.style.setProperty("--gy", `${e.clientY - rect.top}px`);
  });
  container.addEventListener("pointerleave", () => {
    if (active) {
      active.style.removeProperty("--gx");
      active.style.removeProperty("--gy");
      active = null;
      hoveredToolBtn = null;
    }
  });
}
bindLiquidHover(content, ".composer .tools .attach, .composer .tools .mode, .mode-list .option");
bindLiquidHover(dialog, ".mode-list .option");
window.addEventListener("resize", () => {
  positionNavIndicator({ animate: false });
  const modalList = dialog.open && dialog.querySelector(".mode-list");
  if (modalList) positionOptionIndicator(modalList, { animate: false });
  const guideList = content.querySelector(".mode-list");
  if (guideList) positionOptionIndicator(guideList, { animate: false });
});
document.fonts?.ready?.then(() => {
  positionNavIndicator({ animate: false });
  const modalList = dialog.open && dialog.querySelector(".mode-list");
  if (modalList) positionOptionIndicator(modalList, { animate: false });
  const guideList = content.querySelector(".mode-list");
  if (guideList) positionOptionIndicator(guideList, { animate: false });
});
mobile.addEventListener("change", syncNavigation);
syncNavigation();
window.addEventListener("hashchange", render);
badge();
check();
setInterval(() => {
  if (!document.hidden) check();
}, 60000);
try {
  records = (await reports("getAll")).reverse();
} catch {
  toast("History is unavailable in this browser.");
}
render();
