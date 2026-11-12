// ShadowDesk control pages: shared helpers and the top bar.
// Load before the page's own script: it defines $, api and toast for it.

const $ = (id) => document.getElementById(id);

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
    body: options.body === undefined ? undefined : JSON.stringify(options.body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail ?? data));
  return data;
}

function toast(text, bad = false) {
  let t = $("toast");
  if (!t) {
    t = document.createElement("div");
    t.id = "toast";
    t.setAttribute("role", "status");
    document.body.appendChild(t);
  }
  t.textContent = text;
  t.className = bad ? "bad" : "";
  t.style.display = "block";
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (t.style.display = "none"), bad ? 7000 : 2600);
}

// ---- icon buttons: <button data-icon="play">Start</button> shows the icon,
// with "Start" as its tooltip and accessible name. Works for buttons added later too.
// Add data-text="Save" to show a short word beside the icon as well: for main actions and
// choices, which shouldn't need a hover to understand. Toolbars stay icons only.

function iconize(root) {
  const buttons = root.matches?.("button[data-icon]") ? [root] : [...(root.querySelectorAll?.("button[data-icon]") || [])];
  for (const b of buttons) {
    const label = b.dataset.label || b.getAttribute("aria-label") || b.dataset.tip || b.textContent.trim();
    const text = b.dataset.text || "";
    const key = b.dataset.icon + "|" + text;
    if (b.dataset.iconized !== key) {
      b.innerHTML = iconSvg(b.dataset.icon);
      if (text) {
        const span = document.createElement("span");
        span.textContent = text;
        b.append(span);
      }
      b.dataset.iconized = key;
    }
    // every time, since pages set className to mark the active choice
    b.classList.toggle("icon", !text);
    b.classList.toggle("icon-text", !!text);
    b.dataset.label = label;
    b.setAttribute("aria-label", label);
    // a labelled button only needs a tooltip when the long label says more than its word
    if (!text || label !== text) b.dataset.tip = label; else delete b.dataset.tip;
  }
}

function setIcon(button, name, label, text) {
  button.dataset.label = label;
  button.dataset.icon = name;
  if (text !== undefined) button.dataset.text = text;
  iconize(button);
}

new MutationObserver((changes) => {
  for (const c of changes) for (const n of c.addedNodes) if (n.nodeType === 1) iconize(n);
}).observe(document.documentElement, { childList: true, subtree: true });

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", () => iconize(document.body));
} else {
  iconize(document.body);
}

// ---- tabs: <div class="tabs" data-tabs="name"><button data-tab="a">A</button>…</div> shows the
// element with id "tab-a" and hides the other tabs' panels. The open tab is remembered per browser.

function tabs(bar) {
  const key = "tab:" + bar.dataset.tabs;
  const buttons = [...bar.querySelectorAll("button[data-tab]")];
  bar.setAttribute("role", "tablist");
  const show = (name) => {
    for (const b of buttons) {
      const on = b.dataset.tab === name, panel = $("tab-" + b.dataset.tab);
      b.setAttribute("role", "tab");
      b.setAttribute("aria-selected", on);
      b.setAttribute("aria-controls", panel.id);
      b.tabIndex = on ? 0 : -1;
      panel.setAttribute("role", "tabpanel");
      panel.hidden = !on;
    }
    try { localStorage.setItem(key, name); } catch { /* private window: not remembered */ }
  };
  for (const b of buttons) b.onclick = () => show(b.dataset.tab);
  bar.onkeydown = (e) => {  // arrow keys move between tabs, as screen readers expect
    const i = buttons.indexOf(document.activeElement);
    if (i < 0 || (e.key !== "ArrowLeft" && e.key !== "ArrowRight")) return;
    const next = buttons[(i + (e.key === "ArrowRight" ? 1 : buttons.length - 1)) % buttons.length];
    show(next.dataset.tab);
    next.focus();
  };
  let saved = null;
  try { saved = localStorage.getItem(key); } catch { /* fall back to the first tab */ }
  show(buttons.some((b) => b.dataset.tab === saved) ? saved : buttons[0].dataset.tab);
  return show;
}

// ---- theme: follows the system unless chosen here (remembered per browser) ----

const THEMES = ["auto", "dark", "light"];
const THEME_LABELS = { auto: "Theme: automatic", dark: "Theme: dark", light: "Theme: light" };
const THEME_ICONS = { auto: "contrast", dark: "moon", light: "sun" };

function readTheme() {
  try { return THEMES.includes(localStorage.getItem("theme")) ? localStorage.getItem("theme") : "auto"; }
  catch { return "auto"; }
}

function applyTheme(theme) {
  if (theme === "auto") document.documentElement.removeAttribute("data-theme");
  else document.documentElement.setAttribute("data-theme", theme);
  const btn = $("theme-btn");
  if (btn) setIcon(btn, THEME_ICONS[theme], THEME_LABELS[theme]);
}
applyTheme(readTheme());

// ---- top bar: steps with progress, live status, connection ----

const STEPS = [
  { page: "setup", href: "/setup", label: "Setup", done: (h) => h.camera_open && h.projectors > 0 },
  { page: "calibrate", href: "/calibrate", label: "Calibrate", done: (h) => h.calibrated },
  { page: "shadow", href: "/shadow", label: "Shadow pointer", done: (h) => h.shadow_tracking },
  { page: "elements", href: "/elements", label: "Elements", done: (h) => h.elements > 0 },
  { page: "airtouch", href: "/airtouch", label: "Airtouch", done: (h) => h.airtouch_running },
];

function setConnected(ok) {
  const c = $("conn");
  if (!c) return;
  c.textContent = ok ? "connected" : "server offline";
  c.className = "pill " + (ok ? "ok" : "bad");
  c.hidden = ok;  // only worth showing when something is wrong
}

function renderTopbar() {
  const bar = document.querySelector("header.topbar");
  const here = bar.dataset.page;
  const extras = [...bar.children];  // the page's own pills
  bar.innerHTML = `
    <a class="brand" href="/">ShadowDesk</a>
    <nav class="steps" aria-label="Steps">
      ${STEPS.map((s, i) => `<a class="step${s.page === here ? " here" : ""}" id="step-${s.page}" href="${s.href}"
          ${s.page === here ? 'aria-current="page"' : ""}><span class="num"><span>${i + 1}</span></span>${s.label}</a>`).join("")}
    </nav>
    <div class="topbar-right">
      <span id="page-pills" class="row"></span>
      <div class="status" aria-label="Live status">
        <span id="st-projector" title="A projector window is open">Projector</span>
        <span id="st-camera" title="A camera is open">Camera</span>
        <span id="st-tracking" title="The shadow pointer is tracking">Tracking</span>
      </div>
      <span id="conn" class="pill" hidden></span>
      <button id="theme-btn"></button>
    </div>`;
  $("page-pills").append(...extras);
  applyTheme(readTheme());
  $("theme-btn").onclick = () => {
    const next = THEMES[(THEMES.indexOf(readTheme()) + 1) % THEMES.length];
    try { localStorage.setItem("theme", next); } catch { /* private window: just this page */ }
    applyTheme(next);
  };
}

async function pollHealth() {
  try {
    const h = await api("/api/health");
    setConnected(true);
    for (const s of STEPS) {
      const el = $("step-" + s.page);
      el.classList.toggle("done", !!s.done(h));
      el.title = s.done(h) ? `${s.label}: done` : `${s.label}: not done yet`;
    }
    $("st-projector").className = h.projectors > 0 ? "on" : "";
    $("st-camera").className = h.camera_open ? "on" : "";
    $("st-tracking").className = h.shadow_tracking ? "on" : h.shadow_running ? "warn" : "";
  } catch {
    setConnected(false);
  }
  setTimeout(pollHealth, 2000);
}

// Pages include this script right after their <header class="topbar">, so the
// bar exists already and is built before the page's own script runs.
if (document.querySelector("header.topbar")) {
  renderTopbar();
  pollHealth();
}
