// ShadowDesk icons: simple 24x24 line drawings, coloured by the text colour.
// Used by the control pages (buttons) and the projector (desk elements).
// Element icons must also be listed in zones.ELEMENT_ICONS.

// Weather: a cloud low in the box (for the partly-cloudy icons) and one raised for rain and snow under it.
const CLOUD_LOW = '<path d="M9 20h8.5a3.5 3.5 0 0 0 .3-7A5 5 0 0 0 8.4 14 3 3 0 0 0 9 20z"/>';
const CLOUD_UP = '<path d="M7 15h10a4 4 0 0 0 .5-8A6 6 0 0 0 6 8.5 3.3 3.3 0 0 0 7 15z"/>';

const SPEAKER = '<path d="M3 9h4l5-4v14l-5-4H3z" fill="currentColor" stroke="none"/>';

const ICONS = {
  // ---- desk elements ----
  play_pause: '<path d="M3 5v14l9-7z" fill="currentColor" stroke="none"/><path d="M16 6v12M20.5 6v12"/>',
  next: '<path d="M4 5v14l11-7z" fill="currentColor" stroke="none"/><path d="M19 5v14"/>',
  previous: '<path d="M20 5v14L9 12z" fill="currentColor" stroke="none"/><path d="M5 5v14"/>',
  volume_up: SPEAKER + '<path d="M15.5 12h6M18.5 9v6"/>',
  volume_down: SPEAKER + '<path d="M15.5 12h6"/>',
  mute: SPEAKER + '<path d="M16 9.5l5 5M21 9.5l-5 5"/>',
  volume: SPEAKER + '<path d="M15.5 9a4 4 0 0 1 0 6M18.5 6.5a7.5 7.5 0 0 1 0 11"/>',  // the volume meter's speaker
  keyboard: '<rect x="2" y="6" width="20" height="12" rx="2"/><path d="M6 10h.01M10 10h.01M14 10h.01M18 10h.01M7.5 14h9"/>',
  globe: '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c3 3 3 15 0 18M12 3c-3 3-3 15 0 18"/>',
  launch: '<path d="M14 4h6v6M20 4l-9 9"/><path d="M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/>',
  layers: '<path d="M12 3l9 5-9 5-9-5z"/><path d="M3 13l9 5 9-5"/>',
  star: '<path d="M12 3l2.7 5.6 6.1.9-4.4 4.3 1 6.1L12 17l-5.4 2.9 1-6.1-4.4-4.3 6.1-.9z"/>',
  home: '<path d="M3 11l9-7 9 7"/><path d="M5.5 9.5V20h13V9.5"/>',
  music: '<path d="M9 18V5l11-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="17" cy="16" r="3"/>',
  bulb: '<path d="M9 18h6M10 21h4"/><path d="M12 3a6 6 0 0 0-3.5 10.9c.6.5 1 1.2 1 2.1h5c0-.9.4-1.6 1-2.1A6 6 0 0 0 12 3z"/>',
  power: '<path d="M12 3v9"/><path d="M6.3 6.3a8 8 0 1 0 11.4 0"/>',
  zap: '<path d="M13 2L4 14h7l-1 8 9-12h-7z"/>',

  // ---- controls ----
  play: '<path d="M7 4.5v15l12-7.5z" fill="currentColor" stroke="none"/>',
  stop: '<rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor" stroke="none"/>',
  projector: '<rect x="2.5" y="7" width="19" height="10" rx="2"/><circle cx="15.5" cy="12" r="2.5"/><path d="M6 10.5h3M6 17v2M18 17v2"/>',
  monitor: '<rect x="3" y="4" width="18" height="12" rx="2"/><path d="M8 20h8M12 16v4"/>',
  window: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 9h18M6.5 6.5h.01M9 6.5h.01"/>',
  search: '<circle cx="11" cy="11" r="7"/><path d="M20 20l-4-4"/>',
  close: '<path d="M6 6l12 12M18 6L6 18"/>',
  lock: '<rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>',
  sliders: '<path d="M4 6h9M17 6h3M4 12h3M11 12h9M4 18h11M19 18h1"/><circle cx="15" cy="6" r="2"/><circle cx="9" cy="12" r="2"/><circle cx="17" cy="18" r="2"/>',
  check: '<path d="M5 12.5l4.5 4.5L19 7"/>',
  save: '<path d="M5 3h11l3 3v13a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/><path d="M7.5 3v5h8V3M7.5 21v-7h9v7"/>',
  target: '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="2.5" fill="currentColor"/>',
  sparkle: '<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/><path d="M19 16l.7 2 2 .7-2 .7-.7 2-.7-2-2-.7 2-.7z"/>',
  undo: '<path d="M9 14L4 9l5-5"/><path d="M4 9h11a5 5 0 0 1 0 10h-4"/>',
  rotate: '<path d="M20 12a8 8 0 1 1-2.4-5.7"/><path d="M20 3.5V9h-5.5"/>',
  mirror: '<path d="M12 3v18"/><path d="M8.5 7L3 12l5.5 5zM15.5 7L21 12l-5.5 5z"/>',
  grid: '<rect x="4" y="4" width="16" height="16" rx="1.5"/><path d="M4 9.3h16M4 14.7h16M9.3 4v16M14.7 4v16"/>',
  crosshair: '<circle cx="12" cy="12" r="7"/><path d="M12 2v5M12 17v5M2 12h5M17 12h5"/>',
  move: '<path d="M12 3v18M3 12h18"/><path d="M9 6l3-3 3 3M9 18l3 3 3-3M6 9l-3 3 3 3M18 9l3 3-3 3"/>',
  pointer: '<path d="M5 3l14 8-6.2 1.8L10 19z" fill="currentColor" stroke-linejoin="round"/>',
  square: '<rect x="4" y="4" width="16" height="16" rx="2"/>',
  square_filled: '<rect x="4" y="4" width="16" height="16" rx="2" fill="currentColor"/>',
  bars: '<path d="M5.5 4v16M10 4v16M14.5 4v16M19 4v16" stroke-width="3"/>',
  camera: '<path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.5"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
  moon: '<path d="M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z"/>',
  contrast: '<circle cx="12" cy="12" r="8.5"/><path d="M12 3.5a8.5 8.5 0 0 0 0 17z" fill="currentColor"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  copy: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3"/>',
  trash: '<path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/>',
  enter: '<path d="M10 17l5-5-5-5M15 12H3"/><path d="M14 4h5a1 1 0 0 1 1 1v14a1 1 0 0 1-1 1h-5"/>',

  // ---- widgets ----
  pause: '<path d="M8 5v14M16 5v14"/>',
  stopwatch: '<circle cx="12" cy="14" r="8"/><path d="M12 10v4l2.5 1.5M12 2v4M10 2h4M18.5 7.5l1.5-1.5"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  flip_clock: '<rect x="7" y="2" width="10" height="6" rx="1.5"/><rect x="7" y="9" width="10" height="6" rx="1.5"/><rect x="7" y="16" width="10" height="6" rx="1.5"/><path d="M7 5h10M7 12h10M7 19h10"/>',
  calendar: '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M3 10h18M8 3v4M16 3v4"/>',
  ball: '<circle cx="12" cy="12" r="8.5"/><path d="M7.8 9.5a4.6 4.6 0 0 1 3.4-3.2"/>',
  // weather kinds (weather.describe in Python names them)
  clear: '<circle cx="12" cy="12" r="4"/><path d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4"/>',
  clear_night: '<path d="M20 14.5A8.5 8.5 0 1 1 9.5 4 6.5 6.5 0 0 0 20 14.5z"/>',
  partly: '<path d="M7.5 2.5v1.5M2.5 7.5H4M4 4l1 1M11 4l-1 1"/><path d="M4.6 10.6a3.5 3.5 0 0 1 6-4"/>' + CLOUD_LOW,
  partly_night: '<path d="M11 9.3A4.5 4.5 0 1 1 5.2 3.5 3.6 3.6 0 0 0 11 9.3z"/>' + CLOUD_LOW,
  cloudy: '<path d="M7 18h10a4 4 0 0 0 .5-8A6 6 0 0 0 6 11.5 3.3 3.3 0 0 0 7 18z"/>',
  rain: CLOUD_UP + '<path d="M8.5 18l-1 2.5M12.5 18l-1 2.5M16.5 18l-1 2.5"/>',
  snow: CLOUD_UP + '<path d="M8 18.5h.01M12 18.5h.01M16 18.5h.01M10 21h.01M14 21h.01"/>',
  storm: CLOUD_UP + '<path d="M13 15l-2.5 3.5h3L11 22"/>',
  fog: '<path d="M4 8h16M3 12h18M5 16h14M8 20h8"/>',
  link: '<path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1"/><path d="M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1"/>',
  unlink: '<path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1"/><path d="M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1"/><path d="M3 3l18 18"/>',

  // ---- element editor ----
  redo: '<path d="M15 14l5-5-5-5"/><path d="M20 9H9a5 5 0 0 0 0 10h4"/>',
  pinch: '<path d="M5 20c0-6.5 3-10.5 7-11.5"/><path d="M19 20c0-6.5-3-10.5-7-11.5"/><circle cx="12" cy="7" r="2.2" fill="currentColor"/>',
  tap: '<path d="M12 21v-9"/><circle cx="12" cy="9" r="3"/><path d="M12 2.5v1.5M5.5 9H4M20 9h-1.5M7.4 4.4l1 1M16.6 4.4l-1 1"/>',
  magnet: '<path d="M5 4h4v8a3 3 0 0 0 6 0V4h4v8a7 7 0 0 1-14 0z"/><path d="M5 8h4M15 8h4"/>',
  size_s: '<rect x="9" y="9" width="6" height="6" rx="1.5"/>',
  size_m: '<rect x="6.5" y="6.5" width="11" height="11" rx="2"/>',
  size_l: '<rect x="3.5" y="3.5" width="17" height="17" rx="2.5"/>',
  align_left: '<path d="M4 3v18"/><rect x="7" y="6" width="12" height="4" rx="1"/><rect x="7" y="14" width="8" height="4" rx="1"/>',
  align_hcenter: '<path d="M12 3v18"/><rect x="5" y="6" width="14" height="4" rx="1"/><rect x="8" y="14" width="8" height="4" rx="1"/>',
  align_right: '<path d="M20 3v18"/><rect x="5" y="6" width="12" height="4" rx="1"/><rect x="9" y="14" width="8" height="4" rx="1"/>',
  align_top: '<path d="M3 4h18"/><rect x="6" y="7" width="4" height="12" rx="1"/><rect x="14" y="7" width="4" height="8" rx="1"/>',
  align_vcenter: '<path d="M3 12h18"/><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="8" width="4" height="8" rx="1"/>',
  align_bottom: '<path d="M3 20h18"/><rect x="6" y="5" width="4" height="12" rx="1"/><rect x="14" y="9" width="4" height="8" rx="1"/>',
  distribute_h: '<path d="M4 3v18M20 3v18"/><rect x="9" y="8" width="6" height="8" rx="1"/>',
  distribute_v: '<path d="M3 4h18M3 20h18"/><rect x="8" y="9" width="8" height="6" rx="1"/>',
  arrange_row: '<rect x="2.5" y="9" width="5" height="6" rx="1"/><rect x="9.5" y="9" width="5" height="6" rx="1"/><rect x="16.5" y="9" width="5" height="6" rx="1"/>',
  same_size: '<rect x="3" y="7" width="8" height="10" rx="1"/><rect x="13" y="7" width="8" height="10" rx="1"/>',
  image: '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="2"/><path d="M21 16l-5-5-9 9"/>',
};

// Which icon an element shows when none is chosen, by its action.
function defaultElementIcon(action) {
  if (!action) return "star";
  if (action.type === "media") return action.key;
  return { keys: "keyboard", open_url: "globe", open: "launch", scene: "layers" }[action.type] || "star";
}

function iconSvg(name, extra = "") {
  const body = ICONS[name] || ICONS.star;
  return `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"
    stroke-linejoin="round" aria-hidden="true" focusable="false" ${extra}>${body}</svg>`;
}
