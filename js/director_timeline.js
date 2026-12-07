/**
 * Difforum · Director - multi-track timeline editor
 * ==================================================
 * Scenes (prompt + mood), Camera (visual move picker) and Energy (denoise
 * curve) on one timeline, with an animated camera preview computed by the
 * same Python engine that renders (POST /difforum/preview).
 *
 * The node's hidden `timeline` STRING widget stays the source of truth, so
 * workflows serialise exactly as ComfyUI expects.
 */

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_ID = "Difforum_Director";
const SETUP_ID = "Difforum_Setup";

// Fallback catalogue, replaced by GET /difforum/catalog when the server answers.
let CATALOG = {
    moves: [
        "still", "zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "pan_down",
        "roll_cw", "roll_ccw", "dolly_in", "dolly_out", "orbit_left", "orbit_right",
        "tilt_up", "tilt_down", "rise", "crane_up", "dolly_zoom", "spiral", "vortex",
        "sway", "breathe", "drift", "handheld", "shake", "free",
    ].map((id) => ({ id, label: id.replace(/_/g, " "), group: "basic", hint: "", depth: false })),
    moods: [
        { id: "calm", color: "#5f86a8", strength: 0.44 },
        { id: "build", color: "#d7a443", strength: 0.52 },
        { id: "tense", color: "#d9652b", strength: 0.57 },
        { id: "climax", color: "#b8436b", strength: 0.63 },
        { id: "resolve", color: "#6f8f4e", strength: 0.44 },
        { id: "dream", color: "#8a79b8", strength: 0.48 },
    ],
    easings: ["linear", "ease_in", "ease_out", "ease_in_out", "step"],
    reactions: [{ id: "none", hint: "" }, { id: "beat_pulse", hint: "" }, { id: "onset_shake", hint: "" },
                { id: "bass_speed", hint: "" }, { id: "mid_sway", hint: "" }],
};
let catalogLoaded = null;
function loadCatalog() {
    if (!catalogLoaded) {
        catalogLoaded = api.fetchApi("/difforum/catalog")
            .then((r) => (r.ok ? r.json() : null))
            .then((c) => { if (c && c.moves) CATALOG = c; })
            .catch(() => {});
    }
    return catalogLoaded;
}
const moodOf = (id) => CATALOG.moods.find((m) => m.id === id) || CATALOG.moods[0];
const moveOf = (id) => CATALOG.moves.find((m) => m.id === id) || CATALOG.moves[0];

const LENSES = [[0, "auto (mood)"], [16, "16° ultra tele"], [24, "24° tele"], [32, "32° long"],
                [40, "40° normal"], [50, "50° wide"], [65, "65° very wide"], [85, "85° ultra wide"],
                [110, "110° fisheye"]];
const REACT_LABEL = { none: "no audio", beat_pulse: "pulse on beat", onset_shake: "shake on hits",
                      bass_speed: "bass drives speed", mid_sway: "mids rock roll" };

// ---------------------------------------------------------------------------
// move glyphs (drawn, so they scale and theme cleanly)
// ---------------------------------------------------------------------------
function arrow(ctx, x0, y0, x1, y1, h = 4) {
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
    const a = Math.atan2(y1 - y0, x1 - x0);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x1 - h * Math.cos(a - 0.5), y1 - h * Math.sin(a - 0.5));
    ctx.moveTo(x1, y1);
    ctx.lineTo(x1 - h * Math.cos(a + 0.5), y1 - h * Math.sin(a + 0.5));
    ctx.stroke();
}
function arc(ctx, cx, cy, r, a0, a1, head = true) {
    ctx.beginPath(); ctx.arc(cx, cy, r, a0, a1, a1 < a0); ctx.stroke();
    if (!head) return;
    const ex = cx + r * Math.cos(a1), ey = cy + r * Math.sin(a1);
    const t = a1 + (a1 > a0 ? Math.PI / 2 : -Math.PI / 2);
    arrow(ctx, ex - 2 * Math.cos(t), ey - 2 * Math.sin(t), ex, ey, 4);
}
function drawGlyph(ctx, id, x, y, s, color) {
    ctx.save();
    ctx.translate(x, y);
    ctx.scale(s / 24, s / 24);
    ctx.strokeStyle = color; ctx.fillStyle = color;
    ctx.lineWidth = 1.8; ctx.lineCap = "round"; ctx.lineJoin = "round";
    const R = (w, h) => ctx.strokeRect(12 - w / 2, 12 - h / 2, w, h);
    switch (id) {
        case "still": R(14, 10); ctx.beginPath(); ctx.arc(12, 12, 1.5, 0, 7); ctx.fill(); break;
        case "zoom_in": R(18, 13); R(8, 6); arrow(ctx, 5, 6, 8, 9, 3); arrow(ctx, 19, 18, 16, 15, 3); break;
        case "zoom_out": R(8, 6); R(18, 13); arrow(ctx, 8, 9, 4, 5, 3); arrow(ctx, 16, 15, 20, 19, 3); break;
        case "pan_left": R(12, 10); arrow(ctx, 20, 12, 3, 12); break;
        case "pan_right": R(12, 10); arrow(ctx, 4, 12, 21, 12); break;
        case "pan_up": R(12, 10); arrow(ctx, 12, 21, 12, 3); break;
        case "pan_down": R(12, 10); arrow(ctx, 12, 3, 12, 21); break;
        case "roll_cw": arc(ctx, 12, 12, 8, -2.4, 1.6); break;
        case "roll_ccw": arc(ctx, 12, 12, 8, 1.6, -2.4); break;
        case "dolly_in":
            ctx.beginPath(); ctx.moveTo(3, 20); ctx.lineTo(10, 9); ctx.moveTo(21, 20); ctx.lineTo(14, 9); ctx.stroke();
            arrow(ctx, 12, 21, 12, 7); break;
        case "dolly_out":
            ctx.beginPath(); ctx.moveTo(3, 20); ctx.lineTo(10, 9); ctx.moveTo(21, 20); ctx.lineTo(14, 9); ctx.stroke();
            arrow(ctx, 12, 8, 12, 21); break;
        case "orbit_left":
            ctx.beginPath(); ctx.ellipse(12, 13, 9, 4, 0, 0, 7); ctx.stroke();
            ctx.beginPath(); ctx.arc(12, 9, 2.4, 0, 7); ctx.fill(); arrow(ctx, 8, 17, 4, 15, 3); break;
        case "orbit_right":
            ctx.beginPath(); ctx.ellipse(12, 13, 9, 4, 0, 0, 7); ctx.stroke();
            ctx.beginPath(); ctx.arc(12, 9, 2.4, 0, 7); ctx.fill(); arrow(ctx, 16, 17, 20, 15, 3); break;
        case "tilt_up": arc(ctx, 6, 12, 10, 0.7, -0.7); break;
        case "tilt_down": arc(ctx, 6, 12, 10, -0.7, 0.7); break;
        case "rise": case "crane_up":
            ctx.beginPath(); ctx.moveTo(4, 21); ctx.lineTo(20, 21); ctx.stroke();
            arrow(ctx, 12, 19, 12, 4);
            if (id === "crane_up") arc(ctx, 12, 8, 5, -0.2, 1.2); break;
        case "dolly_zoom":
            ctx.beginPath(); ctx.moveTo(3, 5); ctx.lineTo(12, 12); ctx.lineTo(3, 19); ctx.stroke();
            ctx.beginPath(); ctx.moveTo(21, 8); ctx.lineTo(14, 12); ctx.lineTo(21, 16); ctx.stroke(); break;
        case "spiral": case "vortex": {
            ctx.beginPath();
            for (let t = 0; t < 12.5; t += 0.2) {
                const r = 1 + t * 0.75, px = 12 + r * Math.cos(t), py = 12 + r * Math.sin(t);
                t === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
            }
            ctx.stroke();
            if (id === "vortex") arrow(ctx, 17, 17, 21, 21, 3); else arrow(ctx, 16, 8, 13, 11, 3);
            break;
        }
        case "sway": arc(ctx, 12, 24, 14, -2.2, -0.9); arc(ctx, 12, 24, 14, -0.9, -2.2); break;
        case "breathe": R(16, 11); ctx.setLineDash([2, 2]); R(10, 7); ctx.setLineDash([]); break;
        case "drift":
            ctx.beginPath(); ctx.moveTo(3, 14);
            ctx.bezierCurveTo(8, 4, 12, 22, 21, 9); ctx.stroke(); break;
        case "handheld":
            ctx.beginPath(); ctx.moveTo(3, 12);
            for (let i = 1; i <= 9; i++) ctx.lineTo(3 + i * 2, 12 + (i % 2 ? -2 : 2) * (i % 3 ? 0.6 : 1));
            ctx.stroke(); break;
        case "shake":
            ctx.beginPath(); ctx.moveTo(3, 12);
            for (let i = 1; i <= 9; i++) ctx.lineTo(3 + i * 2, 12 + (i % 2 ? -5 : 5));
            ctx.stroke(); break;
        case "free":
            ctx.setLineDash([2, 2]); R(18, 13); ctx.setLineDash([]);
            ctx.save(); ctx.translate(13.5, 11); ctx.rotate(0.3); ctx.strokeRect(-5.5, -4, 11, 8); ctx.restore();
            break;
        default: R(14, 10);
    }
    ctx.restore();
}

// ---------------------------------------------------------------------------
// styles
// ---------------------------------------------------------------------------
function injectStyles() {
    if (document.getElementById("dfx-css")) return;
    const el = document.createElement("style");
    el.id = "dfx-css";
    el.textContent = `
.dfx { --bg:#15120f; --panel:#1d1915; --line:#2f2822; --txt:#e9e1d3; --dim:#8c8173; --acc:#5b93d6;
  font: 11px/1.3 -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif; color: var(--txt);
  background: var(--bg); border-radius: 4px; display: flex; flex-direction: column; height: 100%;
  box-sizing: border-box; overflow: hidden; pointer-events: none; user-select: none; }
.dfx > * { pointer-events: auto; }
.dfx-bar { display: flex; align-items: center; gap: 6px; padding: 6px 8px; background: var(--panel);
  border-bottom: 1px solid var(--line); }
.dfx-btn { background: #26201a; border: 1px solid #3a3129; color: var(--txt); border-radius: 5px;
  padding: 3px 9px; cursor: pointer; font: inherit; white-space: nowrap; }
.dfx-btn:hover { background: #302820; }
.dfx-btn.on, .dfx-btn.pri { background: #1c2a3d; border-color: var(--acc); color: #cfe0f5; }
.dfx-time { font-family: "JetBrains Mono", "SF Mono", Menlo, ui-monospace, monospace; font-variant-numeric: tabular-nums; color: var(--dim); min-width: 96px; }
.dfx-sp { flex: 1; }
.dfx-main { display: flex; gap: 0; flex: 0 0 250px; }
.dfx-prev { width: 38%; min-width: 180px; max-width: 320px; padding: 8px; box-sizing: border-box;
  border-right: 1px solid var(--line); display: flex; flex-direction: column; gap: 6px; }
.dfx-prev canvas { width: 100%; background: #0d0b09; border-radius: 3px; }
.dfx-cap { color: var(--dim); font-size: 10px; min-height: 26px; overflow: hidden; }
.dfx-tl { flex: 1; position: relative; }
.dfx-tl canvas { position: absolute; inset: 0; width: 100%; height: 100%; cursor: default; }
.dfx-ins { border-top: 1px solid var(--line); background: var(--panel); padding: 8px; display: flex; flex: 1 1 auto;
  flex-direction: column; gap: 7px; min-height: 84px; overflow-y: auto; }
.dfx-row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.dfx-lbl { color: var(--dim); font-size: 10px; text-transform: uppercase; letter-spacing: .05em; }
.dfx-chip { padding: 3px 9px; border-radius: 12px; cursor: pointer; border: 1px solid transparent;
  font-size: 10px; color: #fff; opacity: .55; }
.dfx-chip.on { opacity: 1; border-color: #f6ead6; }
.dfx-moves { display: grid; grid-template-columns: repeat(auto-fill, minmax(58px, 1fr)); gap: 3px; width: 100%; }
.dfx-mv { display: flex; flex-direction: column; align-items: center; gap: 1px; padding: 3px 2px;
  border-radius: 4px; background: #201b16; border: 1px solid #2f2822; cursor: pointer; position: relative; }
.dfx-mv:hover { background: #2a231c; }
.dfx-mv.on { border-color: var(--acc); background: #1c2a3d; }
.dfx-mv span { font-size: 9px; color: #cbbfae; text-align: center; }
.dfx-mv i { position: absolute; top: 2px; right: 4px; font-style: normal; font-size: 8px; color: #5b93d6; }
.dfx-grp { font-size: 9px; color: var(--dim); grid-column: 1 / -1; margin-top: 2px; }
.dfx-sl { display: flex; align-items: center; gap: 6px; min-width: 150px; flex: 1; }
.dfx-sl input[type=range] { flex: 1; accent-color: var(--acc); }
.dfx-sl .dfx-lbl { white-space: nowrap; }
.dfx-sl b { font-weight: 500; min-width: 38px; text-align: right; font-variant-numeric: tabular-nums; }
.dfx select, .dfx textarea { background: #201b16; color: var(--txt); border: 1px solid #3a3129;
  border-radius: 5px; padding: 3px 6px; font: inherit; }
.dfx textarea { width: 100%; box-sizing: border-box; resize: vertical; min-height: 44px; user-select: text; }
.dfx-warn { color: #5b93d6; font-size: 10px; padding: 0 8px 6px; }
.dfx-hint { color: var(--dim); font-size: 10px; }
.dfx-head b { font-weight: 600; font-size: 12px; }
`;
    document.head.appendChild(el);
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
};
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

// 2x3 affines as [a00 a01 a02 a10 a11 a12]
const IDENT = [1, 0, 0, 0, 1, 0];
const amul = (p, q) => [p[0] * q[0] + p[1] * q[3], p[0] * q[1] + p[1] * q[4], p[0] * q[2] + p[1] * q[5] + p[2],
                        p[3] * q[0] + p[4] * q[3], p[3] * q[1] + p[4] * q[4], p[3] * q[2] + p[4] * q[5] + p[5]];
const ainv = (m) => {
    const d = m[0] * m[4] - m[1] * m[3] || 1e-9;
    return [m[4] / d, -m[1] / d, (m[1] * m[5] - m[4] * m[2]) / d,
            -m[3] / d, m[0] / d, (m[3] * m[2] - m[0] * m[5]) / d];
};
/** Same curve as the renderer (core/schedule.py). */
function easeAt(u, mode) {
    if (u <= 0) return 0;
    if (u >= 1) return 1;
    if (mode === "linear") return u;
    if (mode === "ease_in") return u * u;
    if (mode === "ease_out") return 1 - (1 - u) * (1 - u);
    if (mode === "step") return 0;
    return u * u * (3 - 2 * u);
}
/** A free pose at progress u, in pixels (mirrors core/direction.py pose_matrix). */
function poseMatrix(c, u, w, h, k = 1) {
    const cx = (w - 1) / 2, cy = (h - 1) / 2;
    const s = Math.pow(Math.max(1e-6, Math.pow(c.zoom ?? 1, k)), u);
    const a = ((c.roll || 0) * k * u * Math.PI) / 180;
    const ca = Math.cos(a) * s, sa = Math.sin(a) * s;
    const tx = (c.dx || 0) * k * w * u, ty = (c.dy || 0) * k * h * u;
    return [ca, -sa, cx + tx - ca * cx + sa * cy, sa, ca, cy + ty - sa * cx - ca * cy];
}

function emptyTimeline() {
    return { version: 2, scenes: [], camera: [], keys: [], energy: [], guidance: [] };
}
function normalise(v) {
    if (Array.isArray(v)) {               // 0.x list -> v2
        const t = emptyTimeline();
        for (const s of v) {
            const start = s.frame_start ?? s.start ?? 0;
            t.scenes.push({ start, mood: s.mood || "calm", prompt: s.prompt || "" });
            t.camera.push({ start, move: s.camera || "still", speed: 1, intensity: 1,
                            lens: s.lens || 0, ease: s.ease || "ease_in_out", react: "none" });
        }
        return t;
    }
    const t = Object.assign(emptyTimeline(), v || {});
    for (const k of ["scenes", "camera", "keys", "energy", "guidance"]) if (!Array.isArray(t[k])) t[k] = [];
    t.scenes = t.scenes.map((s) => ({ start: 0, mood: "calm", prompt: "", ...s }));
    t.camera = t.camera.map((c) => ({ start: 0, move: "still", speed: 1, intensity: 1, lens: 0,
                                      ease: "ease_in_out", react: "none", ...c }));
    t.keys = t.keys.map((k) => ({ start: 0, label: "", ...k }));
    return t;
}

/** frames / fps / size: read the upstream Setup node when there is one. */
function readSetup(node) {
    const out = { frames: 120, fps: 24, width: 768, height: 432, known: false };
    try {
        const slot = node.inputs?.findIndex((i) => i.name === "params") ?? -1;
        const src = slot >= 0 && node.getInputNode ? node.getInputNode(slot) : null;
        if (src && src.type === SETUP_ID) {
            const w = (n) => src.widgets?.find((x) => x.name === n)?.value;
            let fps = Number(w("fps") ?? 24);
            const target = String(w("target") ?? "");
            if (target.startsWith("MiniMax")) fps = 24;
            const dur = Number(w("duration") ?? 5);
            out.fps = fps;
            out.frames = Math.max(1, Math.round(w("duration_mode") === "frames" ? dur : dur * fps));
            const le = Number(w("long_edge") ?? 768);
            const asp = String(w("aspect") ?? "16:9");
            const m = asp.match(/([\d.]+):([\d.]+)/);
            const [aw, ah] = m ? [Number(m[1]), Number(m[2])] : [16, 9];
            out.width = aw >= ah ? le : Math.round(le * aw / ah);
            out.height = aw >= ah ? Math.round(le * ah / aw) : le;
            out.known = true;
        }
    } catch (_) { /* graph not ready */ }
    return out;
}

// ---------------------------------------------------------------------------
// previz only: mute the render outputs, keep the Animatic / Storyboard
// ---------------------------------------------------------------------------
const PREVIZ_TYPES = new Set(["Difforum_Animatic", "Difforum_Storyboard", "Difforum_SchedulePlot"]);
const graphNodes = () => app.graph?._nodes || app.graph?.nodes || [];
const isOutput = (n) => !!(n.constructor?.nodeData?.output_node);
function feedsFromPreviz(n) {
    const seen = new Set(), stack = [n];
    while (stack.length) {
        const cur = stack.pop();
        if (!cur || seen.has(cur.id)) continue;
        seen.add(cur.id);
        if (cur !== n && PREVIZ_TYPES.has(cur.type)) return true;
        for (let i = 0; i < (cur.inputs?.length || 0); i++) {
            try { stack.push(cur.getInputNode?.(i)); } catch (_) { /* dangling link */ }
        }
    }
    return false;
}
function previzOn(node) { return Array.isArray(node.properties?.difforum_previz_muted); }
function setPreviz(node, on) {
    node.properties = node.properties || {};
    if (on) {
        const muted = [];
        for (const n of graphNodes()) {
            if (!isOutput(n) || n.mode !== 0 || PREVIZ_TYPES.has(n.type) || feedsFromPreviz(n)) continue;
            n.mode = 2; muted.push(n.id);
        }
        node.properties.difforum_previz_muted = muted;
    } else {
        const ids = new Set(node.properties.difforum_previz_muted || []);
        for (const n of graphNodes()) if (ids.has(n.id) && n.mode === 2) n.mode = 0;
        delete node.properties.difforum_previz_muted;
    }
    app.graph?.setDirtyCanvas?.(true, true);
}

// ---------------------------------------------------------------------------
// the editor
// ---------------------------------------------------------------------------
function buildEditor(node, tw) {
    let tl = emptyTimeline();
    let setup = readSetup(node);
    let sel = null;                 // {track:"scenes"|"camera", i} | {track:"energy", i}
    let drag = null;
    let playing = false, playhead = 0, lastT = 0;
    let preview = null, previewErr = "";
    let previewTimer = null;

    const root = el("div", "dfx");
    // toolbar
    const bar = el("div", "dfx-bar");
    const playBtn = el("button", "dfx-btn", "▶");
    const time = el("span", "dfx-time", "");
    const addScene = el("button", "dfx-btn", "+ Scene");
    const addCam = el("button", "dfx-btn", "+ Camera");
    const autoE = el("button", "dfx-btn", "Energy: auto");
    const addKeyBtn = el("button", "dfx-btn", "+ Key");
    const fitBtn = el("button", "dfx-btn", "Fit");
    const previzBtn = el("button", "dfx-btn", "Previz only");
    const del = el("button", "dfx-btn", "Delete");
    addKeyBtn.title = "Mark a key moment at the playhead (Keyframe Images / Animatic / Feedback Sampler use them)";
    fitBtn.title = "Show the whole shot (mouse wheel zooms the timeline, shift+wheel scrolls it)";
    previzBtn.title = "Mute every output except the Animatic / Storyboard, so Queue renders only the previz";
    const scriptBtn = el("button", "dfx-btn", "Script");
    scriptBtn.title = "Edit the whole timeline as text: one line per frame range (0-35 | mood | camera | prompt | sound: ...)";
    bar.append(playBtn, time, el("span", "dfx-sp"), addScene, addCam, addKeyBtn, autoE, fitBtn, scriptBtn, previzBtn, del);
    for (const b of [playBtn, addScene, addCam, addKeyBtn, autoE, fitBtn, scriptBtn, previzBtn, del]) b.type = "button";

    // preview + tracks
    const main = el("div", "dfx-main");
    const prev = el("div", "dfx-prev");
    const pc = el("canvas");
    const cap = el("div", "dfx-cap");
    prev.append(pc, cap);
    const tlBox = el("div", "dfx-tl");
    const tc = el("canvas");
    tlBox.append(tc);
    main.append(prev, tlBox);

    const warn = el("div", "dfx-warn");
    const ins = el("div", "dfx-ins");
    root.append(bar, main, warn, ins);

    // ---- pinned pictures (sent back by the node after a run) -------------
    const thumbs = new Map();           // frame -> HTMLImageElement
    function setThumbs(list) {
        thumbs.clear();
        for (const t of list || []) {
            const im = new Image();
            im.onload = () => draw();
            im.src = t.src;
            thumbs.set(t.frame, im);
        }
        draw();
    }
    const thumbAt = (f) => { const im = thumbs.get(f); return im && im.complete && im.width ? im : null; };

    /** The pictures the Director will pin, with their frames: the last run's, or
     *  (before any run) whatever the linked image nodes are showing. */
    function pictures() {
        let imgs = [...thumbs.entries()].sort((a, b) => a[0] - b[0]).map((e) => e[1]);
        if (!imgs.length) {
            for (const name of ["images", "image_1", "image_2", "image_3", "image_4", "image_5", "image_6"]) {
                const slot = node.inputs?.findIndex((i) => i.name === name) ?? -1;
                if (slot < 0 || node.inputs[slot].link == null) continue;
                const src = node.getInputNode ? node.getInputNode(slot) : null;
                for (const im of src?.imgs || []) imgs.push(im);
            }
        }
        imgs = imgs.filter((im) => im && im.complete && (im.naturalWidth || im.width));
        if (!imgs.length) return [];
        const at = String(node.widgets?.find((x) => x.name === "images_at")?.value || "scene starts");
        let frames;
        if (at.startsWith("scene") && tl.scenes.length) frames = tl.scenes.map((x) => x.start);
        else if (at.startsWith("Keys") && tl.keys.length) frames = tl.keys.map((x) => x.start);
        else frames = imgs.map((_, i) => Math.round((i * (N() - 1)) / Math.max(1, imgs.length - 1)));
        const n = Math.min(frames.length, imgs.length);
        return frames.slice(0, n).map((f, i) => ({ frame: clamp(f, 0, N() - 1), img: imgs[i] }));
    }

    // ---- camera path at a frame (server preview, or the pose being dragged) ----
    let gz = null;                      // preview drag in progress
    let live = -1;                      // camera block edited since the last server preview
    let liveRev = 0;
    const camScale = () => Number(node.widgets?.find((x) => x.name === "camera_scale")?.value ?? 1) || 1;
    function serverAffine(f) {
        if (!preview?.affines?.length) return IDENT;
        let best = preview.affines[0];
        for (const row of preview.affines) { if (row[0] <= f) best = row; else break; }
        return best.slice(1);
    }
    function cameraAt(f) {
        const c = live >= 0 ? tl.camera[live] : null;
        if (c && c.move === "free" && f >= c.start && f < blockEnd(tl.camera, live)) {
            const first = Math.max(c.start, 1), steps = blockEnd(tl.camera, live) - first;
            if (steps > 0 && f >= first) {
                const u = easeAt((f - first + 1) / steps, c.ease || "ease_in_out");
                return amul(poseMatrix(c, u, setup.width, setup.height, camScale()), serverAffine(first - 1));
            }
        }
        return serverAffine(f);
    }
    const camIndexAt = (f) => { let i = -1; tl.camera.forEach((c, k) => { if (c.start <= f) i = k; }); return i; };
    const freeAt = (f) => { const i = camIndexAt(f); return i >= 0 && tl.camera[i].move === "free" ? i : -1; };
    /** Show the framing a free block ends on: that is what dragging edits. */
    function editFree(i) {
        live = i; liveRev++;
        sel = { track: "camera", i };
        playing = false; playBtn.classList.remove("on");
        playhead = clamp(blockEnd(tl.camera, i) - 1, 0, N() - 1);
    }

    // ---- data -----------------------------------------------------------
    function load() {
        try { tl = normalise(JSON.parse(tw.value || "{}")); } catch { tl = emptyTimeline(); }
        sortAll();
    }
    function sortAll() {
        tl.scenes.sort((a, b) => a.start - b.start);
        tl.camera.sort((a, b) => a.start - b.start);
        tl.keys.sort((a, b) => a.start - b.start);
        tl.energy.sort((a, b) => a[0] - b[0]);
    }
    function save() {
        sortAll();
        tw.value = JSON.stringify(tl);
        if (tw.callback) try { tw.callback(tw.value); } catch (_) { /* noop */ }
        node.setDirtyCanvas?.(true, true);
        schedulePreview();
    }
    const N = () => setup.frames;
    const secs = (f) => (f / setup.fps).toFixed(2) + "s";

    function schedulePreview() {
        clearTimeout(previewTimer);
        previewTimer = setTimeout(fetchPreview, 220);
    }
    async function fetchPreview() {
        const w = (n) => node.widgets?.find((x) => x.name === n)?.value;
        const rev = liveRev;
        try {
            const r = await api.fetchApi("/difforum/preview", {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    timeline: tl, frames: N(), fps: setup.fps, width: setup.width, height: setup.height,
                    mode: w("camera_mode"), transition: w("transition"), camera_scale: w("camera_scale"),
                    energy_bias: w("energy_bias"), variation: w("variation"), variation_seed: w("variation_seed"),
                }),
            });
            const j = await r.json();
            if (j.error) { previewErr = j.error; } else { preview = j; previewErr = ""; if (!gz && rev === liveRev) live = -1; }
        } catch (e) { previewErr = "preview offline (server restart needed?)"; }
        warn.textContent = [extNote(), previewErr || (preview?.warnings || []).map((x) => "⚠ " + x).join("   ")]
            .filter(Boolean).join("   ");
        draw();
    }
    function extNote() {
        const inp = node.inputs?.find((i) => i.name === "timeline_in");
        if (!inp || inp.link == null) return "";
        const mode = String(node.widgets?.find((x) => x.name === "external")?.value || "replace");
        const what = mode.startsWith("text") ? "scenes and keys come from it, your camera stays"
            : mode.startsWith("camera") ? "the camera comes from it, your scenes stay"
            : mode.startsWith("add") ? "its beats are added; it wins on the same frame"
            : "it replaces this timeline";
        return "⇢ timeline_in connected: " + what + ". The editor shows the last run.";
    }

    // ---- geometry --------------------------------------------------------
    const RULER = 18, LANE = 34, KEYS = 20, PAD = 8;
    let tlH = 160;
    const lanes = () => ({
        scenes: [RULER + 4, LANE],
        camera: [RULER + 8 + LANE, LANE],
        keys: [RULER + 12 + 2 * LANE, KEYS],
        energy: [RULER + 16 + 2 * LANE + KEYS, Math.max(40, tlH - (RULER + 16 + 2 * LANE + KEYS) - 6)],
    });
    // visible window [v0, v1) in frames: wheel zooms, shift+wheel scrolls (long shots)
    let v0 = 0, vSpan = 0;                     // vSpan 0 = whole shot
    const span = () => (vSpan > 0 ? Math.min(vSpan, N()) : N());
    function clampView() {
        const s = span();
        if (s >= N()) { vSpan = 0; v0 = 0; return; }
        v0 = clamp(v0, 0, N() - s);
    }
    function fx(frame, W) { return PAD + ((frame - v0) / Math.max(1, span())) * (W - 2 * PAD); }
    function frameAt(x, W) { return clamp(Math.round(v0 + ((x - PAD) / (W - 2 * PAD)) * span()), 0, N() - 1); }
    function blockEnd(list, i) { return i + 1 < list.length ? list[i + 1].start : N(); }
    function energyCurve() {
        if (tl.energy.length) return tl.energy;
        if (preview?.strength) {
            const st = preview.strength_step || 1;
            return preview.strength.map((v, k) => [k * st, v]);
        }
        return tl.scenes.map((s) => [s.start, moodOf(s.mood).strength ?? 0.5]);
    }

    // ---- drawing ---------------------------------------------------------
    function sizeCanvas(c) {
        const dpr = window.devicePixelRatio || 1;
        const r = c.getBoundingClientRect();
        const w = Math.max(10, Math.round(r.width * dpr)), h = Math.max(10, Math.round(r.height * dpr));
        if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
        const ctx = c.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        return [ctx, r.width, r.height];
    }

    function drawTracks() {
        const [ctx, W, H] = sizeCanvas(tc);
        tlH = H;
        ctx.clearRect(0, 0, W, H);
        const L = lanes();
        // ruler
        ctx.fillStyle = "#1b1712"; ctx.fillRect(0, 0, W, RULER);
        ctx.fillStyle = "#7d7265"; ctx.font = "9px ui-monospace, Menlo, monospace";
        clampView();
        const visS = span() / setup.fps;
        const pxPerS = (W - 2 * PAD) / Math.max(1e-6, visS);
        const stepS = [0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120].find((st) => st * pxPerS >= 46) || 300;
        const s0 = Math.ceil(v0 / setup.fps / stepS) * stepS;
        for (let s = s0; s * setup.fps <= v0 + span() + 1e-6; s += stepS) {
            const x = fx(s * setup.fps, W);
            ctx.fillRect(x, RULER - 6, 1, 6);
            const lab = s >= 60 ? `${Math.floor(s / 60)}:${String(+(s % 60).toFixed(2)).padStart(2, "0")}` :
                        (s % 1 ? +s.toFixed(2) + "s" : s + "s");
            ctx.fillText(lab, x + 2, 11);
        }
        if (vSpan > 0) {                      // mini-map of the visible window
            ctx.fillStyle = "#5b93d655";
            ctx.fillRect(PAD + (v0 / N()) * (W - 2 * PAD), RULER - 2, (span() / N()) * (W - 2 * PAD), 2);
        }
        ctx.save();
        ctx.beginPath(); ctx.rect(PAD, RULER, W - 2 * PAD, H - RULER); ctx.clip();
        // lane backgrounds + labels
        for (const [name, [y, h]] of Object.entries(L)) {
            ctx.fillStyle = "#18140f"; ctx.fillRect(PAD, y, W - 2 * PAD, h);
            if (name === "energy" || !tl[name]?.length) {
                ctx.fillStyle = "#5a5047"; ctx.font = "9px ui-monospace, Menlo, monospace";
                ctx.fillText(name === "energy" ? "ENERGY (denoise)" :
                             name === "keys" ? "KEYS · click to mark a key moment" :
                             `${name.toUpperCase()} · double-click to add`,
                             PAD + 4, name === "energy" ? y + h - 4 : y + h / 2 + 3);
            }
        }
        // scenes
        tl.scenes.forEach((s, i) => {
            const [y, h] = L.scenes;
            const x0 = fx(s.start, W), x1 = fx(blockEnd(tl.scenes, i), W);
            const m = moodOf(s.mood);
            ctx.fillStyle = m.color + "cc";
            roundRect(ctx, x0 + 1, y + 2, Math.max(4, x1 - x0 - 2), h - 4, 5, true);
            if (sel?.track === "scenes" && sel.i === i) outline(ctx, x0 + 1, y + 2, x1 - x0 - 2, h - 4);
            const th = thumbAt(s.start);
            const tx = th ? Math.min(Math.round((h - 6) * (th.width / Math.max(1, th.height))), 60) + 6 : 0;
            if (th && x1 - x0 > tx + 10) {
                ctx.drawImage(th, x0 + 4, y + 3, tx - 6, h - 6);
            }
            const lx = th && x1 - x0 > tx + 10 ? tx : 0;
            ctx.fillStyle = "#fff"; ctx.font = "600 10px sans-serif";
            clipText(ctx, s.prompt || "(empty prompt)", x0 + 6 + lx, y + 15, x1 - x0 - 12 - lx);
            ctx.fillStyle = "#ffffffaa"; ctx.font = "9px sans-serif";
            clipText(ctx, s.mood + (s.sound ? "  ♪ " + s.sound : ""), x0 + 6 + lx, y + 27, x1 - x0 - 12 - lx);
            grip(ctx, x0, y, h);
        });
        // pictures pinned to moments that are not a scene start (Keys markers, spread evenly)
        for (const [f, im] of thumbs) {
            if (tl.scenes.some((s) => s.start === f) || !im.complete) continue;
            const [y, h] = L.keys;
            const tw2 = Math.round(h * (im.width / Math.max(1, im.height)));
            ctx.drawImage(im, fx(f, W) - tw2 / 2, y, tw2, h);
        }
        // camera
        tl.camera.forEach((c, i) => {
            const [y, h] = L.camera;
            const x0 = fx(c.start, W), x1 = fx(blockEnd(tl.camera, i), W);
            const mv = moveOf(c.move);
            ctx.fillStyle = mv.depth ? "#3d2c18" : "#2a2420";
            roundRect(ctx, x0 + 1, y + 2, Math.max(4, x1 - x0 - 2), h - 4, 5, true);
            if (sel?.track === "camera" && sel.i === i) outline(ctx, x0 + 1, y + 2, x1 - x0 - 2, h - 4);
            drawGlyph(ctx, c.move, x0 + 5, y + 6, 22, "#efe6d6");
            ctx.fillStyle = "#efe6d6"; ctx.font = "600 10px sans-serif";
            clipText(ctx, mv.label, x0 + 31, y + 15, x1 - x0 - 36);
            ctx.fillStyle = "#ffffff88"; ctx.font = "9px sans-serif";
            const head = c.move === "free"
                ? `to ${(+(c.zoom ?? 1)).toFixed(2)}x  ${Math.round((c.dx || 0) * 100)},${Math.round((c.dy || 0) * 100)}%  ${Math.round(c.roll || 0)}°`
                : `x${(+c.speed).toFixed(2)}`;
            const sub = `${head} · ${c.ease.replace(/_/g, " ")}` +
                        (c.react && c.react !== "none" ? " · ♪" : "");
            clipText(ctx, sub, x0 + 31, y + 27, x1 - x0 - 36);
            grip(ctx, x0, y, h);
        });
        // keys: point markers
        tl.keys.forEach((k, i) => {
            const [y, h] = L.keys;
            const x = fx(k.start, W), cy = y + h / 2;
            const on = sel?.track === "keys" && sel.i === i;
            ctx.strokeStyle = "#e5483a66"; ctx.beginPath(); ctx.moveTo(x, L.scenes[0]); ctx.lineTo(x, y); ctx.stroke();
            ctx.fillStyle = on ? "#fff" : "#e5483a";
            ctx.beginPath(); ctx.moveTo(x, cy - 6); ctx.lineTo(x + 6, cy); ctx.lineTo(x, cy + 6); ctx.lineTo(x - 6, cy);
            ctx.closePath(); ctx.fill();
            ctx.fillStyle = "#f5d0c8"; ctx.font = "9px sans-serif";
            const nx = i + 1 < tl.keys.length ? fx(tl.keys[i + 1].start, W) : W - PAD;
            clipText(ctx, k.label || `K${i + 1}`, x + 9, cy + 3, nx - x - 14);
        });
        // energy
        {
            const [y, h] = L.energy;
            const pts = energyCurve();
            const auto = !tl.energy.length;
            const vy = (v) => y + h - 4 - clamp(v, 0, 1) * (h - 8);
            ctx.strokeStyle = "#2c251e";
            for (const q of [0.25, 0.5, 0.75]) { ctx.beginPath(); ctx.moveTo(PAD, vy(q)); ctx.lineTo(W - PAD, vy(q)); ctx.stroke(); }
            if (pts.length) {
                ctx.strokeStyle = auto ? "#7d7265" : "#5b93d6";
                ctx.setLineDash(auto ? [4, 3] : []);
                ctx.lineWidth = 1.6;
                ctx.beginPath();
                ctx.moveTo(PAD, vy(pts[0][1]));
                for (const [f, v] of pts) ctx.lineTo(fx(f, W), vy(v));
                ctx.lineTo(W - PAD, vy(pts[pts.length - 1][1]));
                ctx.stroke();
                ctx.setLineDash([]); ctx.lineWidth = 1;
                if (!auto) tl.energy.forEach(([f, v], i) => {
                    ctx.fillStyle = sel?.track === "energy" && sel.i === i ? "#fff" : "#5b93d6";
                    ctx.beginPath(); ctx.arc(fx(f, W), vy(v), 4, 0, 7); ctx.fill();
                });
            }
            ctx.fillStyle = "#6a5f53"; ctx.font = "9px sans-serif";
            ctx.fillText(auto ? "auto from moods · click to draw" : "click: add · drag: move · alt-click: remove",
                         W - PAD - 190, y + 10);
        }
        ctx.restore();
        // playhead
        const px = fx(playhead, W);
        ctx.fillStyle = "#5b93d6"; ctx.fillRect(px, 0, 1.5, H);
        ctx.beginPath(); ctx.moveTo(px - 4, 0); ctx.lineTo(px + 5.5, 0); ctx.lineTo(px + 0.75, 6); ctx.fill();
    }

    function drawPreview() {
        const r = pc.getBoundingClientRect();
        pc.style.height = Math.round(r.width * (setup.height / setup.width)) + "px";
        const [ctx, W, H] = sizeCanvas(pc);
        ctx.fillStyle = "#0d0b09"; ctx.fillRect(0, 0, W, H);
        const sx = W / setup.width, sy = H / setup.height;
        // the "world": the pinned picture (or a grid of the first frame), carried by the camera
        let a = cameraAt(playhead);
        let pic = null;
        for (const p of pictures()) if (p.frame <= playhead) pic = p;
        if (pic) a = amul(a, ainv(cameraAt(pic.frame)));        // each pinned picture starts square
        // canvas = scale(view) . affine(camera)
        const dpr = window.devicePixelRatio || 1;
        ctx.save();
        ctx.setTransform(a[0] * sx * dpr, a[3] * sy * dpr, a[1] * sx * dpr,
                         a[4] * sy * dpr, a[2] * sx * dpr, a[5] * sy * dpr);
        const gw = setup.width, gh = setup.height;
        if (pic) {
            const iw = pic.img.naturalWidth || pic.img.width, ih = pic.img.naturalHeight || pic.img.height;
            const k = Math.max(gw / iw, gh / ih);
            ctx.save();
            ctx.beginPath(); ctx.rect(0, 0, gw, gh); ctx.clip();
            ctx.drawImage(pic.img, (gw - iw * k) / 2, (gh - ih * k) / 2, iw * k, ih * k);
            ctx.restore();
        } else {
            const g = ctx.createLinearGradient(0, 0, gw, gh);
            g.addColorStop(0, "#2b2118"); g.addColorStop(0.5, "#3a2a1c"); g.addColorStop(1, "#4a2e1a");
            ctx.fillStyle = g; ctx.fillRect(0, 0, gw, gh);
        }
        ctx.strokeStyle = pic ? "#ffffff14" : "#ffffff30"; ctx.lineWidth = Math.max(1, gw / 300);
        for (let i = 0; i <= 12; i++) {
            ctx.beginPath(); ctx.moveTo((i / 12) * gw, 0); ctx.lineTo((i / 12) * gw, gh); ctx.stroke();
            ctx.beginPath(); ctx.moveTo(0, (i / 12) * gh); ctx.lineTo(gw, (i / 12) * gh); ctx.stroke();
        }
        if (!pic) {
            ctx.strokeStyle = "#ffffffa0"; ctx.lineWidth = Math.max(1.5, gw / 200);
            ctx.beginPath(); ctx.arc(gw / 2, gh / 2, gh * 0.18, 0, 7); ctx.stroke();
        }
        ctx.restore();
        // frame guides
        ctx.strokeStyle = "#ffffff40"; ctx.strokeRect(0.5, 0.5, W - 1, H - 1);
        ctx.strokeStyle = "#ffffff18";
        ctx.beginPath(); ctx.moveTo(W / 3, 0); ctx.lineTo(W / 3, H); ctx.moveTo(2 * W / 3, 0); ctx.lineTo(2 * W / 3, H);
        ctx.moveTo(0, H / 3); ctx.lineTo(W, H / 3); ctx.moveTo(0, 2 * H / 3); ctx.lineTo(W, 2 * H / 3); ctx.stroke();

        const fi = freeAt(playhead);
        pc.style.cursor = fi >= 0 ? (gz ? "grabbing" : "grab") : "default";
        pc.title = fi >= 0 ? "Drag: move the frame · scroll: zoom · shift-drag: roll. The block ends on this framing."
            : "Double-click to turn the camera block under the playhead into a free pose you can drag";
        if (fi >= 0) {
            const t = "drag · scroll · shift-drag";
            ctx.font = "9px sans-serif";
            ctx.fillStyle = "#000000a0"; ctx.fillRect(4, H - 17, ctx.measureText(t).width + 8, 13);
            ctx.fillStyle = "#ffffffd0"; ctx.fillText(t, 8, H - 7);
        }

        const sc = [...tl.scenes].reverse().find((s) => s.start <= playhead);
        const cm = [...tl.camera].reverse().find((c) => c.start <= playhead);
        const near = tl.keys.find((k) => Math.abs(k.start - playhead) <= Math.max(2, setup.fps / 3));
        cap.textContent = (near ? `◆ ${near.label || "key"}  ·  ` : "") +
                          `${cm ? moveOf(cm.move).label : "still"} - ${sc ? sc.prompt : ""}`;
        time.textContent = `${secs(playhead)} / ${secs(N())}  (${playhead}f)`;
    }

    function roundRect(ctx, x, y, w, h, r, fill) {
        ctx.beginPath();
        ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
        ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
        fill ? ctx.fill() : ctx.stroke();
    }
    function outline(ctx, x, y, w, h) { ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5; roundRect(ctx, x, y, w, h, 5, false); ctx.lineWidth = 1; }
    function grip(ctx, x, y, h) { ctx.fillStyle = "#ffffff30"; ctx.fillRect(x + 1, y + 6, 3, h - 12); }
    function clipText(ctx, t, x, y, maxW) {
        if (maxW < 8) return;
        let s = String(t);
        while (s.length > 1 && ctx.measureText(s).width > maxW) s = s.slice(0, -2) + "…";
        ctx.fillText(s, x, y);
    }
    function draw() { drawTracks(); drawPreview(); }

    // ---- hit testing & mouse -------------------------------------------
    function hit(x, y, W) {
        const L = lanes();
        for (const track of ["scenes", "camera"]) {
            const [ly, lh] = L[track];
            if (y < ly || y > ly + lh) continue;
            const list = tl[track];
            for (let i = list.length - 1; i >= 0; i--) {
                const x0 = fx(list[i].start, W), x1 = fx(blockEnd(list, i), W);
                if (x >= x0 && x <= x1) return { track, i, edge: x - x0 < 7 && i > 0 };
            }
            return { track, i: -1 };
        }
        const [ky, kh] = L.keys;
        if (y >= ky && y <= ky + kh) {
            for (let i = tl.keys.length - 1; i >= 0; i--) {
                if (Math.abs(fx(tl.keys[i].start, W) - x) < 7) return { track: "keys", i };
            }
            return { track: "keys", i: -1 };
        }
        const [ey, eh] = L.energy;
        if (y >= ey && y <= ey + eh) {
            const vy = (v) => ey + eh - 4 - clamp(v, 0, 1) * (eh - 8);
            for (let i = 0; i < tl.energy.length; i++) {
                const [f, v] = tl.energy[i];
                if (Math.hypot(fx(f, W) - x, vy(v) - y) < 7) return { track: "energy", i };
            }
            return { track: "energy", i: -1, value: clamp((ey + eh - 4 - y) / (eh - 8), 0, 1) };
        }
        if (y < RULER) return { track: "ruler" };
        return null;
    }

    // ---- preview: drag the framing of a free-pose block ----------------------
    const r4 = (v) => Math.round(v * 10000) / 10000;
    pc.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        const i = freeAt(playhead);
        if (i < 0 || e.button !== 0) return;
        e.preventDefault();
        pc.setPointerCapture(e.pointerId);
        editFree(i);
        const c = tl.camera[i], r = pc.getBoundingClientRect();
        const ang = (ev) => Math.atan2(ev.clientY - (r.top + r.height / 2), ev.clientX - (r.left + r.width / 2));
        gz = { i, x: e.clientX, y: e.clientY, W: r.width, H: r.height, dx: c.dx || 0, dy: c.dy || 0,
               rot: e.shiftKey, ang, last: ang(e), k: Math.max(0.05, Math.abs(camScale())) };
        renderInspector(); draw();
    });
    pc.addEventListener("pointermove", (e) => {
        if (!gz) return;
        e.stopPropagation();
        const c = tl.camera[gz.i];
        if (!c) { gz = null; return; }
        if (gz.rot) {
            const now = gz.ang(e);
            let d = now - gz.last;
            if (d > Math.PI) d -= 2 * Math.PI; else if (d < -Math.PI) d += 2 * Math.PI;
            gz.last = now;
            c.roll = r4(clamp((c.roll || 0) + (d * 180) / Math.PI / gz.k, -720, 720));
        } else {
            c.dx = r4(clamp(gz.dx + (e.clientX - gz.x) / gz.W / gz.k, -4, 4));
            c.dy = r4(clamp(gz.dy + (e.clientY - gz.y) / gz.H / gz.k, -4, 4));
        }
        draw();
    });
    const endGizmo = () => { if (!gz) return; gz = null; save(); renderInspector(); draw(); };
    pc.addEventListener("pointerup", endGizmo);
    pc.addEventListener("pointercancel", endGizmo);
    let wheelSave = null;
    pc.addEventListener("wheel", (e) => {
        const i = freeAt(playhead);
        if (i < 0) return;
        e.preventDefault(); e.stopPropagation();
        const c = tl.camera[i];
        editFree(i);
        c.zoom = r4(clamp((c.zoom ?? 1) * Math.exp(-e.deltaY * 0.0015), 0.05, 20));
        draw();
        clearTimeout(wheelSave);
        wheelSave = setTimeout(() => { save(); renderInspector(); }, 250);
    }, { passive: false });
    pc.addEventListener("dblclick", (e) => {
        e.stopPropagation();
        const i = camIndexAt(playhead);
        if (i < 0 || tl.camera[i].move === "free") return;
        Object.assign(tl.camera[i], { move: "free", dx: 0, dy: 0, zoom: 1, roll: 0 });
        editFree(i);
        save(); renderInspector(); draw();
    });

    tc.addEventListener("pointerdown", (e) => {
        const r = tc.getBoundingClientRect();
        const x = e.clientX - r.left, y = e.clientY - r.top, W = r.width;
        const h = hit(x, y, W);
        const f = frameAt(x, W);
        tc.setPointerCapture(e.pointerId);
        if (!h || h.track === "ruler") { playhead = f; drag = { kind: "scrub" }; draw(); return; }
        if (h.track === "keys") {
            if (h.i >= 0 && e.altKey) { tl.keys.splice(h.i, 1); sel = null; save(); renderInspector(); draw(); return; }
            if (h.i < 0) { addKey(f); h.i = sel.i; }
            sel = { track: "keys", i: h.i };
            drag = { kind: "key", i: h.i, f0: f, start0: tl.keys[h.i].start };
            playhead = tl.keys[h.i].start;
            renderInspector(); draw(); return;
        }
        if (h.track === "energy") {
            if (h.i >= 0 && e.altKey) { tl.energy.splice(h.i, 1); sel = null; save(); renderInspector(); return; }
            if (h.i < 0) {
                if (!tl.energy.length) tl.energy = energyCurve().map(([ff, v]) => [ff, +(+v).toFixed(3)])
                    .filter((_, k, arr) => arr.length < 24 || k % Math.ceil(arr.length / 12) === 0);
                tl.energy.push([f, +h.value.toFixed(3)]);
                sortAll();
                h.i = tl.energy.findIndex((p) => p[0] === f);
            }
            sel = { track: "energy", i: h.i };
            drag = { kind: "energy", i: h.i };
            renderInspector(); draw(); return;
        }
        if (h.i < 0) { sel = null; renderInspector(); playhead = f; draw(); return; }
        sel = { track: h.track, i: h.i };
        drag = { kind: h.edge ? "edge" : "move", track: h.track, i: h.i, f0: f,
                 start0: tl[h.track][h.i].start };
        playhead = tl[h.track][h.i].start;
        renderInspector(); draw();
    });
    tc.addEventListener("pointermove", (e) => {
        if (!drag) return;
        const r = tc.getBoundingClientRect();
        const W = r.width, f = frameAt(e.clientX - r.left, W);
        if (drag.kind === "scrub") { playhead = f; draw(); return; }
        if (drag.kind === "key") {
            tl.keys[drag.i].start = clamp(drag.start0 + (f - drag.f0), 0, N() - 1);
            playhead = tl.keys[drag.i].start;
            draw(); return;
        }
        if (drag.kind === "energy") {
            const [ey, eh] = lanes().energy;
            const v = clamp((ey + eh - 4 - (e.clientY - r.top)) / (eh - 8), 0.02, 0.98);
            tl.energy[drag.i] = [f, +v.toFixed(3)];
            draw(); return;
        }
        const list = tl[drag.track];
        const i = drag.i;
        const lo = i > 0 ? list[i - 1].start + 2 : 0;
        const hi = i + 1 < list.length ? list[i + 1].start - 2 : N() - 2;
        if (i === 0) return;                       // the first block always starts at 0
        list[i].start = clamp(drag.start0 + (f - drag.f0), lo, hi);
        playhead = list[i].start;
        draw();
    });
    tc.addEventListener("pointerup", () => {
        if (drag?.kind === "key") {
            const k = tl.keys[drag.i];
            save();
            sel = { track: "keys", i: tl.keys.indexOf(k) };
        } else if (drag && drag.kind !== "scrub") save();
        drag = null;
        renderInspector();
    });
    tc.addEventListener("dblclick", (e) => {
        const r = tc.getBoundingClientRect();
        const h = hit(e.clientX - r.left, e.clientY - r.top, r.width);
        const f = frameAt(e.clientX - r.left, r.width);
        if (h?.track === "scenes") addBlock("scenes", f);
        else if (h?.track === "camera") addBlock("camera", f);
    });

    tc.addEventListener("wheel", (e) => {
        e.preventDefault(); e.stopPropagation();
        const r = tc.getBoundingClientRect(), W = r.width;
        const d = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
        if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
            v0 += (d / 400) * span();
        } else {
            const fAt = v0 + ((e.clientX - r.left - PAD) / (W - 2 * PAD)) * span();
            const ns = clamp(span() * Math.exp(d * 0.0015), Math.min(N(), 12), N());
            v0 = fAt - ((fAt - v0) / span()) * ns;
            vSpan = ns >= N() ? 0 : ns;
        }
        clampView(); draw();
    }, { passive: false });

    function addKey(f) {
        f = clamp(Math.round(f), 0, N() - 1);
        let k = tl.keys.find((q) => Math.abs(q.start - f) < 1);
        if (!k) { k = { start: f, label: "" }; tl.keys.push(k); sortAll(); save(); }
        sel = { track: "keys", i: tl.keys.indexOf(k) };
        renderInspector(); draw();
    }

    function addBlock(track, f) {
        f = clamp(Math.round(f), 0, N() - 2);
        const list = tl[track];
        const start = list.length ? f : 0;
        if (list.some((b) => Math.abs(b.start - start) < 2)) return;   // one block per spot
        let blk;
        if (track === "scenes") {
            const prevS = [...list].reverse().find((s) => s.start <= f);
            blk = { start, mood: prevS?.mood || "calm", prompt: prevS?.prompt || "" };
        } else {
            const prevC = [...list].reverse().find((c) => c.start <= f);
            blk = { start, move: "zoom_in", speed: prevC?.speed ?? 1, intensity: prevC?.intensity ?? 1,
                    lens: 0, ease: "ease_in_out", react: "none" };
        }
        list.push(blk);
        sortAll();
        sel = { track, i: list.indexOf(blk) };
        save(); renderInspector(); draw();
    }

    // ---- inspector ---------------------------------------------------------
    function slider(label, value, min, max, step, onInput) {
        const wrap = el("label", "dfx-sl");
        const lab = el("span", "dfx-lbl", label);
        const r = el("input"); r.type = "range"; r.min = min; r.max = max; r.step = step; r.value = value;
        const b = el("b", null, (+value).toFixed(2));
        r.addEventListener("input", () => { b.textContent = (+r.value).toFixed(2); onInput(+r.value); draw(); });
        r.addEventListener("change", save);
        wrap.append(lab, r, b);
        return wrap;
    }
    function select(options, value, onChange) {
        const s = el("select");
        for (const [v, t] of options) s.add(new Option(t, v));
        s.value = value;
        s.addEventListener("change", () => { onChange(s.value); save(); renderInspector(); draw(); });
        return s;
    }

    // ---- script panel: the timeline as text, one line per frame range -------
    let scriptMode = false;
    async function scriptCall(body) {
        const r = await api.fetchApi("/difforum/script", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ ...body, fps: setup.fps, frames: N() }),
        });
        const j = await r.json();
        if (j.error) throw new Error(j.error);
        return j;
    }
    function renderScript() {
        const ta = el("textarea", "dfx-script");
        ta.style.minHeight = "150px"; ta.style.fontFamily = "ui-monospace, monospace"; ta.spellcheck = false;
        ta.placeholder = "0-35 | calm | zoom_in slow | what is on screen | sound: what is heard";
        ta.addEventListener("keydown", (e) => e.stopPropagation());
        const msg = el("span", "dfx-hint", "FRAMES | MOOD | CAMERA | PROMPT | sound: …   ·   times can be frames (0-35), " +
            "seconds (0s-1.5s) or 00:04   ·   '120 | key: label' marks a key   ·   '60 | energy 0.5' sets the energy");
        const apply = el("button", "dfx-btn pri", "Apply");
        const close = el("button", "dfx-btn", "Close");
        apply.type = close.type = "button";
        apply.onclick = async () => {
            try {
                const j = await scriptCall({ text: ta.value });
                tl = normalise(j.timeline); sel = null; save(); draw();
                msg.textContent = (j.notes || []).length ? "⚠ " + j.notes.join("   ") : "Applied.";
            } catch (e) { msg.textContent = "⚠ " + e.message; }
        };
        close.onclick = () => { scriptMode = false; scriptBtn.classList.remove("on"); renderInspector(); };
        const row = el("div", "dfx-row");
        row.append(apply, close, msg);
        ins.append(ta, row);
        scriptCall({ timeline: tl }).then((j) => { ta.value = j.text || ""; })
            .catch((e) => { msg.textContent = "⚠ " + e.message + " (restart ComfyUI after updating Difforum)"; });
    }
    scriptBtn.onclick = () => {
        scriptMode = !scriptMode; scriptBtn.classList.toggle("on", scriptMode); renderInspector();
    };

    function renderInspector() {
        if (scriptMode && ins.querySelector(".dfx-script")) return;      // keep what is being typed
        ins.replaceChildren();
        if (scriptMode) { renderScript(); return; }
        if (!sel || (sel.track !== "energy" && !tl[sel.track]?.[sel.i])) {
            ins.append(el("div", "dfx-hint",
                "Click a block to edit it · double-click a lane to add a block · drag a block's left edge to retime · " +
                "click the ruler to scrub · ▶ plays the camera the renderer will use."));
            return;
        }
        if (sel.track === "keys") {
            const k = tl.keys[sel.i];
            const r1 = el("div", "dfx-row");
            r1.append(el("b", null, `◆ Key ${sel.i + 1} @ ${secs(k.start)} (${k.start}f)`));
            const inp = el("input");
            inp.type = "text"; inp.placeholder = "what happens here (e.g. doors open, drop, face appears)";
            inp.value = k.label; inp.style.flex = "1";
            inp.addEventListener("input", () => { k.label = inp.value; draw(); });
            inp.addEventListener("change", save);
            inp.addEventListener("keydown", (e) => e.stopPropagation());
            r1.append(inp);
            ins.append(r1, el("div", "dfx-hint",
                "Keys mark exact frames: Keyframe Images pins your pictures there, the Animatic flashes them, " +
                "the Feedback Sampler steers toward them. Drag to move, alt-click to remove."));
            return;
        }
        if (sel.track === "energy") {
            const p = tl.energy[sel.i];
            if (!p) return;
            ins.append(el("div", "dfx-hint",
                `Energy point at ${secs(p[0])}: ${p[1].toFixed(2)} denoise. Higher = the model re-imagines more ` +
                "each frame (more morphing); lower = steadier. Alt-click removes a point."));
            return;
        }
        if (sel.track === "scenes") {
            const s = tl.scenes[sel.i];
            const r1 = el("div", "dfx-row");
            r1.append(el("span", "dfx-lbl", `Scene @ ${secs(s.start)}`));
            for (const m of CATALOG.moods) {
                const c = el("span", "dfx-chip" + (m.id === s.mood ? " on" : ""), m.id);
                c.style.background = m.color;
                c.addEventListener("click", () => { s.mood = m.id; save(); renderInspector(); draw(); });
                r1.append(c);
            }
            const ta = el("textarea");
            ta.placeholder = "What is on screen in this scene…";
            ta.value = s.prompt;
            ta.addEventListener("input", () => { s.prompt = ta.value; draw(); });
            ta.addEventListener("change", save);
            ta.addEventListener("keydown", (e) => e.stopPropagation());
            const r2 = el("div", "dfx-row");
            const snd = el("input");
            snd.type = "text"; snd.style.flex = "1";
            snd.placeholder = "♪ what is heard in this scene (for video models with sound, e.g. MiniMax H3)";
            snd.value = s.sound || "";
            snd.addEventListener("input", () => { if (snd.value.trim()) s.sound = snd.value; else delete s.sound; draw(); });
            snd.addEventListener("change", save);
            snd.addEventListener("keydown", (e) => e.stopPropagation());
            r2.append(el("span", "dfx-lbl", "Sound"), snd);
            ins.append(r1, ta, r2);
            return;
        }
        // camera block
        const c = tl.camera[sel.i];
        const grid = el("div", "dfx-moves");
        const groups = { basic: "FLAT - works in 2D", space: "SPACE - real parallax with 3D + depth", fx: "MOTION FX" };
        for (const [gid, gname] of Object.entries(groups)) {
            grid.append(el("div", "dfx-grp", gname));
            for (const mv of CATALOG.moves.filter((m) => (m.group || "basic") === gid)) {
                const b = el("div", "dfx-mv" + (mv.id === c.move ? " on" : ""));
                b.title = mv.hint || mv.label;
                const cv = el("canvas"); cv.width = 44; cv.height = 44; cv.style.width = "22px"; cv.style.height = "22px";
                const g = cv.getContext("2d"); g.scale(2, 2); drawGlyph(g, mv.id, 0, 0, 22, mv.id === c.move ? "#fff" : "#cbbfae");
                b.append(cv, el("span", null, mv.label));
                if (mv.depth) b.append(el("i", null, "3D"));
                b.addEventListener("click", () => {
                    c.move = mv.id;
                    if (mv.id === "free") {
                        c.dx ??= 0; c.dy ??= 0; c.zoom ??= 1; c.roll ??= 0;
                        editFree(sel.i);
                    }
                    save(); renderInspector(); draw();
                });
                grid.append(b);
            }
        }
        const r2 = el("div", "dfx-row");
        let r2b = "";
        if (c.move === "free") {
            const set = (k) => (v) => { c[k] = v; editFree(sel.i); };
            const reset = el("button", "dfx-btn", "Reset");
            reset.type = "button";
            reset.onclick = () => {
                Object.assign(c, { dx: 0, dy: 0, zoom: 1, roll: 0 });
                editFree(sel.i); save(); renderInspector(); draw();
            };
            r2.append(
                slider("Shift X", c.dx || 0, -1, 1, 0.01, set("dx")),
                slider("Shift Y", c.dy || 0, -1, 1, 0.01, set("dy")),
            );
            r2b = el("div", "dfx-row");
            r2b.append(
                slider("Zoom", c.zoom ?? 1, 0.25, 4, 0.01, set("zoom")),
                slider("Roll", c.roll || 0, -180, 180, 1, set("roll")),
                reset,
            );
        } else r2.append(
            slider("Speed", c.speed, 0.1, 4, 0.05, (v) => { c.speed = v; }),
            slider("Amount", c.intensity, 0, 3, 0.05, (v) => { c.intensity = v; }),
        );
        const r3 = el("div", "dfx-row");
        r3.append(
            el("span", "dfx-lbl", "Lens"), select(LENSES.map(([v, t]) => [String(v), t]), String(c.lens || 0),
                (v) => { c.lens = Number(v); }),
            el("span", "dfx-lbl", "Ease in"), select(CATALOG.easings.map((e) => [e, e.replace(/_/g, " ")]), c.ease,
                (v) => { c.ease = v; }),
            el("span", "dfx-lbl", "Audio"), select(CATALOG.reactions.map((r) => [r.id, REACT_LABEL[r.id] || r.id]),
                c.react || "none", (v) => { c.react = v; }),
        );
        const head = el("div", "dfx-head");
        head.append(el("b", null, `${moveOf(c.move).label} @ ${secs(c.start)}`),
                    el("span", "dfx-hint", "  " + (moveOf(c.move).hint || "")));
        ins.append(head, grid, r2, r2b, r3);
    }

    // ---- toolbar -----------------------------------------------------------
    addScene.onclick = () => addBlock("scenes", playhead);
    addCam.onclick = () => addBlock("camera", playhead);
    addKeyBtn.onclick = () => addKey(playhead);
    fitBtn.onclick = () => { vSpan = 0; v0 = 0; draw(); };
    previzBtn.onclick = () => { setPreviz(node, !previzOn(node)); syncPreviz(); };
    const syncPreviz = () => {
        const on = previzOn(node);
        previzBtn.classList.toggle("on", on);
        previzBtn.textContent = on ? "Previz only ✓" : "Previz only";
    };
    syncPreviz();
    autoE.onclick = () => { tl.energy = []; sel = null; save(); renderInspector(); draw(); };
    del.onclick = () => {
        if (!sel) return;
        if (sel.track === "energy") tl.energy.splice(sel.i, 1);
        else if (sel.track === "keys") tl.keys.splice(sel.i, 1);
        else if (tl[sel.track].length > 1) {
            tl[sel.track].splice(sel.i, 1);
            if (tl[sel.track][0]) tl[sel.track][0].start = 0;
        }
        sel = null; save(); renderInspector(); draw();
    };
    playBtn.onclick = () => {
        playing = !playing;
        playBtn.textContent = playing ? "❚❚" : "▶";
        playBtn.classList.toggle("on", playing);
        if (playing) {
            if (playhead >= N() - 1) playhead = 0;
            phF = playhead; lastT = performance.now(); requestAnimationFrame(tick);
        }
    };
    let phF = 0;
    function tick(t) {
        if (!playing || !root.isConnected) { playing = false; playBtn.textContent = "▶"; return; }
        phF = (playhead === Math.floor(phF) ? phF : playhead) + ((t - lastT) / 1000) * setup.fps;
        lastT = t;
        if (phF >= N() - 1) phF = 0;
        playhead = Math.floor(phF);
        draw();
        requestAnimationFrame(tick);
    }

    // keep in sync with Setup / widget changes
    const syncTimer = setInterval(() => {
        if (!root.isConnected) return;
        syncPreviz();
        const s = readSetup(node);
        if (s.frames !== setup.frames || s.fps !== setup.fps || s.width !== setup.width || s.height !== setup.height) {
            setup = s; schedulePreview(); draw();
        }
    }, 800);
    const ro = new ResizeObserver(() => draw());
    ro.observe(root);

    loadCatalog().then(() => { renderInspector(); draw(); });
    load();
    renderInspector();
    schedulePreview();

    return {
        root,
        reload: () => { load(); sel = null; renderInspector(); schedulePreview(); draw(); },
        setThumbs,
        refresh: () => schedulePreview(),
        dispose: () => { playing = false; clearInterval(syncTimer); ro.disconnect(); },
    };
}

// ---------------------------------------------------------------------------
app.registerExtension({
    name: "Difforum.DirectorTimeline",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_ID) return;

        const onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            onCreated?.apply(this, arguments);
            injectStyles();
            const tw = this.widgets?.find((w) => w.name === "timeline");
            if (!tw) return;
            tw.computeSize = () => [0, -4];
            tw.hidden = true;
            if (tw.inputEl) tw.inputEl.style.display = "none";
            if (tw.element) tw.element.style.display = "none";

            const ed = buildEditor(this, tw);
            this.addDOMWidget("difforum_timeline", "div", ed.root, {
                serialize: false,
                hideOnZoom: false,
                getHeight: () => 670,
                getMinHeight: () => 590,
            });
            // other widgets (camera_mode, transition...) refresh the preview
            for (const w of this.widgets || []) {
                if (w === tw || w.name === "difforum_timeline") continue;
                const cb = w.callback;
                w.callback = function () { const r = cb?.apply(this, arguments); ed.refresh(); return r; };
            }
            const onDraw = this.onDrawForeground;
            this.onDrawForeground = function (...a) {
                if (tw.inputEl) tw.inputEl.style.display = "none";
                if (tw.element) tw.element.style.display = "none";
                return onDraw?.apply(this, a);
            };
            this.__dfx = ed;
            this.setSize([Math.max(this.size[0], 800), Math.max(this.size[1], 910)]);
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            onConfigure?.apply(this, arguments);
            setTimeout(() => this.__dfx?.reload(), 30);
        };
        const onConn = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            const r = onConn?.apply(this, arguments);
            setTimeout(() => this.__dfx?.refresh(), 30);
            return r;
        };
        // a timeline from timeline_in comes back after the run: show what was rendered
        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (msg) {
            onExecuted?.apply(this, arguments);
            const t = msg?.difforum_timeline?.[0];
            const tw = this.widgets?.find((w) => w.name === "timeline");
            if (t && tw && t !== tw.value) {
                tw.value = t;
                this.__dfx?.reload();
            }
            if (msg?.difforum_thumbs) this.__dfx?.setThumbs(msg.difforum_thumbs);
        };
        const onRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            this.__dfx?.dispose();
            return onRemoved?.apply(this, arguments);
        };
    },
});
