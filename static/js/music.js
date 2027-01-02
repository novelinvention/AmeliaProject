// Background music, per campaign. campaign.yaml names a track for each room
// (see app/world/campaign_music.py); this script watches the game and:
//   - moves to a room's track when it differs from the one playing, fading the
//     old one out as the new one fades in;
//   - keeps the current track looping when a room names none (or the same one);
//   - goes quieter while narration plays or a fight is on;
//   - pauses while the player is speaking into the microphone.
// It only reads game state, never changes it, so any failure stays silent.
function _musicSaved(key, fallback) {
  try { const v = localStorage.getItem(key); return v === null ? fallback : v; } catch { return fallback; }
}

const music = {
  cfg: null,                 // this campaign's plan ({locations, default, combat, tracks, credit}) or null
  cfgFor: null,              // campaign id the plan belongs to
  loading: false,
  on: _musicSaved("music.on", "1") !== "0",                    // on by default when a campaign has music; a player's own off sticks
  vol: (v => Number.isNaN(v) ? 0.5 : Math.min(1, Math.max(0, v)))(parseFloat(_musicSaved("music.vol", "0.5"))),   // player's "full" level, 0..1 (default 50%)
  els: [null, null],         // two <audio> elements, swapped on each cross-fade
  cur: -1,                   // index in els of the audible one
  file: null,                // file now playing
  level: [0, 0],             // actual per-element gain right now
  started: false,            // true after the first click/key (browsers need one)
  wired: false,
  sampling: false,           // the room-music chooser is playing a preview: background music waits
  pin: null,                 // verified once per page, never stored
};
const MUSIC_DUCK = 0.08;     // fraction of the chosen volume while narration is being read: barely there
const MUSIC_FULL = 0.5;      // ceiling so the slider never fights narration

// Each track is downloaded once into memory and played from there. A normal
// <audio src=url> keeps a network connection open while it streams, and a browser
// only allows ~6 per site -- enough to starve the narration request behind it.
const _musicBlobs = new Map();       // file -> object URL
async function _musicBlobUrl(file) {
  if (_musicBlobs.has(file)) return _musicBlobs.get(file);
  const r = await fetch(`/api/world/${state.campaign.id}/music/file/${encodeURIComponent(file)}`);
  if (!r.ok) throw new Error("music " + r.status);
  const url = URL.createObjectURL(await r.blob());
  _musicBlobs.set(file, url);
  while (_musicBlobs.size > 4) {     // keep memory small: forget the oldest
    const [k, u] = _musicBlobs.entries().next().value;
    if (k === music.file) break;
    URL.revokeObjectURL(u); _musicBlobs.delete(k);
  }
  return url;
}

function _musicEl(i) {
  if (!music.els[i]) {
    const a = new Audio();
    a.preload = "auto"; a.loop = true; a.volume = 0;      // same track just repeats
    music.els[i] = a;
  }
  return music.els[i];
}

function _musicCurrentLoc() {
  const id = state.character && state.character.current_location;
  return id || null;
}

function _musicFighting() {
  return !!(typeof combatState !== "undefined" && combatState.encounter && !combatState.encounter.is_over);
}

// Narration is playing when the Web Audio clip node is live (the normal path and what
// auto-read uses) or the fallback <audio> element is running. The brief gaps between
// clips of one narration are bridged by a short hold, so the music doesn't bounce up.
let _musicBusyUntil = 0;
function _musicNarrating() {
  if (typeof tts === "undefined") return false;
  if (tts._node || tts.audio) return true;
  const el = tts._el;
  return !!(el && !el.paused && !el.ended && el.src && !String(el.src).startsWith("data:"));
}

function _musicBusy() {
  const now = Date.now();
  if (_musicNarrating()) _musicBusyUntil = now + 1200;
  return now < _musicBusyUntil;               // a fight no longer mutes the music: the combat track plays at full volume
}

// The file this moment calls for, or null to keep whatever is playing.
function _musicWanted() {
  const c = music.cfg;
  if (!c) return null;
  if (_musicFighting() && c.combat) return c.combat;
  const here = c.locations[_musicCurrentLoc()];
  if (here) return here;
  return music.file ? null : (c.default || null);
}

function _musicStart(file) {
  if (!file || file === music.file) return;               // unchanged: keep looping
  const next = music.cur === 0 ? 1 : 0;
  const el = _musicEl(next);
  music.level[next] = 0; el.volume = 0;
  music.cur = next; music.file = file;
  _musicNowPlaying();
  const campaignId = state.campaign.id;
  _musicBlobUrl(file).then(url => {
    if (music.file !== file || state.campaign.id !== campaignId) return;   // moved on while loading
    el.src = url;
    const p = el.play();
    if (p && p.catch) p.catch(() => { /* needs a click first; retried each tick */ });
  }).catch(() => { if (music.file === file) music.file = null; });          // try again later
}

// ~10x a second: choose the track, then glide each element's volume toward its
// target (the audible one up, the old one down to 0 and paused).
function _musicTick() {
  if (!state.campaign) return;
  if (music.cfgFor !== state.campaign.id) { _musicLoad(); return; }
  if (!music.cfg || !Object.keys(music.cfg.tracks).length) { if (!music.sampling) return; }
  const playing = music.on && music.started && !!state.character;
  if (playing && !music.sampling) _musicStart(_musicWanted());
  if (typeof _sttHearing === "function" && _sttHearing()) {   // at once, not faded: it would be recorded
    for (let i = 0; i < 2; i++) {
      const el = music.els[i]; if (!el) continue;
      music.level[i] = 0; el.volume = 0;
      if (!el.paused) { try { el.pause(); } catch {} }
    }
    return;                                          // afterwards the usual glide brings it back
  }
  const gain = Math.min(music.vol, 1) * MUSIC_FULL * (_musicBusy() ? MUSIC_DUCK : 1);
  for (let i = 0; i < 2; i++) {
    const el = music.els[i]; if (!el) continue;
    const goal = (playing && !music.sampling && i === music.cur) ? gain : 0;
    const d = goal - music.level[i];
    const step = d < 0 ? 0.1 : 0.03;                      // drops in ~0.5 s when narration starts, returns over ~1.5 s
    music.level[i] += Math.abs(d) <= step ? d : Math.sign(d) * step;
    el.volume = Math.max(0, Math.min(1, music.level[i]));
    if (music.level[i] === 0 && goal === 0 && !el.paused) { try { el.pause(); } catch {} }
    if (i === music.cur && goal > 0 && el.paused && el.src) el.play().catch(() => {});
  }
}

function _musicNowPlaying() {
  const el = document.getElementById("music-now");
  if (!el) return;
  const t = music.cfg && music.file && music.cfg.tracks[music.file];
  el.textContent = t ? "Now playing: “" + t.title + "”" + (t.artist ? " by " + t.artist : "") : "";
}

// A different campaign (or the first one): drop the old music and read this one's plan.
async function _musicLoad() {
  if (music.loading || !state.campaign) return;
  music.loading = true;
  const id = state.campaign.id;
  try {
    for (const el of music.els) { if (el) { try { el.pause(); } catch {} } }
    music.level = [0, 0]; music.cur = -1; music.file = null;
    for (const u of _musicBlobs.values()) URL.revokeObjectURL(u);
    _musicBlobs.clear();
    let cfg = null;
    try { cfg = await get(`/api/world/${id}/music`); } catch { cfg = null; }
    music.cfg = cfg && ((cfg.tracks && Object.keys(cfg.tracks).length) || (cfg.library && cfg.library.length)) ? cfg : null;
    music.cfgFor = id;
    const badge = document.getElementById("music-badge");
    if (badge) badge.classList.toggle("hidden", !music.cfg);
    const credit = document.getElementById("music-credit");
    // The structured credits (campaign.yaml `music.credits`), else the older single line; the About window shows
    // the same thing (static/js/credits.js).
    if (credit) renderMusicCredits(credit, music.cfg ? music.cfg.credits : null, music.cfg ? music.cfg.credit : "");
  } finally { music.loading = false; }
}

function openMusicModal() {
  if (!music.cfg) return;
  document.getElementById("music-on").checked = music.on;
  document.getElementById("music-vol").value = String(music.vol);
  _musicNowPlaying();
  document.getElementById("music-modal").classList.remove("hidden");
}

function initMusic() {
  if (music.wired) return;
  music.wired = true;
  document.getElementById("music-on").addEventListener("change", e => {
    music.on = e.target.checked; localStorage.setItem("music.on", music.on ? "1" : "0"); music.started = true;
  });
  document.getElementById("music-vol").addEventListener("input", e => {
    music.vol = parseFloat(e.target.value) || 0; localStorage.setItem("music.vol", String(music.vol));
  });
  const go = () => { music.started = true; };             // browsers allow audio only after a click/key
  document.addEventListener("pointerdown", go, true);
  document.addEventListener("keydown", go, true);
  setInterval(() => { try { _musicTick(); } catch { /* never break the game */ } }, 100);
}
document.addEventListener("DOMContentLoaded", () => { try { initMusic(); } catch { /* optional feature */ } });


// ── Room music chooser (PIN) ───────────────────────────────────────────────────
// Lets the host pick a track per room, hear it first, and record the choices in
// this campaign's campaign.yaml (POST /api/world/<id>/music/set).
const _mu = { rows: [], sampler: null, samplingKey: null };

async function _musicEnsurePin() {
  if (music.pin) return true;
  const pin = (typeof _archPin !== "undefined" && _archPin) ? _archPin : prompt("Enter PIN to choose music:");
  if (pin === null || pin === "") return false;
  try {
    const r = await post("/api/admin/verify-campaigns-pin", { pin });
    if (!r.valid) { alert("Incorrect PIN."); return false; }
  } catch (err) { alert(`Could not verify PIN: ${err.message}`); return false; }
  music.pin = pin;
  return true;
}

function _musicTitle(file) {
  const t = music.cfg && music.cfg.tracks && music.cfg.tracks[file];
  return t && t.title ? t.title : file.replace(/\.[^.]+$/, "");
}

async function openMusicEditor() {
  if (!state.campaign || !music.cfg) return;
  if (!(await _musicEnsurePin())) return;
  await _musicLoad_force();
  const lib = (music.cfg.library || []).slice();
  for (const f of Object.keys(music.cfg.tracks || {})) if (!lib.includes(f)) lib.push(f);
  const here = state.character && state.character.current_location;
  const rows = [{ key: "default", label: "Starting track", sub: "before any room\u2019s own track", current: music.cfg.default || "" },
                { key: "combat", label: "During a fight", sub: "", current: music.cfg.combat || "" }];
  for (const l of (state.locations || [])) {
    rows.push({ key: "loc:" + l.location_id, label: l.name, sub: "", current: music.cfg.locations[l.location_id] || "", here: l.location_id === here });
  }
  _mu.rows = rows;
  const box = $("music-editor-rows");
  box.innerHTML = "";
  rows.forEach((r, i) => {
    if (i === 2) { const h = document.createElement("div"); h.className = "music-row-head"; h.textContent = "Rooms"; box.appendChild(h); }
    const row = document.createElement("div");
    row.className = "music-row" + (r.here ? " music-here" : "");
    row.id = "music-row-" + i;
    const name = document.createElement("div");
    name.className = "music-room";
    name.textContent = r.label + (r.here ? " (you are here)" : "");
    if (r.sub) { const sm = document.createElement("small"); sm.textContent = " \u2014 " + r.sub; name.appendChild(sm); }
    const sel = document.createElement("select");
    sel.setAttribute("aria-label", "Track for " + r.label);
    const none = document.createElement("option");
    none.value = ""; none.textContent = i === 0 ? "\u2014 none \u2014" : "\u2014 keep what is playing \u2014";
    sel.appendChild(none);
    for (const f of lib) { const o = document.createElement("option"); o.value = f; o.textContent = _musicTitle(f); sel.appendChild(o); }
    sel.value = r.current;
    const btn = document.createElement("button");
    btn.className = "btn btn-secondary"; btn.style.padding = "4px 10px"; btn.textContent = "\u25B6"; btn.title = "Hear this track";
    btn.setAttribute("aria-label", "Sample track for " + r.label);
    sel.onchange = () => {
      row.classList.toggle("music-dirty", sel.value !== r.current);
      if (_mu.samplingKey === i) _musicSample(i, sel, btn);          // keep previewing the new choice
      btn.disabled = !sel.value;
    };
    btn.disabled = !sel.value;
    btn.onclick = () => _musicSample(i, sel, btn);
    row.append(name, sel, btn);
    row._sel = sel; row._btn = btn;
    box.appendChild(row);
  });
  $("music-editor-status").textContent = "";
  $("music-modal").classList.add("hidden");          // the chooser replaces the Music window, it does not sit behind it
  $("music-editor-modal").classList.remove("hidden");
}

async function _musicLoad_force() {
  while (music.loading) await new Promise(r => setTimeout(r, 50));
  music.cfgFor = null;                                  // re-read campaign.yaml's plan
  await _musicLoad();
  while (music.loading) await new Promise(r => setTimeout(r, 50));
}

function _musicSamplerEl() {
  if (!_mu.sampler) { _mu.sampler = new Audio(); _mu.sampler.loop = true; _mu.sampler.volume = 0.6; }
  return _mu.sampler;
}

function _musicStopSample() {
  if (_mu.sampler) { try { _mu.sampler.pause(); } catch {} }
  document.querySelectorAll("#music-editor-rows .music-row button").forEach(b => { b.textContent = "\u25B6"; });
  _mu.samplingKey = null;
  music.sampling = false;
}

async function _musicSample(i, sel, btn) {
  const wasThis = _mu.samplingKey === i && _mu.sampler && !_mu.sampler.paused;
  const same = wasThis && _mu.sampler.dataset.file === sel.value;
  _musicStopSample();
  if (same || !sel.value) return;                       // second press on the same row stops it
  music.sampling = true; _mu.samplingKey = i;
  btn.textContent = "\u25A0";
  try {
    const url = await _musicBlobUrl(sel.value);
    if (_mu.samplingKey !== i) return;                  // stopped while loading
    const a = _musicSamplerEl();
    a.src = url; a.dataset.file = sel.value; a.currentTime = 0;
    await a.play();
  } catch {
    _musicStopSample();
    $("music-editor-status").textContent = "That track couldn\u2019t be played.";
  }
}

function closeMusicEditor() {
  _musicStopSample();
  $("music-editor-modal").classList.add("hidden");
}

async function saveMusicEditor() {
  const status = $("music-editor-status");
  const dirty = [];
  _mu.rows.forEach((r, i) => {
    const row = $("music-row-" + i);
    if (row && row._sel.value !== r.current) dirty.push({ r, i, value: row._sel.value });
  });
  if (!dirty.length) { status.textContent = "Nothing to save."; return; }
  if (!(await _musicEnsurePin())) return;
  $("music-editor-save").disabled = true;
  status.textContent = "Saving\u2026";
  let saved = 0;
  try {
    for (const d of dirty) {
      const body = { pin: music.pin, file: d.value || null,
                     target: d.r.key.startsWith("loc:") ? "location" : d.r.key };
      if (body.target === "location") body.location_id = d.r.key.slice(4);
      await post(`/api/world/${state.campaign.id}/music/set`, body);
      d.r.current = d.value; saved++;
      $("music-row-" + d.i).classList.remove("music-dirty");
    }
    status.textContent = `Saved ${saved} change${saved === 1 ? "" : "s"} to campaign.yaml.`;
  } catch (err) {
    if (/PIN/i.test(err.message)) music.pin = null;
    status.textContent = `Saved ${saved}; then stopped: ${err.message}`;
  } finally {
    $("music-editor-save").disabled = false;
    music.cfgFor = null;                                // the player re-reads the plan and follows it
  }
}
