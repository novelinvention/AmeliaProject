/* Amelia Project — Frontend Application */
"use strict";

// ── Client identity ───────────────────────────────────────────────────────────
// A random id persisted per-browser, used to tell "this tab reconnecting"
// apart from "a different player" when claiming a character -- there's no
// login/auth system in this app, so this is the only identity we have.
function _getOrCreateClientId() {
  const KEY = "dnd_client_id";
  // Moving to the https address (initStt) is a new origin with empty storage: the link carries who we are, so the
  // player keeps their character. It travels after "#", which is never sent to the server.
  const carried = window.isSecureContext && /^#client=([\w-]{8,64})$/.exec(location.hash);
  if (carried) {
    localStorage.setItem(KEY, carried[1]);
    history.replaceState(null, "", location.pathname + location.search);
  }
  let id = localStorage.getItem(KEY);
  if (!id) {
    id = (crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(36).slice(2)}`);
    localStorage.setItem(KEY, id);
  }
  return id;
}

// ── State ────────────────────────────────────────────────────────────────────
const state = {
  clientId: _getOrCreateClientId(),
  campaign: null,       // Campaign object
  session: null,        // Session object
  character: null,      // Character object
  inventory: [],        // Item[]
  quests: [],           // Quest[]
  locations: [],        // Location[]
  streaming: false,
  eventSource: null,    // SSE party event stream
  partyNames: [],       // names of all characters in the campaign (for DM text highlighting)
  // Follow-up subjects the NPC just spoken to has authored lines for, sent
  // by the server (which is the only side that knows the topic list). Reset
  // each turn so a stale NPC's subjects can't be offered after the player
  // walks away. See linkifyFollowups.
  followups: null,      // { npc: "Pip", topics: ["the fire", ...] }
  // Set when the DM suppressed a repeated room description and offered the
  // full text on demand. See linkifyRepeatOffer.
  repeatOffer: null,    // { phrase: "(or I can repeat the original description)" }
  pendingItemOffer: null, // { items: [{name, description}], from_npc } -- an NPC handed the player something
  // True from the moment the character moves until the player asks to look
  // around. Arriving somewhere no longer auto-describes the room -- the
  // player asks -- so the action box stays locked until they have actually
  // seen where they are. See moveCharacter and setAwaitingLook.
  awaitingLook: false,
  partyHere: [],        // other player characters co-located with this one
  partyPollTimer: null, // periodic party-panel refresh
  charPollTimer: null,  // periodic character-select-modal refresh (in_use status)
  locationLoot: [],      // items lying on the ground at the current location
  protagonistSuggestion: null, // story-mode detected-protagonist stand-in offer, see loadProtagonistSuggestion()
  pendingProtagonist: null,    // set while the create-character form is pre-filled from protagonistSuggestion
  campaignLanguage: null,      // {input, output, translate_input, translate_output, debug_translation} -- see _loadCampaignLanguage()
  ttsReader: null,             // in-flight auto-read TtsReader for the current turn
  // pp/gp/ep/sp/cp -> display label, from the active campaign's genre
  // (non-fantasy relabels to decimal place values). See setCurrencyLabels.
  currencyLabels: { pp: "pp", gp: "gp", ep: "ep", sp: "sp", cp: "cp" },
  genre: "fantasy",            // active campaign genre -- see setCurrencyLabels
};

const _RAW_CURRENCY_LABELS = { pp: "pp", gp: "gp", ep: "ep", sp: "sp", cp: "cp" };
function setCurrencyLabels(campaign) {
  const c = campaign && campaign.currency_labels;
  state.currencyLabels = (c && c.pp) ? c : _RAW_CURRENCY_LABELS;
  state.genre = ((campaign && campaign.genre) || "fantasy").toLowerCase();
  // Never let a DOM hiccup in the genre-chrome toggle break currency
  // rendering (which the caller does right after this).
  try { applyGenreChrome(); } catch (err) { console.warn("applyGenreChrome:", err); }
  applyTheme(campaign);
}

// The campaign's own colours and typeface (app/world/themes.py). Fails open to the standard look.
let _themeVars = [];
let _themeFor = null;

async function applyTheme(campaign) {
  const id = campaign && campaign.id;
  _themeFor = id || null;
  let vars = {};
  if (id) {
    try { vars = (await get(`/api/world/${id}/theme`)).vars || {}; } catch { /* standard look */ }
  }
  if (_themeFor !== (id || null)) return;          // another campaign was chosen meanwhile
  _setThemeVars(vars);
}

function _setThemeVars(vars) {
  const root = document.documentElement.style;
  _themeVars.forEach(k => root.removeProperty(`--${k}`));
  _themeVars = Object.keys(vars);
  _themeVars.forEach(k => root.setProperty(`--${k}`, vars[k]));
}

// ── Theme picker (PIN) ───────────────────────────────────────────────────────
const _THEME_LOOKS = { standard: "Standard", gothic: "Gothic", nautical: "Nautical", emerald: "Emerald",
  riverbank: "Riverbank", cavern: "Cavern", scifi: "Science fiction", modern: "Modern" };
const _THEME_FONTS = { standard: "Plain", book: "Book", display: "Display", terminal: "Terminal", gothic: "Old English", future: "Futuristic", period: "Old print", storybook: "Storybook", baskerville: "Baskerville" };
let _themePin = null;                  // verified once per page, never stored
let _themePreview = 0;

async function openThemePicker() {
  if (!state.campaign) return;
  if (!_themePin) {
    const pin = prompt("Enter PIN to change the theme:");
    if (!pin) return;
    try { await post("/api/admin/verify-campaigns-pin", { pin }); } catch (err) { alert(err.message); return; }
    _themePin = pin;
  }
  let options;
  try { options = await get(`/api/world/${state.campaign.id}/theme/options`); } catch (err) { alert(err.message); return; }
  const fill = (id, first, keys, names, chosen) => {
    $(id).replaceChildren(new Option(first, ""), ...keys.map(k => new Option(names[k] || k, k)));
    $(id).value = chosen;
  };
  fill("theme-look", "Automatic (from the genre)", options.looks, _THEME_LOOKS, options.current.base);
  fill("theme-font", "The look's own", options.fonts, _THEME_FONTS, options.current.font);
  $("theme-own-accent").checked = !!options.current.accent;
  if (options.current.accent) $("theme-accent").value = options.current.accent;
  $("theme-status").textContent = "";
  $("theme-modal").classList.remove("hidden");
}

function _themeChoice() {
  return { base: $("theme-look").value, font: $("theme-font").value,
           accent: $("theme-own-accent").checked ? $("theme-accent").value : "" };
}

// Contrast of two "#rrggbb" colours (WCAG), to warn about a highlight that would be hard to read.
function _contrast(a, b) {
  const lum = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255)
    .map(v => v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)
    .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
  const [hi, lo] = [lum(a), lum(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

async function previewTheme() {
  const turn = ++_themePreview;
  const choice = _themeChoice();
  let theme;
  try {
    theme = await get(`/api/world/${state.campaign.id}/theme/preview?${new URLSearchParams(choice)}`);
  } catch (err) { $("theme-status").textContent = err.message; return; }
  if (turn !== _themePreview) return;              // a later choice is on its way
  _setThemeVars(theme.vars);
  const panel = getComputedStyle(document.documentElement).getPropertyValue("--bg-panel").trim();
  $("theme-status").textContent = choice.accent && _contrast(choice.accent, panel) < 4.5
    ? "That highlight colour may be hard to read on this background." : "";
}

async function saveThemePicker() {
  try {
    await post(`/api/world/${state.campaign.id}/theme/set`, { pin: _themePin, ..._themeChoice() });
    $("theme-status").textContent = "Saved.";
  } catch (err) {
    if (/PIN/i.test(err.message)) _themePin = null;
    $("theme-status").textContent = err.message;
  }
}

// Closing puts back whatever is saved.
function closeThemePicker() {
  $("theme-modal").classList.add("hidden");
  _themePreview++;
  applyTheme(state.campaign);
}

// Non-fantasy is either an explicit non-fantasy genre, or -- as a fallback
// for a server that predates the genre field on the campaign payload --
// the currency having been relabelled to decimal place values (only
// non-fantasy campaigns do that; see app/core/currency.py).
const _isNonFantasy = () =>
  (!!state.genre && state.genre !== "fantasy") ||
  (!!state.currencyLabels && state.currencyLabels.pp && state.currencyLabels.pp !== "pp");

// Non-fantasy campaigns have no magic system: hide the Spells tab (and the
// Short/Long Rest buttons that live inside it -- the action row grows a
// "Rest" button instead), and drop the race label from the character line,
// which reads oddly in a modern/sci-fi/horror setting.
function applyGenreChrome() {
  const hide = _isNonFantasy();
  const tabBtn = $("tab-btn-spells");
  if (tabBtn) tabBtn.classList.toggle("hidden", hide);
  if (hide) {
    const panel = $("tab-spells");
    if (panel) panel.classList.add("hidden");
    if (typeof _currentTab !== "undefined" && _currentTab === "spells") switchTab("quests");
  }
  const restBtn = $("action-rest-btn");
  if (restBtn) restBtn.classList.toggle("hidden", !hide);
}
const _curLabel = (k) => (state.currencyLabels && state.currencyLabels[k]) || k;
// word labels ("grand") get a space before them; abbreviations ("gp") don't
const _curSep = () => (_curLabel("pp") === "pp" ? "" : " ");
// Non-fantasy campaigns relabel the denominations as decimal place values
// ("grand/hundred/tens/singles"), which only ever read right when collapsed
// into one flat number. "singles" is the base unit == $1.
const _curIsFlat = () => _curLabel("pp") !== "pp";
const _curFlat = (cp) => "$" + Math.max(0, Math.round(cp)).toLocaleString("en-US");

// ── API helpers ───────────────────────────────────────────────────────────────
async function api(method, path, body = null) {
  const opts = { method, headers: { "Content-Type": "application/json" } };
  if (body) opts.body = JSON.stringify(body);
  const res = await fetch(path, opts);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || res.statusText);
  }
  return res.json();
}

const get  = (path)        => api("GET",    path);
const post = (path, body)  => api("POST",   path, body);
const patch = (path, body) => api("PATCH",  path, body);
const del  = (path)        => api("DELETE", path);

// ── DOM refs ──────────────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);

// ── Ollama status ─────────────────────────────────────────────────────────────
// Set once the missing-model prompt has been shown (accepted, declined,
// or a pull is in flight) so checkOllama()'s 30s poll doesn't re-open it
// out from under the user every cycle -- resets on page reload, so it's
// offered again next time the app is opened if still unresolved.
let _modelPullHandled = false;

async function checkOllama() {
  try {
    const data = await get("/api/admin/ollama/status");
    $("ollama-dot").className = data.available ? "ok" : "err";
    $("model-badge-text").textContent = data.available
      ? `Model: ${data.configured_model}`
      : "Model: (Ollama unreachable)";
    $("model-badge").title = data.available
      ? `Connected — model: ${data.configured_model} (click to change)`
      : "Ollama not reachable";
    if (data.available && !data.configured_model_installed && !_modelPullHandled) {
      _modelPullHandled = true; // offer once; the modal itself re-offers on decline
      offerModelPull(data.configured_model);
    }
  } catch {
    $("ollama-dot").className = "err";
    $("model-badge-text").textContent = "Model: (unknown)";
  }
}

// ── Missing-model startup prompt ──────────────────────────────────────────────
// The configured model (config.yaml) isn't pulled on this Ollama server at
// all -- offer to pull it right here instead of narration just failing the
// first time anyone tries to play. See GET /api/admin/ollama/status's
// configured_model_installed and POST /api/admin/ollama/pull.
function offerModelPull(model) {
  $("model-pull-name").textContent = model;
  $("model-pull-prompt").classList.remove("hidden");
  $("model-pull-progress").classList.add("hidden");
  $("model-pull-done").classList.add("hidden");
  $("model-pull-modal").classList.remove("hidden");
}

function declineModelPull() {
  $("model-pull-modal").classList.add("hidden");
}

async function startModelPull() {
  const model = $("model-pull-name").textContent;
  $("model-pull-prompt").classList.add("hidden");
  $("model-pull-progress").classList.remove("hidden");
  const statusEl = $("model-pull-status");
  const barEl = $("model-pull-bar");
  statusEl.textContent = "Starting…";

  try {
    const res = await fetch("/api/admin/ollama/pull", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model }),
    });
    if (!res.ok || !res.body) throw new Error(res.statusText);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const payload = line.slice(6).trim();
        if (payload === "[DONE]") continue;
        let progress;
        try { progress = JSON.parse(payload); } catch { continue; }
        if (progress.status === "error") {
          statusEl.textContent = `Error: ${progress.error}`;
          return;
        }
        statusEl.textContent = progress.status || "";
        if (progress.total > 0) {
          const pct = Math.round((progress.completed / progress.total) * 100);
          barEl.style.width = `${pct}%`;
          statusEl.textContent = `${progress.status} (${pct}%)`;
        }
        if (progress.status === "success") {
          $("model-pull-progress").classList.add("hidden");
          $("model-pull-done").classList.remove("hidden");
          await checkOllama();
        }
      }
    }
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  }
}

// ── Ollama model picker ────────────────────────────────────────────────────────
// Switching the active inference model affects every connected player and
// every campaign on this server (one shared LLM client), same reasoning as
// the campaign picker's PIN gate below -- reuse that same PIN rather than
// introducing a second one.
async function openModelPicker() {
  const pin = prompt("Enter PIN to change the inference model:");
  if (pin === null) return; // cancelled
  try {
    const result = await post("/api/admin/verify-campaigns-pin", { pin });
    if (!result.valid) {
      alert("Incorrect PIN.");
      return;
    }
  } catch (err) {
    alert(`Could not verify PIN: ${err.message}`);
    return;
  }

  let status;
  try {
    status = await get("/api/admin/ollama/status");
  } catch (err) {
    alert(`Could not reach Ollama: ${err.message}`);
    return;
  }
  if (!status.available) {
    alert("Ollama is not reachable right now.");
    return;
  }

  $("model-base-url").textContent = status.base_url;
  const select = $("model-select");
  select.innerHTML = "";
  status.available_models.forEach(name => {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = name;
    if (name === status.configured_model) opt.selected = true;
    select.appendChild(opt);
  });

  $("model-modal").classList.remove("hidden");
}

async function switchOllamaModel() {
  const model = $("model-select").value;
  if (!model) return;
  try {
    await post("/api/admin/ollama/model", { model });
    $("model-modal").classList.add("hidden");
    await checkOllama();
    alert(`Switched to ${model}. It may take a moment to finish loading into memory.`);
  } catch (err) {
    alert(`Could not switch model: ${err.message}`);
  }
}

// ── Chat log ──────────────────────────────────────────────────────────────────
function addMessage(type, text) {
  const log = $("chat-log");
  const div = document.createElement("div");
  div.className = `msg msg-${type}`;
  div.textContent = text;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  return div;
}

function addSystem(text) { addMessage("system", text); }

// What a completed story step has to say when no reply is being written (walking in, taking something, Continue):
// what happened is narration, shown and read aloud like any other; the engine's own progress lines stay system lines.
const _PROGRESS_LINE = /^(──|Part finished|The story moves forward|Story complete)/;
function showStoryNotices(notices) {
  const told = (notices || []).filter(n => !_PROGRESS_LINE.test(n)).join("\n\n");   // one block: one reading
  if (told) {
    const block = addMessage("dm", told);
    attachTtsControls(block, told, null);
    if (tts.available && tts.autoread) replayNarration(block, told, block.querySelector(".tts-btn"));
  }
  (notices || []).filter(n => _PROGRESS_LINE.test(n)).forEach(addSystem);
}

// A single, continuously-updated status line narrating character setup
// (claim -> session -> world data -> first look) between the Create
// Character modal closing and autoAction's own chat-log status taking
// over. Confirmed real: that gap runs a dozen sequential fetches with
// nothing on screen, reading as a hang. Always kept as the LAST log
// entry (removed and re-added each call) so it never sits stale above a
// permanent breadcrumb like "Started Session N".
let _setupStatusDiv = null;
function _showSetupStatus(text) {
  if (_setupStatusDiv) _setupStatusDiv.remove();
  _setupStatusDiv = addMessage("system", text);
  _setupStatusDiv.classList.add("msg-status-pending");
}
function _clearSetupStatus() {
  if (_setupStatusDiv) { _setupStatusDiv.remove(); _setupStatusDiv = null; }
}

// The mechanical result of a roll the engine made this turn -- Persuasion
// check, attack, save. Shown verbatim as its own colour-coded callout,
// never left to (or softened by) the narrator's prose. `dice` is the
// struct from narrator._execute_roll.
function _fmtMod(m) { m = Number(m) || 0; return (m >= 0 ? "+" : "−") + Math.abs(m); }
function addRoll(dice, who, beforeEl) {
  if (!dice || typeof dice !== "object") return null;
  const log = $("chat-log");
  const div = document.createElement("div");
  const failed = dice.outcome === "failure" || dice.outcome === "miss";
  div.className = "msg msg-roll roll-outcome " + (failed ? "roll-fail" : "roll-pass");
  const check = String(dice.check || "check").replace(/\b\w/, c => c.toUpperCase());
  const verdict = { success: "SUCCESS", failure: "FAILED", hit: "HIT",
                    critical: "CRITICAL HIT", miss: "MISS" }[dice.outcome]
                  || String(dice.outcome || "").toUpperCase();
  const head = document.createElement("div");
  head.className = "roll-head";
  head.textContent = `🎲 ${who ? who + " — " : ""}${check}: ${verdict}`;
  const detail = document.createElement("div");
  detail.className = "roll-detail";
  let line = `rolled ${dice.total}`;
  if (dice.d20 != null) line += ` (d20 ${dice.d20}, ${_fmtMod(dice.modifier)})`;
  if (dice.dc != null) line += `  vs DC ${dice.dc}`;
  if (dice.damage != null) line += `  ·  ${dice.damage} damage`;
  detail.textContent = line;
  div.appendChild(head);
  div.appendChild(detail);
  if (beforeEl && beforeEl.parentNode === log) log.insertBefore(div, beforeEl);
  else log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  return div;
}
function addPlayerMsg(text) { return addMessage("player", text); }

// One or two verbatim source-material lines spoken in a room, shown as a
// scene-setting epigraph the first time a protagonist player arrives
// (app/api/world.py's move handler -> newLoc.context_quotes). Reuses the
// .encounter-excerpt blockquote styling.
function addArrivalEpigraph(quotes) {
  if (!Array.isArray(quotes) || quotes.length === 0) return;
  const log = $("chat-log");
  const div = document.createElement("div");
  div.className = "msg msg-system";
  let added = 0;
  quotes.forEach(q => {
    if (!q || !q.text) return;
    const bq = document.createElement("blockquote");
    bq.className = "encounter-excerpt arrival-epigraph";
    bq.textContent = "“" + q.text + "”";
    const cite = document.createElement("cite");
    cite.className = "encounter-excerpt-citation";
    cite.textContent = [q.npc, q.citation].filter(Boolean).join(", ");
    bq.appendChild(cite);
    div.appendChild(bq);
    added++;
  });
  if (!added) return;
  const hdr = document.createElement("div");
  hdr.className = "arrival-epigraph-header";
  hdr.textContent = "As it was told";
  div.insertBefore(hdr, div.firstChild);
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

// The "how to play" card shown when the player types `help`. Kept here (not
// an LLM turn) so it's instant and always accurate; the action box just
// points here instead of listing every command in its placeholder.
function addHelp() {
  const log = $("chat-log");
  const div = document.createElement("div");
  div.className = "msg msg-help";
  div.innerHTML = `
    <p>Just type what your character does, in plain language — "I search the desk",
      "I ask the guard about the noise", "I climb the wall". The Narrator takes it from there.</p>
    <h4>Commands</h4>
    <ul>
      <li><code>/look</code> — re-describe the room and who's here (same as the 🔍 Look Around button)</li>
      <li><code>/hint</code> — a nudge toward your current objective (same as the 💡 Hint button)</li>
      <li><code>/say &lt;message&gt;</code> — talk to the other players in the room; this does not go to the Narrator</li>
      <li><code>/arch &lt;change&gt;</code> — reshape the running story on the fly (needs the campaigns PIN)</li>
      <li><code>rest</code> — take a long rest to recover all HP (out of combat)${_isNonFantasy() ? " (same as the 🌙 Rest button)" : ""}</li>
      <li><code>help</code> — show this panel</li>
    </ul>
    <h4>Good to know</h4>
    <ul>
      <li>Tap a die (d20, d6…) or type notation like <code>2d6+3</code> and <b>Roll</b> for a manual roll.</li>
      <li>The 🎯 <b>Objective</b> badge up top is your current goal; 📖 <b>About</b> has notes on the source book.</li>
      <li>Combat starts on its own when a fight breaks out — you'll get action buttons. <b>⚔ Start Combat</b> forces one.</li>
      <li>You arrive somewhere "blind" — use <code>/look</code> or the button before acting so the Narrator knows what you can see.</li>
      <li>${_isNonFantasy()
        ? "Type <code>rest</code> or tap 🌙 <b>Rest</b> for a long rest — restores all HP. Out of combat only."
        : "Short Rest / Long Rest are on the character panel; a long rest restores HP and spell slots."}</li>
    </ul>`;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  return div;
}

// Phase-progress labels for a turn in flight -- a local model can take many
// seconds to respond with nothing else visible, so these fill that gap
// instead of leaving the request looking hung. Shown for both the acting
// player's own view and anyone else watching the same room.
function _statusLabel(status) {
  switch (status) {
    case "sending":    return "Sending your action to the Narrator…";
    case "waiting":    return "Waiting for the Narrator to respond…";
    case "queued":     return "Waiting for another player's turn to finish…";
    case "processing": return "Reviewing the response…";
    // Translation is its own local-model call, on top of narration --
    // called out explicitly since a cold/first-use local model can take a
    // couple of minutes to load, and this step alone can look like a hang
    // otherwise (confirmed real: reported as "nothing is loading").
    case "translating": return "Translating… (a local model can take a minute or two if it's still loading)";
    default:           return "Thinking…";
  }
}

// ── Narration text-to-speech ("Read to me") ──────────────────────────────────
// Per-browser player preference. The audio itself is synthesised server-side
// (Kokoro via /api/tts/*) and content-addressed, so repeat plays and other
// players in the same room are served from the server's cache.
const tts = {
  available: false,
  voices: [],
  // null until renderTtsVoices resolves the server default (which is the
  // player's own last saved choice, persisted server-side). A stored
  // per-browser value wins for an instant first paint.
  voice: localStorage.getItem("tts.voice") || null,
  speed: parseFloat(localStorage.getItem("tts.speed")) || null,
  autoVoice: false,       // the current voice was chosen by _applyProtagonistVoice, not by the player
  baseVoice: null,        // the player's usual voice, before matching it to a character
  autoread: (localStorage.getItem("tts.autoread") === "1") ? true
          : (localStorage.getItem("tts.autoread") === "0") ? false : null,
  audio: null,   // the currently-playing handle (Web Audio wrapper, or _el)
  _el: null,     // ONE persistent HTMLAudioElement, reused across turns (fallback path)
  _warmed: false,
  _ctx: null,    // ONE shared Web Audio context -- the primary playback path
  _node: null,   // the currently-playing AudioBufferSourceNode
  _keepAlive: null, // permanent silent loop keeping the output device awake
};

// The HTMLAudioElement reliably swallows the first ~1 s of a freshly-loaded
// clip on some machines, no matter how much leading silence the server pads
// in (confirmed repeatedly on Windows). Web Audio's AudioBufferSourceNode
// plays sample-accurately from 0 with no startup skip, so it is the primary
// path; the <audio> element remains only as a fallback when Web Audio or
// decodeAudioData is unavailable.
function _ttsCtx() {
  if (!tts._ctx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (AC) { try { tts._ctx = new AC(); } catch { tts._ctx = null; } }
    // Warm the combat-sfx sample cache (static/sfx/) the moment the shared
    // context first exists, so the first real combat hit of a session
    // doesn't stall on a network fetch -- see _sfxPreloadSamples below.
    if (tts._ctx) { try { _sfxPreloadSamples(tts._ctx); } catch { /* best-effort */ } }
  }
  return tts._ctx;
}

function _ttsStopNode() {
  if (tts._node) {
    try { tts._node.onended = null; tts._node.stop(); } catch {}
    tts._node = null;
  }
}

// Play a WAV ArrayBuffer via Web Audio. Returns a handle
// { duration, currentTime(), ended, stop() } or null if unavailable (the
// caller then falls back to the <audio> element).
const _ttsDebug = (...a) => { try { console.log("[tts]", ...a); } catch {} };

async function _ttsPlayViaWebAudio(arrayBuf, { onended } = {}) {
  const ctx = _ttsCtx();
  if (!ctx || !arrayBuf) { _ttsDebug("webaudio unavailable -> fallback", { ctx: !!ctx }); return null; }
  let buf;
  try {
    try { await ctx.resume(); } catch (e) { _ttsDebug("ctx.resume threw", e); }
    _ttsKeepDeviceAwake(ctx);
    // decodeAudioData detaches the buffer it's given -- pass a copy so the
    // caller's ArrayBuffer stays usable (e.g. for a download fallback).
    buf = await ctx.decodeAudioData(arrayBuf.slice(0));
  } catch (e) { _ttsDebug("decodeAudioData failed -> fallback", e); return null; }
  _ttsStopNode();
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(ctx.destination);
  const startAt = ctx.currentTime + 0.05;   // small scheduling cushion

  // Wake-up blip: a quiet, ramped tone that plays through the clip's ~1 s
  // of leading silence. If the OS output device was asleep, THIS is what it
  // wakes on -- so by the time the actual speech arrives the device is
  // already emitting and nothing at the head is swallowed. ~-46 dBFS peak,
  // 300 Hz, fully enveloped so there's no click: inaudible in practice.
  try {
    const osc = ctx.createOscillator();
    const og = ctx.createGain();
    osc.frequency.value = 200;
    og.gain.setValueAtTime(0, startAt);
    og.gain.linearRampToValueAtTime(0.004, startAt + 0.03);
    og.gain.linearRampToValueAtTime(0, startAt + 0.35);
    osc.connect(og).connect(ctx.destination);
    osc.start(startAt);
    osc.stop(startAt + 0.4);
  } catch { /* non-fatal */ }
  let done = false;
  src.onended = () => {
    if (done) return;
    done = true;
    if (tts._node === src) tts._node = null;
    if (onended) { try { onended(); } catch {} }
  };
  src.start(startAt);
  tts._node = src;
  _ttsDebug("webaudio start", {
    ctxState: ctx.state, ctxRate: ctx.sampleRate, bufRate: buf.sampleRate,
    duration: +buf.duration.toFixed(2), startAt: +startAt.toFixed(3), now: +ctx.currentTime.toFixed(3),
  });
  // Sample the real playback position shortly after nominal start -- if this
  // is much past 0, the output device swallowed the head despite everything.
  setTimeout(() => {
    _ttsDebug("webaudio +250ms", {
      ctxState: ctx.state,
      elapsedSinceStart: +(ctx.currentTime - startAt).toFixed(3),
    });
  }, 250);
  return {
    duration: buf.duration,
    // A getter (not a method), so this handle is drop-in wherever the code
    // reads `audio.currentTime` / `audio.ended` on an HTMLAudioElement.
    get currentTime() { return Math.max(0, Math.min(buf.duration, ctx.currentTime - startAt)); },
    get ended() { return done || (ctx.currentTime - startAt) >= buf.duration; },
    pause() { this.stop(); },
    stop() {
      done = true;
      try { src.onended = null; src.stop(); } catch {}
      if (tts._node === src) tts._node = null;
    },
  };
}

// A 50 ms silent clip. Playing it once through the shared audio element on
// the first user gesture spins up the browser's audio-output pipeline, so
// the first real narration clip isn't clipped while the device wakes.
// Confirmed real: on some Windows machines the first ~1 s of speech was
// swallowed despite the server's ~0.5 s of leading silence pad.
const _TTS_SILENT_WAV = "data:audio/wav;base64,UklGRkQDAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YSADAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=";

function _ttsEl() {
  if (!tts._el) {
    tts._el = new Audio();
    tts._el.preload = "auto";
  }
  return tts._el;
}

// Point the shared element at a new clip and wait for THAT clip's own
// metadata before returning. Reusing one <audio> across turns means the
// previous clip's readyState/duration/currentTime are still on the
// element; without this, playback could start against that stale state
// and skip the first ~second of the new clip ("it picks up on the
// second or third word"). Always waits -- never trusts the stale
// readyState -- and forces currentTime to 0.
async function _ttsLoad(a, url) {
  try { a.pause(); } catch {}
  a.src = url;
  try { a.load(); } catch {}
  await new Promise((res) => {
    let settled = false;
    const fin = () => {
      if (settled) return;
      settled = true;
      a.removeEventListener("loadedmetadata", fin);
      a.removeEventListener("canplay", fin);
      res();
    };
    a.addEventListener("loadedmetadata", fin);
    a.addEventListener("canplay", fin);
    setTimeout(fin, 3000);
  });
  try { a.currentTime = 0; } catch {}
}

// A permanent, silent, looping source that keeps the OS audio output device
// awake for as long as the tab lives. Without it, an idle sound device on
// Windows takes up to ~1 s to actually start emitting samples after a clip
// begins -- swallowing the whole first word no matter how much digital
// leading silence the file carries or how sample-accurately Web Audio starts
// it. Started once, on the first user gesture, and never stopped.
function _ttsKeepDeviceAwake(ctx) {
  if (!ctx || tts._keepAlive) return;
  try {
    const buf = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate); // 1 s of zeros
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.loop = true;
    // A hair above zero -- some drivers still idle a strictly-silent stream.
    const g = ctx.createGain();
    // ~-52 dBFS: inaudible in any real listening condition, but a real
    // (non-zero) stream the OS mixer won't treat as silence and idle the
    // output device for -- which is what swallows the first word.
    g.gain.value = 0.0025;
    src.connect(g).connect(ctx.destination);
    src.start(0);
    tts._keepAlive = src;
  } catch { /* non-fatal -- worst case is the pre-existing first-word latency */ }
}

// Persist the chosen voice + speed server-side so it becomes the game's
// default on every browser, not just this one. Fire-and-forget; the
// localStorage copy is what makes the change instant here.
let _ttsPrefsTimer = null;
function _saveTtsPrefs() {
  clearTimeout(_ttsPrefsTimer);
  _ttsPrefsTimer = setTimeout(() => {
    fetch("/api/tts/prefs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ voice: tts.autoVoice ? tts.baseVoice : tts.voice, speed: tts.speed }),
    }).catch(() => {});
  }, 400);
}

async function _ttsWarm() {
  if (tts._warmed || !tts.available) return;
  // Unlock / resume the Web Audio context on this gesture (the primary path).
  const ctx = _ttsCtx();
  if (ctx) {
    try {
      await ctx.resume();
      const b = ctx.createBuffer(1, 1, 22050);
      const s = ctx.createBufferSource();
      s.buffer = b; s.connect(ctx.destination); s.start(0);
      _ttsKeepDeviceAwake(ctx);
    } catch { /* unlocked on the next real play */ }
  }
  const el = _ttsEl();
  try {
    // UNmuted playback of an all-zero clip: inaudible, but it actually
    // opens the output device (a muted clip can be optimised away).
    el.src = _TTS_SILENT_WAV;
    await el.play();
    await new Promise((r) => { el.addEventListener("ended", r, { once: true }); setTimeout(r, 300); });
    tts._warmed = true;   // only latch success -- a blocked play() retries on the next gesture
  } catch { /* autoplay not yet unlocked -- next gesture / real play warms it */ }
  finally { try { el.pause(); } catch {} el.removeAttribute("src"); }
}

async function initTts() {
  let data;
  try { data = await (await fetch("/api/tts/voices")).json(); }
  catch { return; }
  tts.available = !!data.available;
  const badge = $("tts-badge");
  if (!badge) return;
  if (!tts.available) { badge.classList.add("hidden"); return; }
  badge.classList.remove("hidden");

  tts.voices = data.voices || [];
  if (!tts.voice || !tts.voices.some(v => v.id === tts.voice)) {
    tts.voice = data.default_voice || (tts.voices[0] && tts.voices[0].id) || null;
  }
  // No stored per-browser choice -> follow the server's default.
  if (tts.autoread === null) tts.autoread = !!data.autoread_default;

  const sel = $("tts-voice-select");
  sel.innerHTML = "";
  const byLang = {};
  for (const v of tts.voices) (byLang[v.language] ||= []).push(v);
  for (const [lang, list] of Object.entries(byLang)) {
    const og = document.createElement("optgroup");
    og.label = lang;
    for (const v of list) {
      const o = document.createElement("option");
      o.value = v.id;
      o.textContent = `${v.label} · ${v.gender}${v.recommended ? " ★" : ""}`;
      og.appendChild(o);
    }
    sel.appendChild(og);
  }
  // No per-browser speed stored -> use the game default from the server.
  if (tts.speed == null) tts.speed = parseFloat(data.default_speed) || 1.0;

  if (tts.voice) sel.value = tts.voice;
  $("tts-speed").value = tts.speed;
  $("tts-speed-label").innerHTML = tts.speed.toFixed(2) + "×";
  $("tts-autoread").checked = tts.autoread;

  // initTts() is fired-and-forgotten from DOMContentLoaded (never awaited),
  // so a campaign already selected/auto-rejoined by the time this resolves
  // would otherwise have called _enforceCampaignVoiceLanguage() while
  // tts.voices was still empty -- that call silently no-ops instead of
  // retrying, so re-run it now that voices actually exist. Idempotent/cheap
  // when there was nothing to do.
  _enforceCampaignVoiceLanguage();
  if (state.character) _applyProtagonistVoice(state.character.id);   // the character may have loaded first

  // .onX (not addEventListener) so re-running renderTtsVoices doesn't stack handlers.
  sel.onchange = () => {
    tts.voice = sel.value;
    tts.autoVoice = false;
    tts.baseVoice = tts.voice;
    localStorage.setItem("tts.voice", tts.voice);
    if (state.character) localStorage.setItem(`tts.voice.char.${state.character.id}`, tts.voice);
    _saveTtsPrefs();
  };
  $("tts-speed").oninput = () => {
    tts.speed = parseFloat($("tts-speed").value) || 1.0;
    $("tts-speed-label").innerHTML = tts.speed.toFixed(2) + "×";
    localStorage.setItem("tts.speed", String(tts.speed));
  };
  $("tts-speed").onchange = _saveTtsPrefs;   // persist once the slider is released
  $("tts-autoread").addEventListener("change", () => {
    tts.autoread = $("tts-autoread").checked;
    localStorage.setItem("tts.autoread", tts.autoread ? "1" : "0");
    if (tts.autoread) _ttsWarm();
  });

  // Warm the audio-output pipeline on the very first user gesture, so the
  // first narration clip isn't clipped while the device wakes up. One-shot.
  const warmOnce = async () => {
    await _ttsWarm();
    if (tts._warmed) {
      document.removeEventListener("pointerdown", warmOnce, true);
      document.removeEventListener("keydown", warmOnce, true);
    }
  };
  document.addEventListener("pointerdown", warmOnce, true);
  document.addEventListener("keydown", warmOnce, true);

  // Browsers suspend the AudioContext while the tab is hidden, and the OS
  // can re-idle the output device -- bringing back the first-word latency.
  // Resume + re-kick the keep-alive whenever the tab regains focus.
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible" && tts._ctx) {
      tts._ctx.resume().then(() => _ttsKeepDeviceAwake(tts._ctx)).catch(() => {});
    }
  });
}

function openTtsModal() {
  if (tts.available) $("tts-modal").classList.remove("hidden");
}

function ttsStop() {
  // Stop the Web Audio node (primary path) and pause the shared <audio>
  // element (fallback), clearing stale one-shot handlers -- but keep the
  // element and the audio context (their warmed device) alive.
  _ttsStopNode();
  const el = tts._el;
  if (el) {
    try { el.pause(); } catch {}
    el.onended = null; el.onerror = null;
  }
  tts.audio = null;
  document.querySelectorAll(".tts-btn.playing").forEach(b => {
    b.classList.remove("playing");
    b.textContent = b.dataset.idle;
  });
}

async function _ttsPlay(audioData, btn) {
  ttsStop();
  await _ttsWarm();
  const ab = (audioData instanceof Blob) ? await audioData.arrayBuffer() : audioData;
  if (btn) { btn.classList.add("playing"); btn.textContent = "■ Stop"; }
  const done = () => {
    if (btn) { btn.classList.remove("playing"); btn.textContent = btn.dataset.idle; btn.disabled = false; }
  };

  // Primary: Web Audio -- no first-second clip.
  const h = await _ttsPlayViaWebAudio(ab, { onended: () => { if (tts.audio === h) tts.audio = null; done(); } });
  if (h) { tts.audio = h; return; }

  // Fallback: the <audio> element.
  const url = URL.createObjectURL(new Blob([ab], { type: "audio/wav" }));
  const a = _ttsEl();
  tts.audio = a;
  const cleanup = () => {
    URL.revokeObjectURL(url);
    if (tts.audio === a) tts.audio = null;
    done();
  };
  await _ttsLoad(a, url);
  a.onended = cleanup;
  a.onerror = cleanup;
  try { await a.play(); } catch { cleanup(); }
}

async function ttsSample() {
  const btn = $("tts-sample-btn");
  const idle = "▶ Sample this voice";
  btn.disabled = true; btn.textContent = "Synthesising…";
  $("tts-modal-note").textContent = "";
  try {
    const res = await fetch(`/api/tts/sample?voice=${encodeURIComponent(tts.voice)}&speed=${tts.speed}`);
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
    await _ttsPlay(await res.blob(), null);
  } catch (e) {
    $("tts-modal-note").textContent = `Sample failed: ${e.message}`;
  } finally {
    btn.disabled = false; btn.textContent = idle;
  }
}

// Decode a base64 header carrying UTF-8 text (server: base64.b64encode(
// text.encode())) -- plain atob() maps each byte to one char code
// (Latin-1 style), which mangles any multi-byte character (em-dashes,
// curly quotes, ...) instead of reassembling it.
function _b64DecodeUtf8(b64) {
  const bin = atob(b64);
  const pct = Array.prototype.map.call(bin, c => "%" + c.charCodeAt(0).toString(16).padStart(2, "0")).join("");
  return decodeURIComponent(pct);
}

// Returns { blob, segments, nameSpans, cleanText } -- segments is the
// per-voice char/time map (null when the server didn't do multi-voice
// for this clip); nameSpans is every roster NPC's name mentioned in
// narration (not just where they speak), each tagged with their own
// voice, so their name can be colored the same as their dialogue;
// cleanText is the actual text synthesized (see its own comment below
// for why it can differ from `text`).
async function _ttsFetch(text, opts = {}) {
  const body = { text, voice: opts.voice || tts.voice, speed: opts.speed ?? tts.speed };
  if (opts.lead_ms != null) body.lead_ms = opts.lead_ms;
  if (opts.tail_ms != null) body.tail_ms = opts.tail_ms;
  if (opts.multivoice !== false && state.campaign && state.campaign.id) {
    body.campaign_id = state.campaign.id;   // quoted dialogue in character voices
    const loc = state.character && state.character.current_location;
    if (loc) body.location_id = loc;        // scope the voice cast to this scene
  }
  const res = await fetch("/api/tts/speak", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
  let segments = null;
  const hdr = res.headers.get("X-Tts-Segments");
  if (hdr) { try { segments = JSON.parse(atob(hdr)); } catch { /* ignore */ } }
  let nameSpans = null;
  const nameHdr = res.headers.get("X-Tts-Name-Spans");
  if (nameHdr) { try { nameSpans = JSON.parse(atob(nameHdr)); } catch { /* ignore */ } }
  // The actual text synthesized/segmented server-side -- clean_for_speech
  // (app/core/tts.py) isn't length-preserving (its "--"/":" pause-mark
  // substitution changes the character count), so segments' char_start/
  // char_end are offsets into THIS text, not necessarily `text` itself.
  // Confirmed live: a passage containing " -- " revealed its full body in
  // the paced reveal except the very last character, cut short by exactly
  // the length delta the substitution introduced upstream of it.
  let cleanText = text;
  const cleanHdr = res.headers.get("X-Tts-Clean-Text");
  if (cleanHdr) { try { cleanText = _b64DecodeUtf8(cleanHdr); } catch { /* ignore */ } }
  const buf = await res.arrayBuffer();
  return { buf, blob: new Blob([buf], { type: "audio/wav" }), segments, nameSpans, cleanText };
}

// Per-voice text color for the paced reveal below -- lets the player SEE
// which lines are which voice, not just hear it (asked for after a report
// of "a veritable chorus of voices at seemingly random times": this makes
// the actual, real set of distinct voices legible instead of just audible,
// including whether it's really as many/as random as it sounds).
// Assigned per TTS voice id (e.g. "bm_lewis"), so the same voice always
// gets the same color, every turn, every session (see _voiceColor below
// for how the assignment itself works and why it isn't a simple hash).
// Deliberately not red/green: those are already HOSTILE/alive-dot colors
// elsewhere in this UI. A scene never has anywhere near 16 speaking NPCs
// at once, so 16 colors only needs to cover that many concurrent voices,
// not the ~1,000-id cast pool -- but they still have to read as 16
// genuinely DIFFERENT colors side by side, not near-duplicates: this is
// 8 hues spread around the wheel (skipping the red/green bands) at a
// light pastel tone, then the same 8 hues again at a deeper, more
// saturated tone, so even the 9th-16th voice stays clearly distinct from
// both its hue-mate and its neighbors. First-seen assignment (below) uses
// the 8 pastels before ever reaching the second tier, so the common case
// (well under 8 speakers in a scene) never needs the closer second tier
// at all.
const _VOICE_COLORS = [
  "#eeb396", "#eee796", "#c2ee96", "#96eed8",
  "#96d0ee", "#969dee", "#c296ee", "#ee96e7",
  "#ec8451", "#ecdf51", "#9eec51", "#51ecc5",
  "#51b8ec", "#515dec", "#9e51ec", "#ec51df",
];
// Colors are assigned in the order each voice id is FIRST actually heard
// in THIS campaign, not by hashing the id -- the real cast pool is ~1,000
// multi-speaker-bank ids (app/core/tts_piper.py's _MULTI_BANKS), so a hash
// into 16 buckets makes two completely unrelated voices collide onto the
// same color constantly (confirmed real: reported as "voice changes but
// the color doesn't"). Persisted to localStorage per campaign so a
// character's color is still stable across turns and reloads.
function _voiceColorMapKey() {
  const cid = state.campaign?.id;
  return cid ? `tts.voiceColors.${cid}` : null;
}
function _loadVoiceColorMap() {
  const key = _voiceColorMapKey();
  if (!key) return {};
  try { return JSON.parse(localStorage.getItem(key)) || {}; } catch { return {}; }
}
function _saveVoiceColorMap(map) {
  const key = _voiceColorMapKey();
  if (!key) return;
  try { localStorage.setItem(key, JSON.stringify(map)); } catch { /* ignore */ }
}
function _voiceColor(voiceId) {
  if (!voiceId) return null;
  const map = _loadVoiceColorMap();
  if (voiceId in map) return _VOICE_COLORS[map[voiceId] % _VOICE_COLORS.length];
  const idx = Object.keys(map).length;
  map[voiceId] = idx;
  _saveVoiceColorMap(map);
  return _VOICE_COLORS[idx % _VOICE_COLORS.length];
}

// Splits each "narration" range at any nameSpans that fall inside it, so
// a character's NAME mentioned in narration ("Dana doesn't look up...")
// paints in the same color as her own dialogue, not the plain narrator
// color -- purely a rendering-time split. Audio pacing (_pacedReveal's
// own charAt) stays keyed on the ORIGINAL `segments` array, untouched;
// this only affects how many <span> elements a range turns into and
// what color each one gets.
function _splitRangesForNames(ranges, nameSpans) {
  if (!Array.isArray(nameSpans) || !nameSpans.length) return ranges;
  const out = [];
  for (const r of ranges) {
    if (r.role !== "narration") { out.push(r); continue; }
    const inside = nameSpans
      .filter((n) => n.char_start >= r.char_start && n.char_end <= r.char_end)
      .sort((a, b) => a.char_start - b.char_start);
    if (!inside.length) { out.push(r); continue; }
    let cursor = r.char_start;
    for (const n of inside) {
      if (n.char_start > cursor) out.push({ char_start: cursor, char_end: n.char_start, voice: r.voice, role: r.role, speaker: r.speaker });
      out.push({ char_start: n.char_start, char_end: n.char_end, voice: n.voice });
      cursor = n.char_end;
    }
    if (cursor < r.char_end) out.push({ char_start: cursor, char_end: r.char_end, voice: r.voice, role: r.role, speaker: r.speaker });
  }
  return out;
}

// ── Hold NPC movement on screen until the narration has been spoken ─────────
// The server moves an NPC the moment the narration text is generated, but the
// audio for that same turn is still playing (often a minute for a long
// exchange). Showing the move now makes people vanish from the "who's here"
// panel mid-sentence. While a narration is being read, loadPartyInRoom and
// loadNPCs hold off and run once, when the reading ends. A 2-minute limit
// stops a stalled clip from freezing the panels.
let _npcHoldSince = 0;
let _npcHoldPartyRoom = false;
let _npcHoldNpcTab = false;
const _NPC_HOLD_MAX_MS = 120000;
function _narrationSpeaking() {
  const live = (r) => !!r && !r.audioDone && !r.cancelled;
  try { return live(state.ttsReader) || live(_chapterTransitionReader); }
  catch { return live(state.ttsReader); }   // _chapterTransitionReader not initialised yet
}
function _holdNpcRefresh(kind) {
  if (!_narrationSpeaking()) { _npcHoldSince = 0; return false; }
  if (!_npcHoldSince) _npcHoldSince = Date.now();
  if (Date.now() - _npcHoldSince > _NPC_HOLD_MAX_MS) { _npcHoldSince = 0; return false; }
  if (kind === "party") _npcHoldPartyRoom = true; else _npcHoldNpcTab = true;
  return true;
}
function _flushHeldNpcRefresh() {
  if (_narrationSpeaking()) return;
  _npcHoldSince = 0;
  const party = _npcHoldPartyRoom, tab = _npcHoldNpcTab;
  _npcHoldPartyRoom = _npcHoldNpcTab = false;
  if (party) loadPartyInRoom();
  if (tab && _currentTab === "npcs") loadNPCs();
}

// Auto-read for one narration turn. When the acting client has auto-read on,
// the server skips its word-by-word typewriter and just sends the whole
// validated text ("narration_full"); this class holds the "Narrating…"
// status until the clip is synthesised, then types the text out with the
// blinking cursor, its position slaved to the audio's actual playback
// clock every frame so text and voice stay together. The "Read to me"
// button for the turn stays disabled ("Speaking…") until the clip finishes.
// Guards-off config: text streams normally and the clip is just played at
// [DONE] (speak()), with no reveal control.
class AutoReader {
  constructor() {
    this.div = null;
    this.log = null;
    this.started = false;
    this.cancelled = false;
    this.controls = false;    // owns the on-screen reveal (guards-on path)
    this._noControls = false; // set via drive(text, {noControls:true}) -- skip attachTtsControls
    this.revealDone = false;  // full text is on screen
    this.audioDone = false;   // the clip has finished (or never played)
    this.audio = null;
    this._raf = null;
    this._btn = null;
    this._span = null;
    this._text = "";
    this._onReveal = [];
  }
  setTarget(div, log) { this.div = div; this.log = log; }
  onRevealDone(cb) { (this.revealDone || this.cancelled) ? cb() : this._onReveal.push(cb); }
  // The turn's "Read to me" button -- kept disabled until the voice is done.
  bindButton(btn) {
    this._btn = btn;
    if (!this.audioDone && !this.cancelled) {
      btn.disabled = true;
      btn.textContent = "🔊 Speaking…";
    }
  }
  _markRevealDone() {
    if (this.revealDone) return;
    this.revealDone = true;
    if (this._raf) { cancelAnimationFrame(this._raf); this._raf = null; }
    // renderFinal (the onReveal callback) sets the definitive DOM; here just
    // guarantee the plain text is fully shown in case that is deferred.
    if (this._span) this._span.classList.remove("cursor-blink");
    for (const cb of this._onReveal.splice(0)) { try { cb(); } catch {} }
  }
  _markAudioDone() {
    if (this.audioDone) return;
    this.audioDone = true;
    if (this._btn) { this._btn.disabled = false; this._btn.textContent = this._btn.dataset.idle; }
    _flushHeldNpcRefresh();
  }
  cancel() {
    this.cancelled = true;
    if (this._raf) { cancelAnimationFrame(this._raf); this._raf = null; }
    if (this._detach) { try { this._detach(); } catch {} this._detach = null; }
    if (this.audio) { try { this.audio.pause(); } catch {} this.audio = null; }
    this._markAudioDone();
    this._markRevealDone();
  }

  drive(text, opts = {}) {       // guards-on: we own the reveal
    if (this.started || this.cancelled) return;
    this.started = true;
    this.controls = true;
    this._text = text;
    this._noControls = !!opts.noControls;
    this._go(text, true);
  }
  speak(text) {                 // guards-off / fallback: text already shown
    if (this.started || this.cancelled) return;
    this.started = true;
    this._text = text;
    this._go(text, false);
  }

  _dump(text) {
    if (!this.div || this.cancelled) return;
    this.div.textContent = text;
    this.div.classList.remove("cursor-blink", "msg-status-pending");
    if (this.log) this.log.scrollTop = this.log.scrollHeight;
  }

  async _go(text, drive) {
    let buf, segments = null, nameSpans = null, cleanText = text;
    // No pad override -- use the config default so this shares a cache
    // entry (and the coalesced synth) with the server's eager pre-warm.
    try { ({ buf, segments, nameSpans, cleanText } = await _ttsFetch(text, {})); }
    catch (e) {
      _ttsDebug("autoread _go: _ttsFetch failed, falling back to plain text", e);
      if (drive) this._dump(text);
      this._markAudioDone();
      this._markRevealDone();
      return;
    }
    if (this.cancelled) return;
    await _ttsWarm();
    if (this.cancelled) return;

    // ── Primary path: Web Audio ──────────────────────────────────────
    // Sample-accurate from 0 -- immune to the HTMLAudioElement bug where
    // the first ~1 s of a freshly-loaded clip is swallowed no matter how
    // much leading silence the server pads in.
    _ttsDebug("autoread _go", { drive, bytes: buf && buf.byteLength, warmed: tts._warmed });
    const h = await _ttsPlayViaWebAudio(buf, {
      onended: () => { this._markAudioDone(); },
    });
    if (h) {
      _ttsDebug("autoread using webaudio, dur", +h.duration.toFixed(2));
      if (this.cancelled) { h.stop(); return; }
      this.audio = h;
      this._detach = () => { try { h.stop(); } catch {} this._detach = null; };
      if (!drive) return;
      if (h.duration < 0.6) { this._dump(text); this._markRevealDone(); return; }
      this._pacedReveal(cleanText || text, h, h.duration, segments, nameSpans);
      return;
    }

    // ── Fallback path: the <audio> element ───────────────────────────
    const url = URL.createObjectURL(new Blob([buf], { type: "audio/wav" }));
    const a = _ttsEl();
    this.audio = a;

    // Full reset + wait for THIS clip's metadata (see _ttsLoad). Done
    // BEFORE wiring ended/error so _ttsLoad's own load() can't fire a
    // spurious error that aborts the turn.
    await _ttsLoad(a, url);
    if (this.cancelled) { try { URL.revokeObjectURL(url); } catch {} return; }

    const onEnded = () => { finish(); this._markAudioDone(); };
    const onError = () => { finish(); this._markAudioDone(); this._markRevealDone(); };
    const finish = () => {
      a.removeEventListener("ended", onEnded);
      a.removeEventListener("error", onError);
      try { URL.revokeObjectURL(url); } catch {}
      this._detach = null;
    };
    this._detach = finish;
    a.addEventListener("ended", onEnded);
    a.addEventListener("error", onError);

    let started = false;
    try { await a.play(); started = true; } catch { /* autoplay blocked */ }

    if (!drive) {
      if (!started) this._markAudioDone();
      return;
    }

    const dur = (a.duration && isFinite(a.duration)) ? a.duration : 0;
    if (!started || dur < 0.6) {
      this._dump(text);
      if (!started) this._markAudioDone();
      this._markRevealDone();
      return;
    }
    this._pacedReveal(cleanText || text, a, dur, segments, nameSpans);
  }

  _pacedReveal(text, audio, dur, segments, nameSpans) {
    if (!this.div) { this._markRevealDone(); return; }
    const div = this.div, log = this.log;
    const LEAD = 1.0, TAIL = 0.15;              // the silence pads in the clip (keep LEAD in sync with config.yaml tts.lead_silence_ms)
    const speakSpan = Math.max(0.3, dur - LEAD - TAIL);

    // With multi-voice narration the clip is segments of different voices
    // (and speeds), so map playback time -> cursor position piecewise
    // instead of linearly. Falls back to the linear map when the server
    // sent no segment data.
    const valid = Array.isArray(segments) && segments.length > 0
      && segments[segments.length - 1].end_ms > 0;
    const charAt = (tSec) => {
      const tMs = tSec * 1000;
      if (!valid) {
        const p = Math.max(0, Math.min(1, (tSec - LEAD) / speakSpan));
        return Math.round(p * text.length);
      }
      if (tMs <= segments[0].start_ms) return 0;
      for (const s of segments) {
        if (tMs < s.end_ms) {
          const f = (tMs - s.start_ms) / Math.max(1, s.end_ms - s.start_ms);
          return Math.round(s.char_start + Math.max(0, Math.min(1, f)) * (s.char_end - s.char_start));
        }
      }
      return text.length;
    };

    // Text reveals into one or more spans carrying the blinking cursor; the
    // "Read to me" controls sit below it, disabled, from the start of the
    // narration. The cursor lives ONLY on a span -- the bubble's own
    // cursor-blink (from ensureDiv) would render a second ▋ below the
    // controls bar. Every turn actually carries real segment data (POST
    // /api/tts/speak always calls synthesize_narration -- app/api/tts.py
    // -- even pure narration comes back as one segment tagged with the
    // narrator's own voice), so every voice gets colored the same way
    // (_voiceColor), narrator included -- not just turns that happen to
    // split into more than one voice.
    div.textContent = "";
    div.classList.remove("msg-status-pending", "cursor-blink");
    // Rendering-only: further split a narration range wherever a roster
    // NPC's name is mentioned in it, so the name paints in that
    // character's own color. `charAt` above stays keyed on the
    // ORIGINAL `segments` -- this never touches audio pacing.
    const ranges = valid
      ? _splitRangesForNames(segments, nameSpans)
      : [{ char_start: 0, char_end: text.length, voice: null }];
    const spans = ranges.map((r) => {
      const sp = document.createElement("span");
      const color = _voiceColor(r.voice);
      if (color) sp.style.color = color;
      // Hover to see who the game believes is speaking this line (so a wrong voice can be reported with its name).
      if (r.role === "speaker" && r.speaker) sp.title = `Voiced as ${r.speaker}`;
      else if (r.role === "narration") sp.title = "Narrator";
      div.appendChild(sp);
      return sp;
    });
    spans[spans.length - 1].classList.add("cursor-blink");
    this._span = spans[spans.length - 1];   // onRevealDone/cancel only need "the" span
    if (!this._noControls) attachTtsControls(div, text, this);
    else if (this._bar) div.appendChild(this._bar);   // a replay keeps its own button row under the text

    const endSec = valid ? segments[segments.length - 1].end_ms / 1000 : (LEAD + speakSpan);
    const paint = (c) => {
      let activeIdx = spans.length - 1;
      for (let i = 0; i < ranges.length; i++) {
        const r = ranges[i];
        const revealed = Math.max(0, Math.min(r.char_end, c) - r.char_start);
        spans[i].textContent = text.slice(r.char_start, r.char_start + revealed);
        if (activeIdx === spans.length - 1 && revealed < (r.char_end - r.char_start)) activeIdx = i;
      }
      spans.forEach((sp) => sp.classList.remove("cursor-blink"));
      spans[activeIdx].classList.add("cursor-blink");
    };
    const tick = () => {
      if (this.cancelled) return;
      const c = charAt(audio.currentTime);
      paint(Math.max(0, Math.min(text.length, c)));
      if (log) log.scrollTop = log.scrollHeight;
      if (c >= text.length || audio.ended || audio.currentTime >= endSec) {
        this._raf = null;
        paint(text.length);
        spans.forEach((sp) => sp.classList.remove("cursor-blink"));
        this._markRevealDone();
        return;
      }
      this._raf = requestAnimationFrame(tick);
    };
    this._raf = requestAnimationFrame(tick);
  }
}

// Begin a turn's auto-read, always stopping any still-playing previous one.
function startAutoRead() {
  if (state.ttsReader) { state.ttsReader.cancel(); state.ttsReader = null; }
  if (!(tts.available && tts.autoread)) return null;
  ttsStop();               // stop any manual "Read to me" / sample playback
  state.ttsReader = new AutoReader();
  return state.ttsReader;
}

// Backs the per-message "⏹ Stop" button (attachTtsControls, right next
// to "Read to me") -- per explicit user request, a single way to cut off
// whatever narration is CURRENTLY speaking (autoread, a chapter-
// transition note, or a manual "Read to me", regardless of which
// message's own Stop button was actually clicked) without waiting for it
// to finish or for the next turn to start. AutoReader.cancel() already
// both stops the audio AND instantly reveals the rest of that turn's
// text (see its own definition), so this covers "I've already heard it,
// let me skip ahead" in one click. A harmless no-op when nothing is
// actually playing.
function stopAllNarration() {
  if (state.ttsReader) { state.ttsReader.cancel(); state.ttsReader = null; }
  if (_chapterTransitionReader) { _chapterTransitionReader.cancel(); _chapterTransitionReader = null; }
  ttsStop();
}

async function speakNarration(text, btn) {
  if (btn && btn.classList.contains("playing")) { ttsStop(); return; }
  if (state.ttsReader) { state.ttsReader.cancel(); state.ttsReader = null; }
  if (btn) { btn.disabled = true; btn.textContent = "…"; }
  try {
    await _ttsPlay((await _ttsFetch(text)).blob, btn);
  } catch (e) {
    if (btn) { btn.disabled = false; btn.textContent = btn.dataset.idle; }
    addSystem(`Narration audio failed: ${e.message}`);
  }
}

// "Read to me" on a finished bubble: play it the way it first arrived -- the voices, the cursor following the words and
// each speaker's color -- then put the bubble back exactly as it was. Pressing the button again stops it.
async function replayNarration(div, text, btn) {
  if (btn && btn.classList.contains("playing")) { ttsStop(); return; }
  if (state.ttsReader && state.ttsReader.div === div && !state.ttsReader.audioDone) { state.ttsReader.cancel(); return; }
  if (state.ttsReader) { state.ttsReader.cancel(); state.ttsReader = null; }
  ttsStop();
  const bar = div.querySelector(".tts-controls");
  if (!div || !bar || !tts.available) { return speakNarration(text, btn); }
  const saved = [...div.childNodes].filter((n) => n !== bar);
  const reader = new AutoReader();
  reader.setTarget(div, $("chat-log"));
  reader._bar = bar;
  reader.bindButton(btn);
  state.ttsReader = reader;
  reader.onRevealDone(() => {
    div.textContent = "";
    saved.forEach((n) => div.appendChild(n));
    div.appendChild(bar);
    if (state.ttsReader === reader) state.ttsReader = null;
  });
  reader.drive(text, { noControls: true });
}

async function downloadNarration(text, btn) {
  btn.disabled = true;
  try {
    const url = URL.createObjectURL((await _ttsFetch(text)).blob);
    const a = document.createElement("a");
    a.href = url; a.download = "narration.wav";
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 15_000);
  } catch (e) {
    addSystem(`Narration download failed: ${e.message}`);
  } finally {
    btn.disabled = false;
  }
}

// Append the "🔊 Read to me" / "⬇" controls to a finished narration bubble.
// Idempotent; a no-op when TTS is unavailable or the text is empty. When
// `reader` is a still-speaking auto-read for this turn, the play button is
// shown disabled ("Speaking…") and re-enabled when that clip finishes.
function attachTtsControls(div, text, reader) {
  if (!div || !text || !text.trim()) return;
  if (div.querySelector(".tts-controls")) return;
  const bar = document.createElement("div");
  bar.className = "tts-controls";

  let play = null;
  if (tts.available) {
    play = document.createElement("button");
    play.className = "tts-btn";
    play.dataset.idle = "🔊 Read to me";
    play.textContent = play.dataset.idle;
    play.title = "Play this narration aloud";
    play.addEventListener("click", () => replayNarration(div, text, play));
    bar.appendChild(play);

    // Same class/size as "Read to me" (not .tts-dl's smaller padding) --
    // per explicit user request, sits right next to it. Always stops
    // whatever narration is CURRENTLY playing, not necessarily this
    // specific bubble's own clip -- see stopAllNarration().
    const stop = document.createElement("button");
    stop.className = "tts-btn";
    stop.dataset.idle = "⏹ Stop";
    stop.textContent = stop.dataset.idle;
    stop.title = "Stop the narration currently playing";
    stop.addEventListener("click", () => stopAllNarration());
    bar.appendChild(stop);
  }

  // Same look and row as the two above, to their right (user request): takes this narrator block off the
  // screen for good. The chat log is never replayed from the server, so removing the element is permanent.
  // Present even when narration audio is unavailable. If this very block is being read aloud, stop it first.
  const hide = document.createElement("button");
  hide.className = "tts-btn";
  hide.dataset.idle = "Hide";
  hide.textContent = hide.dataset.idle;
  hide.title = "Remove this block from the screen";
  hide.addEventListener("click", () => {
    if (reader && !reader.audioDone && !reader.cancelled) {
      try { reader.cancel(); } catch { /* already finished */ }
      if (state.ttsReader === reader) state.ttsReader = null;
    }
    if (play && play.classList.contains("playing")) ttsStop();
    div.remove();
  });
  bar.appendChild(hide);

  if (tts.available) {
    const dl = document.createElement("button");
    dl.className = "tts-btn tts-dl";
    dl.dataset.idle = "⬇";
    dl.textContent = "⬇";
    dl.title = "Download this narration as a .wav file";
    dl.addEventListener("click", () => downloadNarration(text, dl));
    bar.appendChild(dl);
  }

  div.appendChild(bar);

  if (play && reader && !reader.audioDone && !reader.cancelled) reader.bindButton(play);
}

// Stream a DM response — returns the final text
// A web lookup is never made without a yes to that very request: show what would be looked up and ask.
function confirmWebSearch(who, query) {
  return confirm(`${who} would like to look up information on "${query}" using a web search tool.\nDo you want to allow this?`);
}

// The narrator is waiting for the answer before it finishes its reply.
async function answerWebSearch(sessionId, ask) {
  const allow = confirmWebSearch("The narrator", ask.query);
  try {
    const result = await post(`/api/play/${sessionId}/web-search`, { id: ask.id, allow });
    if (allow && !result.accepted) addSystem("That question had timed out, so nothing was looked up.");
  } catch (err) {
    addSystem(`Could not send your answer, so nothing will be looked up: ${err.message}`);
  }
}

async function streamDmResponse(sessionId, characterId, action, { isSystemAction = false, playerMsgDiv = null } = {}) {
  const log = $("chat-log");
  // Created lazily, on first real narration/status/error -- a turn that's
  // fully intercepted server-side (movement/item lockdown) only ever sends
  // a "notice" (rendered via addSystem, not a Narrator bubble) followed by
  // [DONE], and previously left a permanently blank Narrator div behind
  // since one was always created up front regardless of what came back.
  let div = null;
  function ensureDiv() {
    if (!div) {
      div = document.createElement("div");
      div.className = "msg msg-dm cursor-blink";
      div.textContent = "";
      log.appendChild(div);
    }
    return div;
  }

  return new Promise((resolve, reject) => {
    // is_system_action tells the server this text is the client's own
    // hardcoded "What is visible from X?" auto-look-around, not something
    // a player typed -- see app/models/campaign.py's ActionRequest and
    // NarratorAgent.process_action's skip_input_translation. Without this,
    // a non-English input campaign would try to translate this always-
    // English string as if it were written in that language.
    const body = JSON.stringify({
      character_id: characterId, client_id: state.clientId, action,
      ...(isSystemAction ? { is_system_action: true } : {}),
      // Lets the server pre-synthesise this turn's narration in the voice
      // this player will actually use, so "Read to me" is instant.
      ...(tts.available && tts.voice ? { tts_voice: tts.voice, tts_speed: tts.speed } : {}),
      // With auto-read on, the client drives its own reveal paced to the
      // audio -- tell the server to skip the typewriter for this stream.
      ...(tts.available && tts.autoread ? { tts_autoread: true } : {}),
    });
    const url  = `/api/play/${sessionId}/action`;

    // Use fetch with stream reading (EventSource doesn't support POST)
    fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
    }).then(async (res) => {
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        ensureDiv().textContent = `[Error: ${err.detail || res.statusText}]`;
        div.classList.remove("cursor-blink");
        reject(new Error(err.detail || res.statusText));
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let fullText = "";
      let encounterPending = false;
      let debugTranslation = null;
      // Notices that belong AFTER this turn's narration (chapter advance,
      // "the story moves forward") are held until the narration has
      // finished painting -- otherwise, with auto-read pacing a slow
      // on-screen reveal, they'd render below a bubble that's still
      // filling in, breaking the in-scene time order. A notice that
      // arrives with no narration in flight (a lockdown aside) renders
      // right away.
      const pendingNotices = [];
      const afterNarration = [];     // shown as their own blocks once the reply has finished (someone walks out)
      // Auto-read. On the guards-on path the server skips its typewriter and
      // sends only `tts_text` (the whole validated text); the reader owns
      // the on-screen reveal, pacing it to the synthesised audio. On
      // guards-off the text streams normally and is spoken at [DONE].
      const autoRead = startAutoRead();

      // Renders the finished bubble (linkified) + the Read-to-me controls.
      // Deferred until the audio-paced reveal completes when auto-read is
      // driving, so the button never appears mid-narration.
      function renderFinal() {
        if (!div) return;
        const bar = div.querySelector(".tts-controls");   // survive innerHTML
        div.classList.remove("cursor-blink", "msg-status-pending");
        div.innerHTML = linkifyRepeatOffer(
          linkifyFollowups(linkifyNarration(fullText))
        );
        highlightMentionedExit(fullText);
        if (debugTranslation) appendDebugTranslationLink(div, debugTranslation);
        if (bar) div.appendChild(bar);
        else attachTtsControls(div, fullText, autoRead);
        // Flush post-narration notices now that the bubble is painted, so
        // "── Chapter ──" / "the story moves forward" land in scene order.
        while (afterNarration.length) {
          const line = afterNarration.shift();
          const block = addMessage("dm", line);
          attachTtsControls(block, line, null);
          if (autoRead) replayNarration(block, line, block.querySelector(".tts-btn"));
        }
        while (pendingNotices.length) addSystem(pendingNotices.shift());
        log.scrollTop = log.scrollHeight;
      }
      function finalize() {
        if (autoRead && !autoRead.started) autoRead.speak(fullText);
        if (autoRead && autoRead.controls && !autoRead.revealDone) {
          autoRead.onRevealDone(renderFinal);
        } else {
          renderFinal();
        }
        if (encounterPending) offerBeginEncounter(encounterPending);
        if (state.pendingItemOffer) {
          renderItemOffer(state.pendingItemOffer);
          state.pendingItemOffer = null;
        }
        resolve(fullText);
      }

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop(); // keep incomplete last line

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const payload = line.slice(6).trim();
          if (payload === "[DONE]") {
            finalize();
            return;
          }
          try {
            const data = JSON.parse(payload);
            if (data.notice) {
              try { if (/press its button/i.test(data.notice)) highlightMentionedExit(data.notice.replace(/^To go to /, ""), true); } catch (e) {}
              // Private system message -- rendered distinctly from
              // narration, not in a Narrator bubble. Held until after the
              // narration reveal if there's narration this turn (see
              // pendingNotices); shown immediately otherwise.
              if (fullText.trim()) pendingNotices.push(data.notice);
              else addSystem(data.notice);
              continue;
            }
            if (data.encounter_pending) {
              encounterPending = data.encounter_pending;
              continue;
            }
            if (data.web_search_ask) {
              answerWebSearch(sessionId, data.web_search_ask);
              continue;
            }
            if (data.repeat_offer) {
              // The room description was suppressed as a repeat. Consumed
              // by finalize(), which linkifies the offer sentence.
              state.repeatOffer = data.repeat_offer;
              continue;
            }
            if (data.item_offer) {
              // An NPC handed the player something in the prose -- shown as
              // an Accept card after the narration; nothing enters the
              // inventory until the player clicks Accept.
              state.pendingItemOffer = data.item_offer;
              continue;
            }
            if (data.followups) {
              // Arrives before the narration text; consumed by finalize()
              // once the full reply is known, since the subjects have to be
              // matched against the finished prose.
              state.followups = data.followups;
              continue;
            }
            if (data.dice) {
              // The mechanical result of this turn's roll. Arrives just
              // before the narration that follows from it -- place the
              // callout above the (still pending) narration bubble.
              try { addRoll(data.dice, null, div); }
              catch (e) { console.error("addRoll failed", e, data.dice); }
              continue;
            }
            if (data.debug_translation) {
              // Only sent when the campaign's debug_translation setting is
              // on (app/world/language_settings.py). understood_input and
              // narrated_english can arrive as two separate events in the
              // same turn -- merge rather than overwrite.
              debugTranslation = { ...debugTranslation, ...data.debug_translation };
              continue;
            }
            if (data.display_action && playerMsgDiv) {
              // Only sent for autoAction's own system-generated text on a
              // non-English-input campaign -- swaps the already-shown
              // "You: ..." bubble (currently the raw English that was
              // actually sent) for its input-language translation, so it
              // reads consistently with what the player would have typed.
              playerMsgDiv.textContent = data.display_action;
              continue;
            }
            if (data.after_narration) {
              afterNarration.push(data.after_narration);
              continue;
            }
            if (data.tts_text) {
              // The complete validated narration. When auto-read is on the
              // server also skipped its typewriter, so the reader now owns
              // the reveal (paced to the audio); otherwise this is just an
              // early copy and the word stream below still drives the text.
              if (autoRead) {
                fullText = data.tts_text;
                autoRead.setTarget(ensureDiv(), log);
                if (div.classList.contains("msg-status-pending")) div.textContent = "Figuring out what to say…";
                autoRead.drive(data.tts_text);
              }
              continue;
            }
            if (data.status) {
              ensureDiv().textContent = _statusLabel(data.status);
              div.classList.add("msg-status-pending");
              log.scrollTop = log.scrollHeight;
            }
            if (data.text) {
              ensureDiv().classList.remove("msg-status-pending");
              fullText += data.text;
              if (!(autoRead && autoRead.controls)) {
                div.textContent = fullText; // safe textContent during streaming
                log.scrollTop = log.scrollHeight;
              }
            }
            if (data.error) {
              ensureDiv().textContent = `[Error: ${data.error}]`;
              div.classList.remove("cursor-blink");
              reject(new Error(data.error));
              return;
            }
          } catch { /* incomplete JSON */ }
        }
      }
      finalize();
    }).catch(reject);
  });
}

// A real, scripted location encounter (on_enter bandits/monsters, etc.)
// just triggered and was narrated -- offer a button to actually start it
// (app/api/combat.py POST /start-location-encounter), same as the
// existing manual Start Combat flow's confirmStartCombat(). `pending` is
// the SSE payload: `true`, or `{alt_approach_name}` when the encounter
// also has a real non-combat option (app/agents/narrator.py's
// _encounter_pending_payload) -- in that case a second "Attempt <name>"
// button is offered alongside it, same two-inline-buttons-in-one-system-
// log-div shape as the other log entries.
function offerBeginEncounter(pending) {
  const log = $("chat-log");
  const div = document.createElement("div");
  div.className = "msg msg-system";

  // Authored, static context (never LLM-generated -- see narrator.py's
  // _encounter_pending_payload) shown above the choice, when this specific
  // encounter has it. Most encounters have neither; div renders exactly as
  // before in that case.
  const situation = pending && typeof pending === "object" ? pending.situation : null;
  if (situation) {
    const p = document.createElement("p");
    p.className = "encounter-situation";
    p.textContent = situation;
    div.appendChild(p);
  }
  const excerpt = pending && typeof pending === "object" ? pending.book_excerpt : null;
  if (excerpt && excerpt.text) {
    const bq = document.createElement("blockquote");
    bq.className = "encounter-excerpt";
    bq.textContent = excerpt.text;
    const cite = document.createElement("cite");
    cite.className = "encounter-excerpt-citation";
    cite.textContent = excerpt.citation || "";
    bq.appendChild(cite);
    div.appendChild(bq);
  }

  const actions = document.createElement("div");
  actions.className = "encounter-actions";
  div.appendChild(actions);

  const btn = document.createElement("button");
  btn.className = "btn btn-danger encounter-begin";
  btn.textContent = "⚔ Begin Encounter";
  btn.onclick = async () => {
    btn.disabled = true;
    if (altBtn) altBtn.disabled = true;
    btn.textContent = "Starting…";
    try {
      const encounter = await post("/api/combat/start-location-encounter", {
        session_id: state.session.id,
        campaign_id: state.campaign.id,
        character_id: state.character.id,
      });
      _resetAutobattle(encounter);
      clearDiceLog();
      combatState.encounter = encounter;
      div.remove();
      addSystem("⚔ Combat begins! Roll for initiative…");
      (encounter.leading_npc_hints || []).forEach(line => addSystem(`⚔ ${line}`));
      await handleRespawnedPlayers(encounter.respawned_players, encounter.respawn_location_name);
      handleRespawnChoicePending(encounter.respawn_choice_pending);
      renderCombatTracker(encounter);
      appendDiceRows(encounter.rolls);
      playCombatSoundsForRolls(encounter.rolls);
    } catch (err) {
      btn.disabled = false;
      if (altBtn) altBtn.disabled = false;
      btn.textContent = "⚔ Begin Encounter";
      addSystem(`Encounter error: ${err.message}`);
    }
  };
  actions.appendChild(btn);

  let altBtn = null;
  const altName = pending && typeof pending === "object" ? pending.alt_approach_name : null;
  if (altName) {
    altBtn = document.createElement("button");
    altBtn.className = "btn btn-secondary encounter-other";
    altBtn.textContent = `🗣 Attempt ${altName}`;
    altBtn.onclick = async () => {
      btn.disabled = true;
      altBtn.disabled = true;
      altBtn.textContent = "Attempting…";
      // Made before the request: the chapter pop-up can arrive first, and it waits for a reading in progress.
      const reader = startAutoRead();
      try {
        const result = await post("/api/combat/attempt-alt-approach", {
          session_id: state.session.id,
          campaign_id: state.campaign.id,
          character_id: state.character.id,
        });
        if (result.settled) {
          // Settled without a fight: every offer of this one stays on screen, switched off.
          log.querySelectorAll(".encounter-begin, .encounter-other").forEach(b => {
            b.disabled = true;
            b.title = "Settled without a fight";
          });
          altBtn.textContent = `🗣 ${altName}`;
          // Unlike an ordinary turn (sendAction/autoAction), a successful
          // alt-approach never goes through streamDmResponse -- it's a
          // plain REST call -- so none of the panel refreshes an ordinary
          // turn triggers happened here on their own. Confirmed real: the
          // quest panel kept showing "Navigate a tense conversation with
          // Corvin" as incomplete after diplomacy had already resolved
          // it server-side (mark_encounter_resolved + advance_story both
          // ran correctly; nothing ever told this panel to re-fetch).
          await refreshQuests();
          await refreshStoryProgress();
          await refreshObjectiveBadge();
          await loadPartyInRoom();
        } else {
          // Failed -- the alt approach is spent, but the fight is still
          // there; leave Begin Encounter clickable as the consequence.
          altBtn.remove();
          btn.disabled = false;
        }
        // What happened is told (and read) as narration, not as a small system note.
        if (result.narration) {
          const told = addMessage("dm", result.narration);
          if (reader) {
            reader.setTarget(told, log);
            attachTtsControls(told, result.narration, reader);
            reader.speak(result.narration);
          } else {
            attachTtsControls(told, result.narration, null);
          }
        } else if (reader) {
          reader.cancel();
        }
      } catch (err) {
        if (reader) reader.cancel();
        btn.disabled = false;
        altBtn.disabled = false;
        altBtn.textContent = `🗣 Attempt ${altName}`;
        addSystem(`Encounter error: ${err.message}`);
      }
    };
    actions.appendChild(altBtn);
  }

  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

// An NPC handed the player something in the narration -- see
// app/agents/narrator.py's item-handover detection. Nothing is in the
// inventory yet; Accept posts to /api/characters/{id}/item-offer/accept
// (the only place the grant happens), Decline just clears it.
function renderItemOffer(offer) {
  if (!offer || !Array.isArray(offer.items) || !offer.items.length || !state.character) return;
  const log = $("chat-log");
  const div = document.createElement("div");
  div.className = "msg msg-item-offer";
  const who = offer.from_npc ? esc(offer.from_npc) : "Someone";
  const coin = esc(offer.currency_label || "gp");
  const list = offer.items.map(it => {
    const cost = (it.price > 0) ? ` <span class="io-price">${it.price} ${coin}</span>` : "";
    return `<li><b>${esc(it.name)}</b>${it.description ? ` — ${esc(it.description)}` : ""}${cost}</li>`;
  }).join("");
  const total = Number(offer.total_price || 0);
  const many = offer.items.length > 1;
  const takeLabel = total > 0
    ? `Buy ${many ? "them" : "it"} — ${total} ${coin}`
    : `Take ${many ? "them" : "it"}`;
  div.innerHTML =
    `<p>${who} is handing you:</p><ul>${list}</ul>` +
    `<div class="item-offer-actions">` +
    `<button class="btn btn-secondary" data-act="accept">${takeLabel}</button>` +
    `<button class="btn" data-act="decline">${total > 0 ? "Decline" : `Leave ${many ? "them" : "it"}`}</button>` +
    `</div>`;
  const accept = div.querySelector('[data-act="accept"]');
  const decline = div.querySelector('[data-act="decline"]');
  accept.onclick = async () => {
    accept.disabled = decline.disabled = true;
    try {
      const r = await post(`/api/characters/${state.character.id}/item-offer/accept`, {});
      div.remove();
      addSystem(`📦 ${r.message || "Added to inventory."}`);
      await _reloadInventory();
    } catch (err) {
      accept.disabled = decline.disabled = false;
      addSystem(`Could not take the items: ${err.message}`);
    }
  };
  decline.onclick = async () => {
    accept.disabled = decline.disabled = true;
    try { await post(`/api/characters/${state.character.id}/item-offer/decline`, {}); } catch { /* non-fatal */ }
    div.remove();
  };
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

// Briefly highlights an exit button whose destination the narrator's
// response actually named -- the prompt now tells it to use these exact
// names when giving directions (app/llm/prompts.py ACTUAL EXITS section),
// so a real answer like "...head to Harrow Town..." can be pointed at
// visually, not just read as prose the player has to cross-reference
// against the exit list themselves.
// `sticky` (the player TYPED a move and was told to press the button): the button keeps pulsing until the player clicks
// an exit or leaves the room, and it survives the exits list being redrawn after each turn. Without it the glow is brief.
let _stickyExit = { room: null, names: new Set() };
function clearStickyExit() { _stickyExit = { room: null, names: new Set() }; }
function highlightMentionedExit(fullText, sticky) {
  const buttons = document.querySelectorAll("#location-exits .exit-btn");
  const room = state.character && state.character.current_location;
  buttons.forEach(btn => {
    const name = btn.dataset.destName;
    if (name && fullText.includes(name)) {
      btn.classList.add("exit-btn-mentioned");
      if (sticky) {
        if (_stickyExit.room !== room) _stickyExit = { room, names: new Set() };
        _stickyExit.names.add(name);
        try { btn.scrollIntoView({ block: "nearest" }); } catch (e) {}
      } else {
        setTimeout(() => btn.classList.remove("exit-btn-mentioned"), 8000);
      }
    }
  });
}

// Stream a hint response — same wire format as streamDmResponse, but hits
// /hint (private, not logged as a session event, not broadcast to the
// party) and renders with its own message style so it's visually distinct
// from real narration.
async function streamHintResponse(sessionId, characterId) {
  const log = $("chat-log");
  const div = document.createElement("div");
  div.className = "msg msg-hint cursor-blink";
  div.textContent = "";
  log.appendChild(div);

  return new Promise((resolve, reject) => {
    const body = JSON.stringify({ character_id: characterId });
    const url  = `/api/play/${sessionId}/hint`;

    fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
    }).then(async (res) => {
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        div.textContent = `[Error: ${err.detail || res.statusText}]`;
        div.classList.remove("cursor-blink");
        reject(new Error(err.detail || res.statusText));
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let fullText = "";
      // No player-typed input on this path, so only the narrated_english
      // half of debug_translation ever arrives here (see give_hint).
      let debugTranslation = null;
      // The hint is a private GM aside, not in-fiction narration -- never
      // spoken by auto-read and no "Read to me" control.

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop();

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const payload = line.slice(6).trim();
          if (payload === "[DONE]") {
            div.classList.remove("cursor-blink", "msg-status-pending");
            // Linkified only now that the full hint is in, same as
            // streamDmResponse -- doing this mid-stream on a partial line
            // would build a suggestion span around incomplete text.
            // linkifyHint (not the plain linkifyNarration every other
            // caller uses) so only "Talk to X" lines become clickable --
            // see its own comment for why a hint's "Go to X" lines must not.
            div.innerHTML = linkifyHint(fullText);
            if (debugTranslation) appendDebugTranslationLink(div, debugTranslation);
            log.scrollTop = log.scrollHeight;
            resolve(fullText);
            return;
          }
          try {
            const data = JSON.parse(payload);
            if (data.debug_translation) {
              debugTranslation = { ...debugTranslation, ...data.debug_translation };
              continue;
            }
            if (data.status) {
              div.textContent = _statusLabel(data.status);
              div.classList.add("msg-status-pending");
              log.scrollTop = log.scrollHeight;
            }
            if (data.text) {
              div.classList.remove("msg-status-pending");
              fullText += data.text;
              div.textContent = fullText; // safe textContent during streaming
              log.scrollTop = log.scrollHeight;
            }
            if (data.error) {
              div.textContent = `[Error: ${data.error}]`;
              div.classList.remove("cursor-blink");
              reject(new Error(data.error));
              return;
            }
          } catch { /* incomplete JSON */ }
        }
      }
      div.classList.remove("cursor-blink");
      div.innerHTML = linkifyHint(fullText);
      if (debugTranslation) appendDebugTranslationLink(div, debugTranslation);
      resolve(fullText);
    }).catch(reject);
  });
}

async function requestHint() {
  stopHintPulse();
  if (state.streaming || !state.session || !state.character) return;
  state.streaming = true;
  $("send-btn").disabled = true;
  $("hint-btn").disabled = true;
  try {
    await streamHintResponse(state.session.id, state.character.id);
  } catch (err) {
    addSystem(`Hint error: ${err.message}`);
  } finally {
    state.streaming = false;
    $("send-btn").disabled = false;   // Look Around is only a nudge now, never a lock
    $("hint-btn").disabled = false;
  }
}

// Stream a fresh, deterministic re-description of the current room and
// who's in it — same wire format as streamDmResponse, but hits
// /describe-room (no LLM call, so it can never be trimmed by the repeat
// guard) and renders as ordinary narration since it's in-fiction content,
// not a meta aside like the hint.
async function streamLookResponse(sessionId, characterId, auto = false) {
  const log = $("chat-log");
  const div = document.createElement("div");
  div.className = "msg msg-dm cursor-blink";
  div.textContent = "";
  log.appendChild(div);

  return new Promise((resolve, reject) => {
    const body = JSON.stringify({
      character_id: characterId,
      ...(auto ? { auto: true } : {}),
      ...(tts.available && tts.voice ? { tts_voice: tts.voice, tts_speed: tts.speed } : {}),
      ...(tts.available && tts.autoread ? { tts_autoread: true } : {}),
    });
    const url  = `/api/play/${sessionId}/describe-room`;

    fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
    }).then(async (res) => {
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        div.textContent = `[Error: ${err.detail || res.statusText}]`;
        div.classList.remove("cursor-blink");
        reject(new Error(err.detail || res.statusText));
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let fullText = "";
      // An on-enter encounter staged by the move is surfaced on this path
      // too, now that arriving no longer fires a narration turn of its own.
      let encounterPending = false;
      // Look Around has no player-typed input to translate, so only the
      // narrated_english half of debug_translation ever arrives here (see
      // app/agents/narrator.py's describe_current_scene) -- still worth
      // showing, since this path's narration is translated to the output
      // language exactly like a normal turn's.
      let debugTranslation = null;
      const autoRead = startAutoRead();

      function renderFinal() {
        const bar = div.querySelector(".tts-controls");
        div.classList.remove("cursor-blink", "msg-status-pending");
        div.textContent = fullText;
        if (debugTranslation) appendDebugTranslationLink(div, debugTranslation);
        if (bar) div.appendChild(bar);
        else attachTtsControls(div, fullText, autoRead);
        log.scrollTop = log.scrollHeight;
      }
      function done() {
        if (autoRead && !autoRead.started) autoRead.speak(fullText);
        if (autoRead && autoRead.controls && !autoRead.revealDone) autoRead.onRevealDone(renderFinal);
        else renderFinal();
        if (encounterPending) offerBeginEncounter(encounterPending);
        resolve(fullText);
      }

      while (true) {
        const { done: streamDone, value } = await reader.read();
        if (streamDone) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop();

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const payload = line.slice(6).trim();
          if (payload === "[DONE]") { done(); return; }
          try {
            const data = JSON.parse(payload);
            if (data.encounter_pending) {
              encounterPending = data.encounter_pending;
              continue;
            }
            if (data.debug_translation) {
              debugTranslation = { ...debugTranslation, ...data.debug_translation };
              continue;
            }
            if (data.tts_text) {
              if (autoRead) {
                fullText = data.tts_text;
                autoRead.setTarget(div, log);
                if (div.classList.contains("msg-status-pending")) div.textContent = "Figuring out what to say…";
                autoRead.drive(data.tts_text);
              }
              continue;
            }
            if (data.status) {
              div.textContent = _statusLabel(data.status);
              div.classList.add("msg-status-pending");
              log.scrollTop = log.scrollHeight;
            }
            if (data.text) {
              div.classList.remove("msg-status-pending");
              fullText += data.text;
              if (!(autoRead && autoRead.controls)) {
                div.textContent = fullText;
                log.scrollTop = log.scrollHeight;
              }
            }
            if (data.error) {
              div.textContent = `[Error: ${data.error}]`;
              div.classList.remove("cursor-blink");
              reject(new Error(data.error));
              return;
            }
          } catch { /* incomplete JSON */ }
        }
      }
      done();
    }).catch(reject);
  });
}

// Lock or unlock the action box around "you have arrived but not yet looked".
//
// Moving used to fire an automatic "What is visible from X?" turn, which
// spent an LLM call describing a room the player might have been walking
// straight through, and produced the same description every time they passed
// back. Now arrival is silent and the player asks. The box is disabled in
// between so the first thing they type cannot be a question about a room
// they have not been shown.
// A story turn can relocate the character without them moving -- a chapter
// transition teleports the party to that chapter's opening scene (see
// app/world/story_progress.py / chapter_starting_locations). Unlike walking
// through an exit, that path never runs moveCharacter's own arrival handling,
// so a staged on-enter encounter at the destination stays silent and the
// player is left standing in a new room with no prompt. Detect the move by
// comparing current_location before/after the turn and drop into the same
// "click Look Around" state a normal silent arrival uses -- which pulses the
// button gold and re-derives (and surfaces) any pending encounter there.
function _nudgeLookAfterTeleport(locBefore) {
  if (!state.character) return;
  const locAfter = state.character.current_location;
  if (locAfter && locBefore && locAfter !== locBefore && !state.awaitingLook) {
    setAwaitingLook(true);
  }
}

function setAwaitingLook(waiting) {
  // Used to lock the action box until the player pressed Look Around. It is now only a nudge: the Look Around
  // button pulses and the box says so, but the player can type and press Send straight away. Any ordinary
  // turn picks up whatever the arrival staged (an encounter, the room's description) on its own.
  state.awaitingLook = waiting;
  const input = $("action-input");
  const send  = $("send-btn");
  if (!input || !send) return;
  input.disabled = false;
  send.disabled  = false;
  if (waiting) {
    // Remember the real placeholder once, so restoring it cannot drift.
    if (!input.dataset.placeholder) input.dataset.placeholder = input.placeholder || PLACEHOLDER_DEFAULT;
    input.placeholder = "Type what you do, or click \ud83d\udd0d Look Around to see where you are\u2026";
    $("look-again-btn").classList.add("look-required");
  } else {
    input.placeholder = input.dataset.placeholder || input.placeholder;
    $("look-again-btn").classList.remove("look-required");
  }
}

async function requestLookAgain(arg) {
  // `{auto: true}` for looks the game starts itself; a click passes the event object, which is not automatic.
  const auto = !!(arg && arg.auto === true);
  if (state.streaming || !state.session || !state.character) return;
  state.streaming = true;
  $("send-btn").disabled = true;
  $("look-again-btn").disabled = true;
  try {
    await streamLookResponse(state.session.id, state.character.id, auto);
    await loadPartyInRoom();
    await loadLocationLoot();
    refreshOpenSidebarTab();  // NPCs/memories/loot for the room just entered
    // Only now has the player actually seen the room, so only now is the
    // action box any use to them.
    setAwaitingLook(false);
  } catch (err) {
    addSystem(`Look error: ${err.message}`);
  } finally {
    state.streaming = false;
    $("send-btn").disabled = false;   // Look Around is only a nudge now, never a lock
    $("look-again-btn").disabled = false;
  }
}

// ── Dice roller ───────────────────────────────────────────────────────────────
async function rollDice(notation) {
  try {
    const result = await post("/api/play/dice", { notation });
    const div = addMessage("roll", result.description.replace(/\*\*/g, ""));
    if (result.is_critical) div.style.color = "var(--green)";
    if (result.is_fumble)   div.style.color = "var(--red)";
    return result;
  } catch (err) {
    addSystem(`Dice error: ${err.message}`);
  }
}

// ── Character panel ───────────────────────────────────────────────────────────
function modifier(score) {
  const m = Math.floor((score - 10) / 2);
  return m >= 0 ? `+${m}` : `${m}`;
}

function renderCharacter(char) {
  if (!char) return;
  $("char-name").textContent     = char.name;
  // class_display_name (a campaign's own story-specific flavor name for
  // this archetype, e.g. "Operative" for "Fighter" -- see
  // app/core/genre_catalog.py / tools/import_adventure.py's
  // generate_story_character_classes) is shown here when set;
  // character_class itself is never overwritten by it and stays the
  // real mechanical archetype every combat/spell lookup relies on.
  // Race is dropped for non-fantasy campaigns -- "Human Operative" reads
  // oddly in a spy thriller; the class/display name carries the identity.
  $("char-class").textContent    = `${_isNonFantasy() && state.genre !== "childrens" ? "" : char.race + " "}${char.class_display_name || char.character_class} · Lv ${char.level}`;
  const xpEl = $("char-xp");
  if (xpEl) xpEl.textContent = `${char.xp} XP`;
  // Show the location's display name, not its raw id -- a chapter jump /
  // resume routes through here and left "granada_cafeteria" in the panel.
  $("char-location").textContent =
    (state.locations || []).find(l => l.location_id === char.current_location)?.name
    || char.current_location;
  $("char-ac").textContent       = char.armor_class;
  $("char-speed").textContent    = `${char.speed}ft`;
  $("char-prof").textContent     = `+${char.proficiency_bonus}`;

  // HP bar
  const pct = Math.max(0, Math.min(100, (char.hp / char.max_hp) * 100));
  const fill = $("hp-bar-fill");
  fill.style.width = pct + "%";
  fill.className = "hp-bar-fill" + (pct <= 25 ? " crit" : pct <= 50 ? " low" : "");
  $("hp-bar-text").textContent = `${char.hp} / ${char.max_hp}`;

  // Ability scores
  const attrs = ["str","dex","con","int","wis","cha"];
  attrs.forEach(a => {
    const score = char[`${a}_score`];
    const el = $(`stat-${a}`);
    if (el) {
      el.querySelector(".value").textContent = score;
      el.querySelector(".mod").textContent   = modifier(score);
    }
  });

  // Conditions: the whole section, title and all, only when the character has one
  const condDiv = $("conditions");
  condDiv.innerHTML = "";
  const conditions = (char.conditions || []).filter(c => c && String(c).toLowerCase() !== "none");
  conditions.forEach(c => {
    const span = document.createElement("span");
    span.className = "condition-tag";
    span.textContent = c;
    condDiv.appendChild(span);
  });
  $("conditions-section").classList.toggle("hidden", !conditions.length);

  // Refresh location exits whenever character is rendered
  renderLocationPanel();

  // Re-assert genre chrome (hide the Spells tab on a non-fantasy campaign)
  // here too: setCurrencyLabels runs it on campaign load, but a page
  // opened straight onto a resumed session, or a stale ordering between
  // the campaign fetch and the game screen mounting, could leave the tab
  // visible. This runs on every character render and reads the same
  // state.genre, so it costs nothing and closes that gap.
  try { applyGenreChrome(); } catch (err) { console.warn("applyGenreChrome:", err); }
  refreshRestButtons();
}

// True when a quest's CURRENT stage's advance_when.location names the
// given location (string or list, case-insensitive) -- mirrors
// app/world/story_progress.py's _matches() semantics exactly, so "which
// quest is this location relevant to" agrees with what the server-side
// story engine itself is gating progress on.
function _questTargetsLocation(quest, locationId) {
  if (!locationId) return false;
  const stage = (quest.stages || [])[quest.current_stage ?? 0];
  const loc = stage && stage.advance_when && stage.advance_when.location;
  if (!loc) return false;
  const candidates = Array.isArray(loc) ? loc : [loc];
  const target = String(locationId).trim().toLowerCase();
  return candidates.some(c => String(c).trim().toLowerCase() === target);
}

// ── Quests panel ──────────────────────────────────────────────────────────────
function renderQuests(quests) {
  const el = $("quest-list");
  el.innerHTML = "";
  // Failed quests are shown alongside active ones, not just silently
  // dropped -- a quest whose only giver died (see combat's quests_failed)
  // needs to be an obvious dead end, not indistinguishable from one that
  // simply hasn't been offered yet.
  let active = quests.filter(q => q.status === "active");
  const failed = quests.filter(q => q.status === "failed");
  // Bring whichever quest's current stage actually cares about this
  // location to the top -- reported live: with a fixed order, the quest
  // relevant to where the player just walked could be buried below
  // several others with nothing to do with the current scene.
  const here = state.character && state.character.current_location;
  if (here) {
    const relevant = active.filter(q => _questTargetsLocation(q, here));
    const rest = active.filter(q => !_questTargetsLocation(q, here));
    active = [...relevant, ...rest];
  }
  if (active.length === 0 && failed.length === 0) {
    el.innerHTML = "<p style='color:var(--text-muted);font-size:12px'>No active quests</p>";
    return;
  }
  active.forEach(q => {
    const div = document.createElement("div");
    div.className = "quest-item";
    let stagesHtml = "";
    if (Array.isArray(q.stages) && q.stages.length > 0) {
      // Only show stages the party has reached: completed ones (for a sense
      // of progress) plus the current objective. Future stages describe
      // story beats the party hasn't gotten to yet and would spoil what's
      // ahead if shown upfront -- same principle as quest-level discovery,
      // applied within a quest's own stage list.
      const currentStage = q.current_stage ?? 0;
      const visibleStages = q.stages
        .map((s, i) => [s, i])
        .filter(([, i]) => i <= currentStage);
      stagesHtml = `<div class="quest-stages">` + visibleStages.map(([s, i]) => {
        const done = s.completed ? " done" : "";
        const checked = s.completed ? "checked" : "";
        const label = esc(s.description || s.objective || `Stage ${i+1}`);
        // Read-only: stages complete only through play (talking, items, places,
        // fights), never by clicking -- a click would skip the story.
        return `<label class="quest-stage${done}" style="cursor:default">
          <input type="checkbox" ${checked} disabled tabindex="-1" aria-readonly="true">
          ${label}
        </label>`;
      }).join("") + "</div>";
    }
    div.innerHTML = `<div class="qname">${esc(q.name)}</div>
      <div class="qdesc">${esc((q.description||"").slice(0,80))}${(q.description||"").length > 80 ? "…" : ""}</div>
      ${stagesHtml}`;
    el.appendChild(div);
  });
  failed.forEach(q => {
    const div = document.createElement("div");
    div.className = "quest-item failed";
    div.innerHTML = `<div class="qname">${esc(q.name)} <span class="quest-badge failed">Failed</span></div>
      <div class="qdesc">${esc(q.world_consequences || "This quest can no longer be completed.")}</div>`;
    el.appendChild(div);
  });
}

// Quests only ever loaded once, at character-select time (loadCharacterData)
// or from this manual checkbox handler -- nothing refreshed them after a
// normal turn, even though a turn is exactly when a quest is most likely to
// have actually advanced (story-mode auto-advance, discovery reveals, an
// NPC handing one out). The panel just went stale until the player happened
// to touch a stage checkbox themselves, which needs the panel to already be
// current to even show the right stage to click. Called after every action
// (own turn, auto-action, and a co-located party member's turn via SSE) the
// same way inventory/party/loot already are.
async function refreshQuests() {
  if (!state.campaign) return;
  try {
    const quests = await get(`/api/quests/campaign/${state.campaign.id}`);
    state.quests = quests;
    renderQuests(quests);
  } catch { /* non-fatal -- next successful refresh will catch up */ }
}

async function advanceQuestStage(questId, stageIndex, checkbox) {
  if (!state.campaign) return;
  checkbox.disabled = true;
  try {
    await post(`/api/world/${state.campaign.id}/quests/${questId}/advance`, { stage_index: stageIndex });
    // Reload quests to sync state
    const quests = await get(`/api/quests/campaign/${state.campaign.id}`).catch(() => state.quests);
    state.quests = quests;
    renderQuests(quests);
  } catch (err) {
    addSystem(`Quest update error: ${err.message}`);
    checkbox.checked = !checkbox.checked;
    checkbox.disabled = false;
  }
}

// ── Inventory panel ───────────────────────────────────────────────────────────
function _itemEffectiveType(item) {
  return (item.properties && item.properties.item_type) || item.item_type || "misc";
}

// Total rounds the character owns of a given ammo_type, summed across every
// stack -- mirrors app/core/items.owned_ammo_count so the panel agrees with
// what combat will actually have to spend.
function _ownedAmmo(items, ammoType) {
  if (!ammoType) return 0;
  let total = 0;
  for (const it of items || []) {
    const p = it.properties || {};
    if ((_itemEffectiveType(it) === "ammunition") && p.ammo_type === ammoType) {
      total += it.quantity || 0;
    }
  }
  return total;
}

function renderInventory(items) {
  const el = $("inv-list");
  el.innerHTML = "";
  if (!items || items.length === 0) {
    el.innerHTML = "<p style='color:var(--text-muted);font-size:12px'>Empty</p>";
    return;
  }
  items.forEach(item => {
    const div = document.createElement("div");
    div.className = "inv-item";
    const itype = _itemEffectiveType(item);
    const isEquipped = item.is_equipped;
    let actionHtml = "";
    if (itype === "potion" || itype === "consumable") {
      actionHtml = `<button class="item-action-btn" onclick="useItem(${item.id})">Use</button>`;
    } else if (itype === "currency") {
      // A coin purse just sits as its own inventory row until opened --
      // this is what actually adds its value to the Coin line below,
      // rather than it only ever showing up as a separate named item.
      actionHtml = `<button class="item-action-btn" onclick="useItem(${item.id})">Open</button>`;
    } else if (itype === "weapon" || itype === "armor") {
      if (isEquipped) {
        actionHtml = `<button class="item-action-btn equipped" onclick="unequipItem(${item.id})">&#10003; Eqp</button>`;
      } else {
        actionHtml = `<button class="item-action-btn" onclick="equipItem(${item.id})">Equip</button>`;
      }
    }
    actionHtml += `<button class="item-action-btn" onclick="dropItem(${item.id})">Drop</button>`;
    actionHtml += `<button class="item-action-btn" onclick="giveItem(${item.id})">Give</button>`;
    // A ranged weapon that feeds from a separate ammo stack shows its
    // remaining rounds right on the row -- and turns red at zero, so an
    // empty gun is obvious at a glance rather than a surprise in combat.
    let ammoBadge = "";
    const ammoType = item.properties && item.properties.ammo_type;
    if (itype === "weapon" && ammoType) {
      const rounds = _ownedAmmo(items, ammoType);
      ammoBadge = ` <span class="ammo-badge${rounds === 0 ? " empty" : ""}">${
        rounds === 0 ? "no ammo" : rounds + (rounds === 1 ? " round" : " rounds")
      }</span>`;
    }
    div.innerHTML = `<span class="iname${isEquipped ? " equipped" : ""}">${esc(item.name)}${ammoBadge}</span><span class="iqty">&#215;${item.quantity}</span>${actionHtml}`;
    el.appendChild(div);
  });
  // Currency
  if (state.character?.currency) {
    const cur = state.character.currency;
    const sep = _curSep();
    const parts = [];
    if (_curIsFlat()) {
      parts.push(_curFlat(_currencyToCp(cur)));
    } else {
      for (const k of ["pp", "gp", "ep", "sp", "cp"]) {
        if (cur[k]) parts.push(`${cur[k]}${sep}${_curLabel(k)}`);
      }
    }
    const div = document.createElement("div");
    div.className = "inv-item";
    div.innerHTML = `<span class="iname" style="color:var(--accent)">Currency</span><span class="iqty">${parts.join(" ") || "&#8212;"}</span>`;
    el.appendChild(div);
  }
}

async function equipItem(itemId) {
  if (!state.character) return;
  try {
    const result = await post(`/api/items/${itemId}/equip`, { character_id: state.character.id });
    if (result.message) addSystem(result.message);
    await _reloadInventory();
    await refreshCharacter();
  } catch (err) {
    addSystem(`Equip error: ${err.message}`);
  }
}

async function unequipItem(itemId) {
  if (!state.character) return;
  try {
    const result = await post(`/api/items/${itemId}/unequip`, {});
    if (result.message) addSystem(result.message);
    await _reloadInventory();
    await refreshCharacter();
  } catch (err) {
    addSystem(`Unequip error: ${err.message}`);
  }
}

async function useItem(itemId) {
  if (!state.character) return;
  try {
    const result = await post(`/api/items/${itemId}/use`, { character_id: state.character.id });
    if (result.message) addSystem(result.message);
    if (result.character) {
      state.character = result.character;
      renderCharacter(result.character);
    }
    await _reloadInventory();
  } catch (err) {
    addSystem(`Use error: ${err.message}`);
  }
}

async function _reloadInventory() {
  if (!state.character) return;
  const items = await get(`/api/items/owner/player/${state.character.id}`).catch(() => state.inventory);
  state.inventory = items;
  renderInventory(items);
}

// ── Data loaders ──────────────────────────────────────────────────────────────
async function loadCharacterData() {
  if (!state.character) return;
  if (state.campaignLanguage?.translate_output) {
    // The quests fetch below translates every quest's text through the
    // local model on first load (see app/api/characters.py's
    // _translate_quest) -- worth saying so up front, since that alone can
    // take a while and would otherwise just look like a hung panel.
    $("quest-list").innerHTML =
      "<p style='color:var(--text-muted);font-size:12px'>Loading and translating quests… " +
      "(a local model can take a minute or two if it's still loading)</p>";
  }
  const [items, quests] = await Promise.all([
    get(`/api/items/owner/player/${state.character.id}`).catch(() => []),
    get(`/api/quests/campaign/${state.campaign.id}`).catch(() => []),
  ]);
  state.inventory = items;
  state.quests    = quests;
  renderInventory(items);
  renderQuests(quests);
  await Promise.all([loadLocations(), loadSpells(), loadSuit()]);
  if (_currentTab === "npcs") loadNPCs();
  if (_currentTab === "memories") loadMemories();
  // A "an NPC handed you something" offer that was pending when the page
  // was last closed -- persisted server-side, re-shown on load.
  try {
    const offer = await get(`/api/characters/${state.character.id}/item-offer`);
    if (offer && offer.items) renderItemOffer(offer);
  } catch { /* no pending offer */ }
  // A pending "where do you want to wake up" choice, persisted server-side
  // (world_state, not this client's memory) -- catches every path that can
  // stage one (an ordinary combat loss is already caught the moment it
  // happens via handleRespawnChoicePending on that response, but a trap or
  // a chapter-jump landing on one only ever surfaces this here, on
  // load/reconnect, e.g. after a page refresh). Without this, the
  // process_action/move guards would keep refusing every action with a
  // notice pointing at "the respawn choice shown on screen" that never
  // actually appeared.
  try {
    const pending = await get(`/api/characters/${state.character.id}/respawn-choice-pending`);
    if (pending) handleRespawnChoicePending([pending]);
  } catch { /* no pending choice */ }
}

async function refreshCharacter() {
  if (!state.character) return;
  state.character = await get(`/api/characters/${state.character.id}`).catch(() => state.character);
  renderCharacter(state.character);
}

// A defeated (0 HP) player character wakes back up at the campaign's
// starting location, fully healed (CombatManager._respawn_defeated_players,
// or the equivalent trap-damage path in app/world/world_engine.py) --
// server-side already reset the character row by the time any response
// carries `respawned_players`, but nothing else called this before: a
// defeated character silently continuing to explore at 0 HP with no
// acknowledgment was a real, reported bug. Called from every response
// shape that can carry this field (a normal action's state_update, or
// starting/continuing combat, in case a leading NPC turn defeats the
// player before they ever act).
async function handleRespawnedPlayers(names, locationName) {
  if (!Array.isArray(names) || names.length === 0) return;
  const where = locationName ? ` at ${locationName}` : "";
  names.forEach(name =>
    addSystem(`☠ ${name} was defeated and wakes up back${where}, wounds fully healed.`));
  await refreshCharacter();
  renderLocationPanel();
  await loadPartyInRoom();
  await loadLocationLoot();
}

// Counterpart to handleRespawnedPlayers above, for the case where two real
// wake-up locations exist and differ (the current chapter's start vs. the
// campaign's own starting location, e.g. a shop to resupply ammunition --
// user's explicit ask). The server does NOT respawn automatically here
// (CombatManager._respawn_defeated_players' own docstring) -- it stays at
// 0 HP and refuses further actions/movement until this client's own
// respawn-choice call resolves it. `pending` entries for OTHER party
// members (rare, but Party Mode exists) just get a presence message --
// their own client shows their modal.
let _pendingRespawnChoice = null;

function handleRespawnChoicePending(pending) {
  if (!Array.isArray(pending) || pending.length === 0) return;
  for (const entry of pending) {
    if (state.character && entry.character_id === state.character.id) {
      showRespawnChoiceModal(entry);
    } else {
      addPresenceMsg(`☠ ${entry.character_name} was defeated and is choosing where to wake up.`);
    }
  }
}

function showRespawnChoiceModal(entry) {
  _pendingRespawnChoice = entry;
  $("respawn-choice-chapter-btn").textContent =
    `Wake up at ${entry.chapter_location_name} (continue the story)`;
  $("respawn-choice-campaign-btn").textContent =
    `Wake up at ${entry.campaign_location_name} (resupply)`;
  $("respawn-choice-modal").classList.remove("hidden");
  $("action-input").disabled = true;
  $("send-btn").disabled = true;
}

async function resolveRespawnChoice(choice) {
  const entry = _pendingRespawnChoice;
  if (!entry) return;
  _pendingRespawnChoice = null;
  $("respawn-choice-modal").classList.add("hidden");
  try {
    const r = await post(`/api/characters/${entry.character_id}/respawn-choice`, { choice });
    addSystem(`☠ ${entry.character_name} wakes up at ${r.location_name}, wounds fully healed.`);
  } catch (err) {
    addSystem(`Respawn error: ${err.message}`);
  }
  await refreshCharacter();
  renderLocationPanel();
  await loadPartyInRoom();
  await loadLocationLoot();
  $("action-input").disabled = false;
  $("send-btn").disabled = false;
}

async function _resyncAfterRestart() {
  if (!state.character || !state.campaign) return;
  await refreshCharacter();

  const sessions = await get(`/api/sessions/campaign/${state.campaign.id}`).catch(() => []);
  const active = sessions.find(s => s.is_active);
  state.session = active || await post("/api/sessions/", { campaign_id: state.campaign.id });
  updateBadge();

  $("chat-log").innerHTML = "";
  addSystem(`Session ${state.session.session_number} (restarted)`);
  await loadCharacterData();
  await loadPartyInRoom();
  await loadLocationLoot();
  await autoAction(`What is visible from ${_currentLocationName()}?`);
}

// ── Send action ───────────────────────────────────────────────────────────────
// "What am I supposed to do?" -- the player is lost. Make the 💡 Hint button
// pulse (and say so once) so they find the lever the game gives them for
// exactly this. Added after a self-improvement playtest showed lost players
// asking NPCs the same question for a dozen turns instead of pressing Hint.
const LOST_QUESTION_RE = new RegExp(
  "\\b(?:what (?:am i|are we) supposed to do|what (?:do|should|can|shall) (?:i|we) do|what now|now what|" +
  "what(?:'s| is) next|what next|where (?:do|should) i (?:go|start)|i(?:'m| am) (?:lost|stuck)|" +
  "i (?:don'?t|do not) know what to do|i need (?:a )?(?:hint|help)|what(?:'s| is) (?:my|the) (?:goal|objective))\\b",
  "i"
);
let hintPulseTimer = null;
// A bare call for help in any spelling ("help", "HELP!", "helppp", "plz help", "help me?", "can u help").
const BARE_HELP_RE = /^\W*(?:(?:pl[sz]|please|hey|um+)\W*)?(?:(?:can|could) (?:you|u)\W*|i need\W*|need\W*)?h+[ae]+l+p+\W*(?:me\W*)?(?:pl[sz]|please)?\W*$/i;
function isLostQuestion(text) { return LOST_QUESTION_RE.test(text || "") || BARE_HELP_RE.test((text || "").trim()); }
function pulseHintButton() {
  const btn = $("hint-btn");
  if (!btn) return;
  const wasPulsing = btn.classList.contains("hint-pulse");
  btn.classList.add("hint-pulse");
  if (!wasPulsing) addSystem("Not sure what to do next? Press the 💡 Hint button -- it will tell you.");
  clearTimeout(hintPulseTimer);
  hintPulseTimer = setTimeout(stopHintPulse, 45000);
}
// ↻ on each line the player sent: send that exact line again. For the newest line the narrator first forgets its reply to
// it, so the new answer replaces it rather than following it (handy after switching the model, to compare, or when a reply
// came back empty). An older line is simply sent again as a new turn. What the first reply changed in the game stays.
function addRetryIcon(div, action) {
  if (!div || !action) return;
  div.classList.add("msg-player-turn");
  div.dataset.action = action;
  const btn = document.createElement("button");
  btn.className = "msg-retry";
  btn.type = "button";
  btn.textContent = "↻";
  btn.title = "Send this line again";
  btn.addEventListener("click", () => retryLine(div));
  div.appendChild(btn);
}

async function retryLine(div) {
  if (!state.session || !state.character || state.streaming) return;
  const action = div.dataset.action || "";
  if (!action) return;
  const turns = document.querySelectorAll("#chat-log .msg-player-turn");
  const newest = turns.length && turns[turns.length - 1] === div;
  let model = "";
  try {
    const r = await post(`/api/play/${state.session.id}/retry-last`, { character_id: state.character.id, forget: newest });
    model = r.model || "";
  } catch (e) { /* still send it */ }
  addSystem(`↻ Sending "${action.length > 60 ? action.slice(0, 57) + "..." : action}" again${model ? " to " + model : ""}.`);
  $("action-input").value = action;
  await sendAction();
}

// 📍 Copy a link that returns to this exact scene (see app/api/dev_jump.py). Paste it into a bookmark; opening it later, on
// this computer, completes the story up to this scene and puts you there.
async function copySceneLink() {
  if (!state.campaign) return;
  try {
    const r = await api("GET", `/api/dev/jump-link?campaign_id=${state.campaign.id}`);
    try { await navigator.clipboard.writeText(r.url); addSystem(`📍 Scene link copied (${r.label}). Paste it into a bookmark to come back to this scene.`); }
    catch (e) { addSystem(`📍 Scene link (copy it): ${r.url}`); }
  } catch (e) {
    addSystem("📍 No scene link is available here (the story has no scene left, or this is not a story game).");
  }
}

function stopHintPulse() {
  const btn = $("hint-btn");
  if (btn) btn.classList.remove("hint-pulse");
  clearTimeout(hintPulseTimer);
}

async function sendAction() {
  if (!state.session || !state.character) return;
  const input = $("action-input");
  const action = input.value.trim();
  if (!action) return;
  if (state.awaitingLook) setAwaitingLook(false);     // they have moved on without looking: stop nudging
  if (isLostQuestion(action)) pulseHintButton();

  // help / /help  →  the "how to play" card (not a narrated turn)
  if (action.toLowerCase() === "help" || action.toLowerCase() === "/help") {
    input.value = "";
    input.style.height = "44px";
    addHelp();
    input.focus();
    return;
  }

  // rest / long rest / /rest  →  long rest (not a narrated turn)
  if (["rest", "long rest", "/rest", "/long rest"].includes(action.toLowerCase())) {
    input.value = "";
    input.style.height = "44px";
    requestLongRest();
    input.focus();
    return;
  }

  // /say <message>  →  party chat broadcast (bypasses DM)
  if (action.startsWith("/say ")) {
    const message = action.slice(5).trim();
    input.value = "";
    input.style.height = "44px";
    if (message) {
      addPlayerMsg(action);
      await sendPartyChat(message);
    }
    input.focus();
    return;
  }

  // /hint  →  ask the DM for a nudge (bypasses normal narration/state)
  if (action === "/hint") {
    input.value = "";
    input.style.height = "44px";
    await requestHint();
    input.focus();
    return;
  }

  // /look  →  deterministic re-description of the room and who's in it
  // (same macro as the Look Again button; never goes through the LLM)
  if (action === "/look") {
    input.value = "";
    input.style.height = "44px";
    await requestLookAgain();
    input.focus();
    return;
  }

  // /arch <message>  →  opens the Arch in-game console instead of a
  // normal narrated turn (PIN-gated -- see openArchModal()). Also
  // reachable via the ARCH topbar button with no message typed.
  if (action.startsWith("/arch")) {
    const archMsg = action.slice(5).trim();
    input.value = "";
    input.style.height = "44px";
    await openArchModal(archMsg || null);
    input.focus();
    return;
  }

  if (state.streaming) return;

  input.value = "";
  input.style.height = "44px";
  $("send-btn").disabled = true;
  state.streaming = true;

  addRetryIcon(addPlayerMsg(action), action);
  const _locBefore = state.character.current_location;

  try {
    await streamDmResponse(state.session.id, state.character.id, action);
    await refreshCharacter();
    _nudgeLookAfterTeleport(_locBefore);
    // A turn is when a story point is most likely to have been gained, and
    // the 5s poll would leave the badge stale for the moment the player is
    // actually looking at it. refreshChapterBadge also flashes the gold
    // oval when the chapter name changes, so it must run right on the turn
    // that transitioned, not up to 5s later.
    await refreshChapterBadge();
    await refreshStoryProgress();
    await refreshObjectiveBadge();
    // Same staleness gap as autoAction() -- see its comment.
    await loadPartyInRoom();
    await loadLocationLoot();
    await _reloadInventory();
    await refreshQuests();
    // Improv world (app/world/improv.py) can add an exit off the current
    // room mid-turn; refresh the exits panel so it shows up without a reload.
    await loadLocations();
    if (_currentTab === "npcs") await loadNPCs();     // someone may have arrived, left or changed this turn
  } catch (err) {
    addSystem(`Error: ${err.message}`);
  } finally {
    state.streaming = false;
    $("send-btn").disabled = false;   // Look Around is only a nudge now, never a lock
    input.focus();
    setTimeout(checkMoods, 0);        // idle now: let the model judge how that turn changed everyone's mood
  }
}

// Always the client's own hardcoded "What is visible from X?" look-around
// (see its two call sites), never real player-typed text -- so every call
// here is a system action, not just some of them. See streamDmResponse's
// isSystemAction and NarratorAgent.process_action's skip_input_translation.
async function autoAction(action) {
  if (state.streaming || !state.session || !state.character) return;
  state.streaming = true;
  $("send-btn").disabled = true;
  // Shown immediately in English (the literal text actually sent) and
  // swapped in place for its input-language translation the moment
  // display_action arrives -- see streamDmResponse's playerMsgDiv. Kept
  // as an immediate swap rather than waiting to show the bubble at all,
  // so this auto-look doesn't add a translation-call's worth of extra
  // delay before the player sees anything happen.
  const playerMsgDiv = addPlayerMsg(action);
  const _locBefore = state.character.current_location;
  try {
    await streamDmResponse(state.session.id, state.character.id, action, {
      isSystemAction: true, playerMsgDiv,
    });
    await refreshCharacter();
    _nudgeLookAfterTeleport(_locBefore);
    await refreshChapterBadge();
    // Own move/action never fired a party-event SSE message (that's only
    // for OTHER characters -- see handlePartyEvent's player_move case), so
    // without this the "who's here" panel kept showing the location just
    // left until the 5s poll timer happened to catch up -- looking exactly
    // like NPCs from the old location were still present after moving.
    await loadPartyInRoom();
    await loadLocationLoot();
    await _reloadInventory();
    await refreshQuests();
    await loadLocations();
    if (_currentTab === "npcs") await loadNPCs();     // someone may have arrived, left or changed this turn
  } catch (err) {
    addSystem(`Error: ${err.message}`);
  } finally {
    state.streaming = false;
    $("send-btn").disabled = false;   // Look Around is only a nudge now, never a lock
  }
}

// ── Party / multiplayer awareness ────────────────────────────────────────────

// ── NPC attitude indicator ───────────────────────────────────────────────────
// A small dot beside each NPC's name, green (friendly) through yellow (neutral) to red (hostile), for how that person
// feels about the player's character right now (server: app/world/attitude.py, from every recorded interaction and
// the story's own changes). Grey = no opinion yet. Refreshed with the panels, so it follows every interaction.
let _attitudes = {};
async function refreshAttitudes() {
  if (!state.campaign) return;
  try {
    const cid = state.character && state.character.id;
    const r = await get(`/api/world/${state.campaign.id}/attitudes${cid ? `?character_id=${cid}` : ""}`);
    _attitudes = r.attitudes || {};
  } catch { /* keep what we had */ }
}
function attitudeColor(score) {
  const hue = Math.round(60 + 60 * Math.max(-1, Math.min(1, score)));      // -1 red (0) ... 0 yellow (60) ... +1 green (120)
  return `hsl(${hue} 80% 46%)`;
}
function attitudeDot(npcId) {
  const a = _attitudes[npcId];
  if (!a) return "";
  const tip = a.known ? `${a.label} toward you` : "Has no opinion of you yet";
  const style = a.known ? ` style="background:${attitudeColor(a.score)};box-shadow:0 0 6px ${attitudeColor(a.score)}"` : "";
  // A button: clicking it shows what moved this mood (openMoodHistory). stopPropagation so the row behind it stays shut.
  return `<button type="button" class="attitude-btn" title="${esc(tip)} — click to see why" aria-label="${esc(tip)}. Show why" ` +
         `onclick="event.stopPropagation();openMoodHistory(${Number(npcId)})">` +
         `<span class="attitude-dot${a.known ? "" : " unknown"}"${style}></span></button>`;
}

// ── Why an NPC's mood is what it is ──────────────────────────────────────────
const _MOOD_SOURCES = { talk: "What you said or did", attack: "You attacked", witnessed: "Something they saw",
  ignored_question: "You ignored their question", narrator: "Something that happened", story: "The story",
  earlier: "Earlier event", unknown: "No record" };

async function openMoodHistory(npcId) {
  if (!state.campaign || !state.character) return;
  const body = $("mood-history-body");
  $("mood-history-title").textContent = "Mood";
  body.innerHTML = "<p>Loading…</p>";
  $("mood-history-modal").classList.remove("hidden");
  try {
    const h = await get(`/api/world/${state.campaign.id}/npcs/${npcId}/mood-history?character_id=${state.character.id}`);
    $("mood-history-title").textContent = `${h.name}: ${h.label}`;
    if (!h.known) { body.innerHTML = "<p>They have no opinion of you yet.</p>"; return; }
    if (!h.level) { body.innerHTML = "<p>Their mood towards you is neutral.</p>"; return; }
    body.innerHTML = "<p>How they got from Neutral to " + esc(h.label) + ", oldest first:</p><ol class='mood-steps'>" +
      h.steps.map(s => {
        const head = s.from_label ? `${s.from_label} → ${s.to_label}` : (_MOOD_SOURCES[s.source] || "Earlier");
        const sub = s.from_label ? (_MOOD_SOURCES[s.source] || "") : "";
        return `<li><div class="mood-step-head">${esc(head)}</div>` +
          (sub ? `<div class="mood-step-source">${esc(sub)}</div>` : "") +
          (s.action ? `<p><strong>You:</strong> ${esc(s.action)}</p>` : "") +
          (s.excerpt ? `<p><strong>What happened:</strong> ${esc(s.excerpt)}</p>` : "") +
          (s.reason ? `<p><strong>Why:</strong> ${esc(s.reason)}</p>` : "") + "</li>";
      }).join("") + "</ol>";
  } catch (err) {
    body.innerHTML = `<p>Could not load: ${esc(err.message)}</p>`;
  }
}

function closeMoodHistory() { $("mood-history-modal").classList.add("hidden"); }

// When the game is idle (no action in progress), ask the server for the model's mood check on the turn that just finished
// (app/world/mood.py), then redraw the attitude dots. Never runs during a turn, so it cannot slow a reply.
let _moodCheckBusy = false;
async function checkMoods() {
  if (_moodCheckBusy || state.streaming || !state.campaign || !state.character) return;
  _moodCheckBusy = true;
  try {
    const r = await post(`/api/world/${state.campaign.id}/mood-check`, { character_id: state.character.id });
    if (r && r.attitudes) {
      _attitudes = r.attitudes;
      if (r.assessed) { loadPartyInRoom(); if (_currentTab === "npcs") loadNPCs(); }
    }
  } catch { /* the dots keep their last colours */ }
  finally { _moodCheckBusy = false; }
}

async function loadPartyInRoom() {
  if (!state.campaign || !state.character) return;
  if (_holdNpcRefresh("party")) return;     // see _holdNpcRefresh: not mid-narration
  const el = $("party-in-room");
  try {
    const [allChars, locNpcs] = await Promise.all([
      get(`/api/campaigns/${state.campaign.id}/party`).catch(() => []),
      get(`/api/world/${state.campaign.id}/locations/${state.character.current_location}/npcs?character_id=${state.character.id}`).catch(() => []),
      refreshAttitudes(),
    ]);

    // Keep all names for DM text highlighting (include self)
    state.partyNames = allChars.map(c => c.name).filter(Boolean);

    const here = allChars.filter(c =>
      c.id !== state.character.id &&
      c.current_location === state.character.current_location
    );
    state.partyHere = here;

    el.innerHTML = "";
    if (here.length === 0 && locNpcs.length === 0) {
      el.innerHTML = "<span style='color:var(--text-muted);font-size:11px'>None</span>";
    } else {
      // Asked again on each redraw, so a swapped portrait shows -- see _ensureSceneArtManifest.
      // A small round avatar next to an NPC's name here (not a floating
      // strip over the chat log -- see renderScenePanel's own docs for
      // why that was dropped: `position: sticky` pins to the top of
      // whatever's currently scrolled into view in an auto-scrolling
      // chat feed, so it ended up overlapping the newest narration
      // instead of sitting harmlessly above old messages). This sidebar
      // list has a fixed layout, so there's no equivalent risk.
      const artManifest = await _ensureSceneArtManifest(true);
      const avatarFor = name => {
        const entry = _artEntryFor(artManifest, name);
        return entry && entry.default
          ? `<img class="pm-avatar" src="${_sceneArtUrl(entry.default)}" alt="">` : "";
      };
      here.forEach(c => {
        const chip = document.createElement("div");
        chip.className = "party-member-chip";
        // No dot of any colour: what another player thinks of you is theirs to decide, and a green one reads as a mood.
        chip.innerHTML =
          `<span class="pm-name">${esc(c.name)}</span>` +
          `<span class="pm-tag">PC</span>` +
          `<span class="pm-class">Lv${c.level} ${esc(c.character_class)}</span>`;
        el.appendChild(chip);
      });
      locNpcs.forEach(n => {
        const chip = document.createElement("div");
        if (n.pending_combatant) {
          // A creature from an unresolved on_enter encounter here -- shown
          // now so combatants are consistent before/during/after the fight
          // (app/api/world.py's _pending_encounter_combatants).
          chip.className = "party-member-chip npc-in-room hostile";
          chip.innerHTML =
            avatarFor(n.name) +
            `<span class="pm-dot"></span>` +
            `<span class="pm-name">${esc(n.name)}</span>` +
            `<span class="pm-tag">HOSTILE</span>` +
            (n.challenge_rating ? `<span class="pm-class">CR ${esc(n.challenge_rating)}</span>` : "");
          el.appendChild(chip);
          return;
        }
        chip.className = "party-member-chip npc-in-room" + (n.is_alive ? "" : " deceased");
        const status = n.is_alive ? "" : `<span class="pm-class">(deceased)</span>`;
        // has_shop_items is true only for a vendor (class Merchant, ...) who has
        // stock -- never for an ordinary NPC's pockets (app/core/vendors.py).
        const tradeBtn = n.has_shop_items
          ? `<button class="item-action-btn" onclick="openShopModal(${n.id},'${esc(n.name).replace(/'/g, "&#39;")}')">Trade</button>`
          : "";
        chip.innerHTML =
          avatarFor(n.name) +
          (n.is_alive ? attitudeDot(n.id) : "") +
          `<span class="pm-dot"></span>` +
          `<span class="pm-name">${esc(n.name)}</span>` +
          `<span class="pm-tag">NPC</span>` +
          status + tradeBtn;
        el.appendChild(chip);
      });
    }
    renderScenePanel(state.character.current_location, locNpcs);
  } catch { /* non-fatal */ }
}

// ── Scene art (optional, additive ambient backdrop) ──────────────────────────
//
// Location-background images pre-generated at import time (tools/
// scene_art.py, SCENE_ART.md) -- never required. A campaign with no art
// pack at all (the common case for every campaign today) leaves #chat-log
// with no background-image set; nothing else about the game changes.
//
// NPC portraits from the same manifest appear in FOUR places: a small
// avatar next to each NPC's name in the "In This Room" sidebar list
// (loadPartyInRoom) and in the NPC browser tab/detail popup (loadNPCs,
// openNpcInfoModal), plus, together with their NAMES, composited directly
// into #chat-log's own background image (renderScenePanel/
// _composeSceneBackdrop, below) -- not a DOM element, not separate CSS
// layers, a single flattened <canvas> image. Three designs were tried and
// reverted before this one: `position: sticky` *inside* #chat-log pinned
// to the top of whatever was scrolled into view and visually overlapped
// live narration; a plain normal-flow strip scrolled away with the
// conversation entirely, which the user explicitly didn't want ("I want
// the NPCs to be part of the background"); a multi-layer CSS background
// fixed both of those, but a separate DOM-text name label on top of it
// still read as a detached sticker (fully opaque regardless of whatever
// the semi-transparent narrator box over it was doing). Compositing
// everything onto one canvas and using its own pixels as the background
// is what makes the names genuinely part of the same image, not overlaid
// on it.
// A portrait entry for a person or creature by name: an NPC's own picture first, else the monster picture drawn for that
// creature (manifest.monsters is keyed by the name as a slug: "Patrol Sentry" -> patrol_sentry; a numbered copy
// "Patrol Sentry (2)" is the same creature).
function _artEntryFor(manifest, name) {
  if (!manifest || !name) return null;
  const own = manifest.npcs ? manifest.npcs[name] : null;
  if (own && own.default) return own;
  const slug = String(name).replace(/\s*\(\d+\)\s*$/, "").toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
  const mon = manifest.monsters ? manifest.monsters[slug] : null;
  if (!mon) return null;
  return { default: typeof mon === "string" ? mon : (mon.default || null) };
}

let _sceneArtManifest = null;
let _sceneArtManifestFor = null;

// `fresh` asks the server again: a campaign may swap a portrait as the story goes (app/world/portraits.py).
async function _ensureSceneArtManifest(fresh = false) {
  if (!state.campaign) return null;
  const same = _sceneArtManifestFor === state.campaign.id;
  if (!fresh && _sceneArtManifest && same) return _sceneArtManifest;
  try {
    _sceneArtManifest = await get(`/api/world/${state.campaign.id}/scene-art/manifest`);
  } catch {
    if (!same) _sceneArtManifest = null;
  }
  _sceneArtManifestFor = state.campaign.id;
  return _sceneArtManifest;
}

function _sceneArtUrl(relativePath) {
  return `/api/world/${state.campaign.id}/scene-art/file/${relativePath}`;
}

// A canvas composite, not CSS layers/DOM text -- see renderScenePanel's
// own comment for why: a name label drawn as separate DOM text always
// paints as its own crisp layer, visibly detached from whatever's
// happening to the image/message boxes around it (confirmed a real
// complaint: it stayed fully opaque showing "through" the semi-
// transparent narrator box instead of reading as part of the same
// picture). Compositing onto a canvas and using ITS pixels as the single
// background-image means the name is genuinely part of that one flat
// image, exactly like the location photo and the NPCs already are.
const _SCENE_NPC_MAX = 5;

// An NPC's height as a FRACTION of the canvas, not a fixed pixel count --
// confirmed real: a fixed 1600x900 canvas under CSS `background-size:
// cover` on #chat-log's own, much wider/shorter box (a real browser
// window's chat pane, not a 16:9 shape) forced a large zoom-in to cover
// that box, cropping straight through every NPC's face. The canvas is
// now built to MATCH #chat-log's real aspect ratio (see renderScenePanel
// below), so `cover` never has to crop/zoom at all -- sizing NPCs as a
// fraction of that matched canvas keeps them the same relative size on
// screen regardless of the window's actual shape.
const _SCENE_NPC_HEIGHT_FRAC = 0.2; // the strip is reserved above the transcript, so it is kept short

// Kept once loaded: redrawing the panel (an arrow step, a resize) reuses the same few large pictures.
const _sceneImages = new Map();
function _loadImageEl(src) {
  let p = _sceneImages.get(src);
  if (p) return p;
  p = new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => { _sceneImages.delete(src); reject(new Error(`image failed to load: ${src}`)); };
    img.src = src;
  });
  _sceneImages.set(src, p);
  if (_sceneImages.size > 40) _sceneImages.delete(_sceneImages.keys().next().value);
  return p;
}

// Keyed by "bgUrl::sorted,npc,names::WxH" (canvas dimensions included, so
// a window resize -- which changes #chat-log's own aspect ratio -- also
// invalidates the cache) so an otherwise-unchanged scene (the common case
// -- loadPartyInRoom polls/re-renders often) skips re-compositing. Holds
// the in-flight/most recent PROMISE, not a bare value, so two overlapping
// calls for the same scene await the same work instead of racing (the
// second seeing a stale object URL from before the first's await
// resolved).
let _sceneBackdropCacheKey = null;
let _sceneBackdropPromise = null;
let _sceneBackdropObjectUrl = null; // revoked once its replacement is ready, not before (avoids a flash of no-backdrop)

// A decorative frame drawn around each NPC portrait's own bounding box,
// styled per campaign genre (state.genre -- see _isNonFantasy's own
// comment on where that comes from) so it reads as a deliberate in-world
// character-portrait treatment rather than a plain crop line. Unknown/
// unset genre falls through to the fantasy style, same default this
// project already uses elsewhere (tools/scene_art.py's own
// _DEFAULT_STYLE).
function _drawGenreFrame(ctx, x, y, w, h, genre) {
  if (genre === "historical" || genre === "childrens") genre = "fantasy";      // the same wooden frame
  ctx.save();
  if (genre === "sci-fi") {
    // Thin cyan HUD-style corner brackets, not a full rectangle --
    // reads as a tech overlay, not a physical frame.
    ctx.strokeStyle = "#5fd4ff";
    ctx.lineWidth = Math.max(2, w * 0.012);
    const b = w * 0.16;
    [
      [[x, y + b], [x, y], [x + b, y]],
      [[x + w - b, y], [x + w, y], [x + w, y + b]],
      [[x, y + h - b], [x, y + h], [x + b, y + h]],
      [[x + w - b, y + h], [x + w, y + h], [x + w, y + h - b]],
    ].forEach(pts => {
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      ctx.lineTo(pts[1][0], pts[1][1]);
      ctx.lineTo(pts[2][0], pts[2][1]);
      ctx.stroke();
    });
  } else if (genre === "horror") {
    // A dark, uneven-feeling double crimson line -- deliberately not
    // symmetric/ornate the way the fantasy frame is.
    ctx.strokeStyle = "#5a1414";
    ctx.lineWidth = Math.max(2, w * 0.01);
    ctx.strokeRect(x + 3, y + 3, w - 6, h - 6);
    ctx.strokeStyle = "rgba(90, 20, 20, 0.5)";
    ctx.lineWidth = 1;
    ctx.strokeRect(x + 9, y + 9, w - 18, h - 18);
  } else if (genre === "modern") {
    // A small computer-monitor bezel: thick dark plastic frame, rounded
    // corners, a webcam dot centered on the top edge, a power LED at the
    // bottom-right corner -- reads as "on a screen," not just a border.
    const bezel = Math.max(6, w * 0.045);
    const radius = Math.max(4, w * 0.02);
    // Ring only (outer roundRect minus inner, evenodd fill) so the bezel
    // frames the portrait instead of blotting it out entirely -- a plain
    // `.fill()` over the whole box previously hid the image underneath.
    ctx.fillStyle = "#1b1f24";
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, radius);
    ctx.roundRect(x + bezel, y + bezel, w - bezel * 2, h - bezel * 2, Math.max(0, radius - bezel));
    ctx.fill("evenodd");
    // Inner screen edge -- a thin lighter line where "glass" meets bezel.
    ctx.strokeStyle = "#3a4048";
    ctx.lineWidth = Math.max(1, w * 0.004);
    ctx.strokeRect(x + bezel, y + bezel, w - bezel * 2, h - bezel * 2);
    // Faint cool glow just inside the glass edge, selling backlit screen.
    ctx.strokeStyle = "rgba(122, 200, 255, 0.35)";
    ctx.lineWidth = Math.max(1, w * 0.006);
    ctx.strokeRect(x + bezel + 2, y + bezel + 2, w - (bezel + 2) * 2, h - (bezel + 2) * 2);
    // Webcam dot, top edge center.
    ctx.fillStyle = "#0d0f12";
    ctx.beginPath();
    ctx.arc(x + w / 2, y + bezel / 2, Math.max(1.5, bezel * 0.18), 0, Math.PI * 2);
    ctx.fill();
    // Power LED, bottom-right corner of the bezel.
    ctx.fillStyle = "#5fd4ff";
    ctx.beginPath();
    ctx.arc(x + w - bezel * 1.3, y + h - bezel / 2, Math.max(1.5, bezel * 0.14), 0, Math.PI * 2);
    ctx.fill();
  } else {
    // fantasy (and the default for any unrecognized genre): an ornate
    // double gold border with small corner diamonds, matching this
    // app's own --accent gold used throughout its chrome.
    ctx.strokeStyle = "#c9a84c";
    ctx.lineWidth = Math.max(3, w * 0.016);
    ctx.strokeRect(x + 3, y + 3, w - 6, h - 6);
    ctx.lineWidth = Math.max(1, w * 0.004);
    ctx.strokeRect(x + 10, y + 10, w - 20, h - 20);
    const cs = Math.max(5, w * 0.025);
    ctx.fillStyle = "#c9a84c";
    [[x + 3, y + 3], [x + w - 3, y + 3], [x + 3, y + h - 3], [x + w - 3, y + h - 3]]
      .forEach(([cx0, cy0]) => {
        ctx.beginPath();
        ctx.moveTo(cx0, cy0 - cs);
        ctx.lineTo(cx0 + cs, cy0);
        ctx.lineTo(cx0, cy0 + cs);
        ctx.lineTo(cx0 - cs, cy0);
        ctx.closePath();
        ctx.fill();
      });
  }
  ctx.restore();
}

// Fills the monitor's "glass" area with a screen-like backdrop (dark
// bluish gradient) BEFORE the NPC cutout is drawn on top, so a
// transparent-background portrait reads as "displayed on a screen" --
// without this, the cutout's transparent margins let the actual wide
// scene backdrop show through, making the monitor look like a hole cut
// into the frame rather than a distinct screen showing something.
function _drawModernScreenBackdrop(ctx, x, y, w, h) {
  const bezel = Math.max(6, w * 0.045);
  const ix = x + bezel, iy = y + bezel, iw = w - bezel * 2, ih = h - bezel * 2;
  const grad = ctx.createLinearGradient(ix, iy, ix, iy + ih);
  grad.addColorStop(0, "#1c2733");
  grad.addColorStop(1, "#0a0e13");
  ctx.fillStyle = grad;
  ctx.fillRect(ix, iy, iw, ih);
}

// User-requested (2026-09-29): every framed NPC portrait needs SOME
// backdrop behind it, not just the raw transparent rembg cutout with the
// wide scene backdrop bleeding through -- otherwise a fantasy/sci-fi/
// horror frame reads as a hole cut in the scene rather than a picture
// hanging in it. A soft off-center radial vignette per genre, painterly
// rather than a flat fill (a flat color was explicitly offered as an
// acceptable fallback, but "the more artistic the better"). Modern's own
// screen-glass backdrop (above) already satisfies this for that genre.
function _drawPortraitBackdrop(ctx, x, y, w, h, genre) {
  if (genre === "historical" || genre === "childrens") genre = "fantasy";
  if (genre === "modern") {
    _drawModernScreenBackdrop(ctx, x, y, w, h);
    return;
  }
  const cx = x + w / 2, cy = y + h * 0.42;
  const r = Math.max(w, h) * 0.85;
  const grad = ctx.createRadialGradient(cx, cy, r * 0.08, cx, cy, r);
  if (genre === "sci-fi") {
    grad.addColorStop(0, "#16323f");
    grad.addColorStop(0.55, "#0a1a22");
    grad.addColorStop(1, "#040a0d");
  } else if (genre === "horror") {
    grad.addColorStop(0, "#341012");
    grad.addColorStop(0.55, "#170708");
    grad.addColorStop(1, "#050202");
  } else if (genre === "fantasy") {
    grad.addColorStop(0, "#5a4025");
    grad.addColorStop(0.55, "#2c1c0d");
    grad.addColorStop(1, "#130c05");
  } else {
    // Unrecognized/unset genre -- a neutral studio-portrait vignette,
    // the "solid color is fine" fallback, still soft-edged rather than
    // a flat rectangle.
    grad.addColorStop(0, "#33333a");
    grad.addColorStop(0.55, "#1a1a1f");
    grad.addColorStop(1, "#0a0a0c");
  }
  ctx.fillStyle = grad;
  ctx.fillRect(x, y, w, h);
}

async function _composeSceneBackdrop(bgUrl, canvasW, canvasH) {
  const canvas = document.createElement("canvas");
  canvas.width = canvasW;
  canvas.height = canvasH;
  const ctx = canvas.getContext("2d");

  const bgImg = await _loadImageEl(bgUrl);
  const bgScale = Math.max(canvasW / bgImg.width, canvasH / bgImg.height);
  const bw = bgImg.width * bgScale, bh = bgImg.height * bgScale;
  // When the panel is much wider than the picture (a square render in a wide
  // chat log), `cover` throws away most of the image -- e.g. the title poster
  // lost its top and bottom. Past a 1.6x aspect gap, show the WHOLE image
  // centered over a darkened, blurred copy of itself instead.
  const aspectGap = (canvasW / canvasH) / (bgImg.width / bgImg.height);
  if (aspectGap > 1.6 || aspectGap < 1 / 1.6) {
    ctx.save();
    try { ctx.filter = "blur(26px) brightness(0.65)"; } catch (_) { /* no canvas filter: plain darkened fill below */ }
    const over = 1.08; // a little oversize so the blur doesn't leave a soft edge
    ctx.drawImage(bgImg, (canvasW - bw * over) / 2, (canvasH - bh * over) / 2, bw * over, bh * over);
    ctx.restore();
    const fit = Math.min(canvasW / bgImg.width, canvasH / bgImg.height);
    const fw = bgImg.width * fit, fh = bgImg.height * fit;
    ctx.drawImage(bgImg, (canvasW - fw) / 2, (canvasH - fh) / 2, fw, fh);
  } else {
    ctx.drawImage(bgImg, (canvasW - bw) / 2, (canvasH - bh) / 2, bw, bh);
  }

  const grad = ctx.createLinearGradient(0, 0, 0, canvasH);
  grad.addColorStop(0, "rgba(15, 15, 19, 0.55)");
  grad.addColorStop(1, "rgba(15, 15, 19, 0.92)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, canvasW, canvasH);

  return new Promise((resolve, reject) => {
    canvas.toBlob(blob => {
      if (blob) resolve(URL.createObjectURL(blob));
      else reject(new Error("canvas.toBlob returned null"));
    }, "image/jpeg", 0.92);
  });
}

// Remembers the last call's own arguments so the resize handler below can
// recompose at the new window size without needing a fresh game action --
// confirmed real: maximizing the window left the OLD composite (built for
// the smaller box) stretched by CSS `background-size: cover` onto the
// new, differently-shaped box, cropping the mismatch off the top (where
// NPC heads are). Nothing else about this feature triggers on resize,
// since it wasn't a factor before NPCs/names got baked into the canvas
// itself -- a plain photo under `cover` degrades gracefully on its own
// aspect-ratio mismatch; a composite built for ONE specific aspect ratio
// does not.
let _lastSceneLocationId = null;
let _lastSceneNpcs = null;

function _debounce(fn, ms) {
  let t = null;
  return (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
}

const _handleSceneResize = _debounce(() => {
  if (_lastSceneLocationId) renderScenePanel(_lastSceneLocationId, _lastSceneNpcs);
}, 250);
window.addEventListener("resize", _handleSceneResize);

// The portraits are separate cards in a strip above the transcript (beside #chat-log, not in it: the log is emptied
// with innerHTML elsewhere). The transcript starts below the strip, so text never covers a face. When there are more
// characters than the line holds, faint arrows at its ends slide the cards along; there is no scroll bar.
const _SCENE_TOP = 0.05;            // headroom above the cards, as a fraction of the panel height
let _sceneNpcOffset = 0;
let _sceneNpcRoom = null;
let _sceneStripKey = null;
let _sceneCards = [];               // [{el, width}] in line order
let _sceneStripGeom = null;         // {width, shown, cardH}

function _sceneStrip() {
  let strip = $("scene-strip");
  if (strip) return strip;
  strip = document.createElement("div");
  strip.id = "scene-strip";
  $("chat-log").parentElement.appendChild(strip);
  return strip;
}

function _sceneArrow(side) {
  let b = $(`scene-arrow-${side}`);
  if (b) return b;
  b = document.createElement("button");
  b.id = `scene-arrow-${side}`;
  b.type = "button";
  b.className = "scene-arrow";
  b.textContent = side === "left" ? "\u2039" : "\u203a";
  b.title = side === "left" ? "Show the characters to the left" : "Show the characters to the right";
  b.setAttribute("aria-label", b.title);
  b.addEventListener("click", () => {
    _sceneNpcOffset += side === "left" ? -1 : 1;
    _positionSceneCards();
  });
  $("chat-log").parentElement.appendChild(b);
  return b;
}

// One card: backdrop, portrait, frame and name, drawn once and then only moved.
function _drawNpcCard(img, name, w, h, genre) {
  const pad = Math.ceil(w * 0.06);          // room for the frame's corner ornaments
  const ratio = window.devicePixelRatio || 1;
  const canvas = document.createElement("canvas");
  canvas.width = Math.round((w + pad * 2) * ratio);
  canvas.height = Math.round((h + pad * 2) * ratio);
  canvas.style.width = `${w + pad * 2}px`;
  canvas.style.height = `${h + pad * 2}px`;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  _drawPortraitBackdrop(ctx, pad, pad, w, h, genre);
  ctx.drawImage(img, pad, pad, w, h);
  _drawGenreFrame(ctx, pad, pad, w, h, genre);
  // a long name on a small card: smaller letters first, then narrowed to fit (the last argument of strokeText/fillText)
  let fontPx = Math.max(13, Math.round(h * 0.06));
  ctx.font = `bold ${fontPx}px 'Segoe UI', sans-serif`;
  while (fontPx > 10 && ctx.measureText(name).width > w - 6) ctx.font = `bold ${--fontPx}px 'Segoe UI', sans-serif`;
  ctx.textAlign = "center";
  ctx.lineWidth = Math.max(3, Math.round(fontPx / 6));
  ctx.strokeStyle = "rgba(0, 0, 0, 0.9)";
  ctx.fillStyle = "#e8e0cc";
  ctx.strokeText(name, pad + w / 2, pad + h - fontPx * 0.9, w - 6);
  ctx.fillText(name, pad + w / 2, pad + h - fontPx * 0.9, w - 6);
  return { canvas, pad };
}

async function _openSceneNpc(id) {
  // asked for directly: the NPC tab's own refresh waits while narration is read aloud, and a click must still open
  if (!_npcListCache[id]) { try { _npcListCache[id] = await get(`/api/npcs/${id}`); } catch { return; } }
  openNpcInfoModal(id);
}

function _positionSceneCards() {
  const total = _sceneCards.length;
  const shown = _sceneStripGeom ? _sceneStripGeom.shown : 0;
  _sceneNpcOffset = Math.max(0, Math.min(_sceneNpcOffset, total - shown));
  _sceneCards.forEach((card, i) => {
    const slot = i - _sceneNpcOffset;
    // the same even spacing for any count: card `slot` of `shown` sits at (slot + 1) / (shown + 1) of the free width
    const x = (_sceneStripGeom.width - card.width) * (slot + 1) / (shown + 1);
    card.el.style.transform = `translateX(${x - card.pad}px)`;
    card.el.classList.toggle("offstage", slot < 0 || slot >= shown);
  });
  // an arrow only where someone is hidden on that side; none at all when everyone fits
  const chatLog = $("chat-log");
  for (const side of ["left", "right"]) {
    const b = _sceneArrow(side);
    b.hidden = !(side === "left" ? _sceneNpcOffset > 0 : _sceneNpcOffset < total - shown);
    if (b.hidden) continue;
    b.style.top = `${chatLog.offsetTop + chatLog.offsetHeight * _SCENE_TOP + _sceneStripGeom.cardH / 2}px`;
    b.style.left = `${side === "left" ? chatLog.offsetLeft + 6 : chatLog.offsetLeft + chatLog.offsetWidth - 42}px`;
  }
}

function _reservePortraitBand(chatLog, band) {
  const atBottom = chatLog.scrollHeight - chatLog.scrollTop - chatLog.clientHeight < 40;
  chatLog.style.borderTop = band ? `${band}px solid transparent` : "";
  chatLog.style.backgroundOrigin = band ? "border-box" : "";
  if (atBottom) chatLog.scrollTop = chatLog.scrollHeight;
}

function _clearSceneStrip() {
  _sceneStripKey = null;
  _sceneCards = [];
  _sceneStrip().innerHTML = "";
  _reservePortraitBand($("chat-log"), 0);
  for (const side of ["left", "right"]) _sceneArrow(side).hidden = true;
}

async function _showSceneStrip(portraits, genre) {
  if (!portraits.length) { _clearSceneStrip(); return; }
  const chatLog = $("chat-log");
  const W = chatLog.offsetWidth, H = chatLog.offsetHeight;
  const key = `${portraits.map(p => `${p.id}=${p.name}=${p.path}`).join(",")}::${W}x${H}::${genre}`;
  if (key === _sceneStripKey) { _positionSceneCards(); return; }
  _sceneStripKey = key;
  const imgs = await Promise.all(portraits.map(p => _loadImageEl(p.path).catch(() => null)));
  if (_sceneStripKey !== key) return;      // a newer call started while these loaded
  const shown = Math.min(portraits.length, _SCENE_NPC_MAX);
  // one size for all, shrunk together until the widest fits its place in the line
  const desiredH = H * _SCENE_NPC_HEIGHT_FRAC;
  const maxW = W / (shown + 1) * 0.82;
  const cardH = imgs.reduce((h, img) => img ? Math.min(h, maxW * img.height / img.width) : h, desiredH);
  const strip = _sceneStrip();
  strip.innerHTML = "";
  _sceneCards = [];
  portraits.forEach((p, i) => {
    if (!imgs[i]) return;
    const w = imgs[i].width * (cardH / imgs[i].height);
    const { canvas, pad } = _drawNpcCard(imgs[i], p.name, w, cardH, genre);
    const el = document.createElement("button");
    el.type = "button";
    el.className = "scene-card";
    el.title = `About ${p.name}`;
    el.setAttribute("aria-label", el.title);
    el.style.top = `${-pad}px`;
    el.appendChild(canvas);
    el.addEventListener("click", () => _openSceneNpc(p.id));
    strip.appendChild(el);
    _sceneCards.push({ el, width: w, pad });
  });
  strip.style.left = `${chatLog.offsetLeft}px`;
  strip.style.width = `${W}px`;
  strip.style.top = `${chatLog.offsetTop + H * _SCENE_TOP}px`;
  _sceneStripGeom = { width: W, shown: Math.min(_sceneCards.length, _SCENE_NPC_MAX), cardH };
  _reservePortraitBand(chatLog, Math.round(H * _SCENE_TOP + cardH));
  _positionSceneCards();
}

async function renderScenePanel(locationId, locNpcs) {
  _lastSceneLocationId = locationId;
  _lastSceneNpcs = locNpcs;
  const chatLog = $("chat-log");
  if (!chatLog) return;
  const manifest = await _ensureSceneArtManifest();
  const bgPath = manifest && manifest.locations ? manifest.locations[locationId] : null;

  if (!bgPath) {
    // No art for this location at all -- restores the plain default
    // look exactly, same as before this feature existed.
    chatLog.style.backgroundImage = "";
    chatLog.style.backgroundSize = "";
    chatLog.style.backgroundPosition = "";
    chatLog.style.backgroundColor = "";
    _clearSceneStrip();
    return;
  }

  // Dead NPCs are deliberately excluded here (unlike the sidebar list,
  // which still shows them with a "(deceased)" tag -- a body left behind
  // is still visibly there, see app/api/world.py's own docstring on
  // list_location_npcs). These portraits are full-size, standing, very-
  // much-alive artwork with no "dead" state of their own to render, so
  // showing one here would visually claim someone is still fine and
  // present when they aren't -- confirmed a real concern: nothing on
  // disk ever changes (the location photo is permanently an empty room,
  // generated once, and the composite below is a fresh, disposable
  // client-side canvas every time, never saved anywhere), but the
  // composite itself still needs to reflect current game state, not just
  // "who was ever here."
  const allPortraits = (locNpcs || [])
    .filter(n => n.is_alive !== false)
    .map(n => {
      const entry = _artEntryFor(manifest, n.name);
      return entry && entry.default ? { id: n.id, name: n.name, path: _sceneArtUrl(entry.default) } : null;
    })
    .filter(Boolean);
  if (_sceneNpcRoom !== locationId) { _sceneNpcRoom = locationId; _sceneNpcOffset = 0; _clearSceneStrip(); }
  const genre = state.genre || "fantasy";
  _showSceneStrip(allPortraits, genre);

  // Match #chat-log's own real box so CSS `background-size: cover` below
  // never has to crop/zoom to fit a mismatched aspect ratio -- see
  // _SCENE_NPC_HEIGHT_FRAC's own comment for the real bug this fixes
  // (NPC faces cropped off entirely under a fixed 16:9 canvas). Capped so
  // a very tall/narrow window doesn't force an oversized canvas.
  const canvasW = Math.max(200, Math.min(chatLog.clientWidth, 2400));
  // offsetHeight, not clientHeight: the picture also covers the band reserved above the transcript
  const canvasH = Math.max(200, Math.min(chatLog.offsetHeight, 1600));

  const fullBgUrl = _sceneArtUrl(bgPath);
  const cacheKey = `${fullBgUrl}::${canvasW}x${canvasH}`;
  if (_sceneBackdropCacheKey !== cacheKey) {
    _sceneBackdropCacheKey = cacheKey;
    _sceneBackdropPromise = _composeSceneBackdrop(fullBgUrl, canvasW, canvasH).catch(() => null);
  }
  const objectUrl = await _sceneBackdropPromise;
  if (_sceneBackdropCacheKey !== cacheKey) return; // a newer render started while this one awaited

  if (!objectUrl) {
    // Composite failed (a network hiccup loading one of the images) --
    // fail open exactly like "no art pack" rather than leaving a stale
    // backdrop from a previous location up.
    chatLog.style.backgroundImage = "";
    chatLog.style.backgroundColor = "";
    return;
  }
  if (_sceneBackdropObjectUrl && _sceneBackdropObjectUrl !== objectUrl) {
    URL.revokeObjectURL(_sceneBackdropObjectUrl);
  }
  _sceneBackdropObjectUrl = objectUrl;
  chatLog.style.backgroundImage = `url("${objectUrl}")`;
  // `contain`, not `cover` -- confirmed real, repeatedly: even with the
  // canvas measured to match #chat-log's own box, `cover` crops whatever
  // doesn't fit a mismatch, and since a rembg NPC cutout has its subject
  // right at the top of the source image with no margin, ANY mismatch
  // (a scrollbar changing between measurement and paint, a reflow, a
  // resize the debounced handler hasn't caught up to yet) crops straight
  // into a head. `contain` can never crop -- the worst case is a thin
  // letterbox bar, filled with the same dark tone the composite already
  // fades to at its own edges (backgroundColor below) so it's not a
  // visible seam.
  chatLog.style.backgroundSize = "contain";
  chatLog.style.backgroundPosition = "center";
  chatLog.style.backgroundColor = "var(--bg-dark)";
}

async function loadLocationLoot() {
  if (!state.campaign || !state.character) return;
  const el = $("loot-here-list");
  try {
    const items = await get(
      `/api/world/${state.campaign.id}/locations/${state.character.current_location}/items`
    ).catch(() => []);
    state.locationLoot = items;
    el.innerHTML = "";
    if (!items || items.length === 0) {
      el.innerHTML = "<span style='color:var(--text-muted);font-size:11px'>Nothing here</span>";
      return;
    }
    items.forEach(item => {
      const div = document.createElement("div");
      div.className = "inv-item";
      const qty = item.quantity > 1 ? `<span class="iqty">&#215;${item.quantity}</span>` : "";
      div.innerHTML = `<span class="iname">${esc(item.name)}</span>${qty}` +
        `<button class="item-action-btn" onclick="takeLocationItem(${item.id})">Take</button>`;
      el.appendChild(div);
    });
  } catch { /* non-fatal */ }
}

async function takeLocationItem(itemId) {
  if (!state.character) return;
  try {
    const res = await post(`/api/items/${itemId}/take`, { character_id: state.character.id });
    await Promise.all([loadLocationLoot(), _reloadInventory()]);
    if (res?.notices?.length) {   // taking it completed a story step
      showStoryNotices(res.notices);
      refreshStoryProgress(); refreshChapterBadge(); refreshObjectiveBadge(); loadLocations();
    }
  } catch (err) {
    addSystem(`Take error: ${err.message}`);
  }
}

// ── Shop (buy/sell with a co-located NPC) ───────────────────────────────────
// "Tradeable" means a vendor (class Merchant, ...) with stock (see
// loadPartyInRoom's Trade button, gated on has_shop_items;
// app/core/vendors.py) -- app/campaign_loader/loader.py's universal
// trading post stocks one. An ordinary NPC is never treated as a storefront.
let _shopNpcId = null;

// Same denomination-formatting convention as renderInventory's own "Coin"
// line (pp > gp > ep > sp > cp, descending, space-joined).
function _formatCp(cp) {
  cp = Math.max(0, Math.trunc(cp));
  if (_curIsFlat()) return _curFlat(cp);
  const rates = [["pp", 1000], ["gp", 100], ["ep", 50], ["sp", 10], ["cp", 1]];
  const sep = _curSep();
  const parts = [];
  let remaining = cp;
  for (const [key, rate] of rates) {
    const count = Math.floor(remaining / rate);
    remaining -= count * rate;
    if (count) parts.push(`${count}${sep}${_curLabel(key)}`);
  }
  return parts.join(" ") || `0${sep}${_curLabel("cp")}`;
}

function _currencyToCp(currency) {
  const rates = { cp: 1, sp: 10, ep: 50, gp: 100, pp: 1000 };
  return Object.entries(rates).reduce((sum, [k, rate]) => sum + (currency?.[k] || 0) * rate, 0);
}

// A single-unit "12.5gp"-style price, for the Shop modal's price column
// specifically -- _formatCp's mixed-denomination breakdown ("3pp 5gp" vs
// "5gp" vs "4pp") is fine for a one-off "Your coin" total, but a column
// of many rows in different denomination combinations never reads as a
// clean column even right-aligned; every price sharing one unit does.
function _formatPriceGp(cp) {
  if (_curIsFlat()) return _curFlat(cp);
  const gp = Math.max(0, cp) / 100;
  const n = gp % 1 === 0 ? gp : gp.toFixed(2).replace(/0$/, "");
  return `${n}${_curSep()}${_curLabel("gp")}`;
}

async function openShopModal(npcId, npcName) {
  _shopNpcId = npcId;
  $("shop-modal-title").textContent = `Trade with ${npcName}`;
  $("shop-modal").classList.remove("hidden");
  await loadShopModal();
}

function closeShopModal() {
  $("shop-modal").classList.add("hidden");
  _shopNpcId = null;
}

async function loadShopModal() {
  if (!_shopNpcId || !state.character) return;
  $("shop-your-coin").textContent = _formatCp(_currencyToCp(state.character.currency));

  const forSaleEl = $("shop-for-sale-list");
  const yourItemsEl = $("shop-your-items-list");
  forSaleEl.innerHTML = "Loading…";
  yourItemsEl.innerHTML = "Loading…";

  try {
    const [forSale, yours] = await Promise.all([
      get(`/api/items/owner/npc/${_shopNpcId}`).catch(() => []),
      get(`/api/items/owner/player/${state.character.id}`).catch(() => []),
    ]);

    forSaleEl.innerHTML = "";
    if (!forSale.length) {
      forSaleEl.innerHTML = "<p style='color:var(--text-muted);font-size:12px'>Nothing left for sale.</p>";
    } else {
      forSale.forEach(item => {
        const div = document.createElement("div");
        div.className = "inv-item shop-item";
        // Quantity folds into the name cell instead of its own column --
        // it's blank on nearly every row (most shop stock is a single
        // item), and a mostly-empty column reads as ragged/sparse. Price
        // is a single unit (_formatPriceGp) rather than a mixed
        // denomination breakdown ("3pp 5gp" vs "5gp" vs "4pp"), which
        // never lines up as a clean column even right-aligned -- every
        // price sharing one unit does.
        const qtySuffix = item.quantity > 1 ? ` &#215;${item.quantity}` : "";
        const price = _formatPriceGp(item.value_cp * item.quantity);
        div.innerHTML = `<span class="iname" title="${esc(item.name)}">${esc(item.name)}${qtySuffix}</span>` +
          `<span class="iqty">${price}</span>` +
          `<button class="item-action-btn" onclick="buyShopItem(${item.id})">Buy</button>`;
        forSaleEl.appendChild(div);
      });
    }

    yourItemsEl.innerHTML = "";
    const sellable = yours.filter(item => item.item_type !== "currency");
    if (!sellable.length) {
      yourItemsEl.innerHTML = "<p style='color:var(--text-muted);font-size:12px'>Nothing to sell.</p>";
    } else {
      sellable.forEach(item => {
        const div = document.createElement("div");
        div.className = "inv-item shop-item";
        const qtySuffix = item.quantity > 1 ? ` &#215;${item.quantity}` : "";
        const price = _formatPriceGp(Math.floor(item.value_cp * item.quantity / 2));
        div.innerHTML = `<span class="iname" title="${esc(item.name)}">${esc(item.name)}${qtySuffix}</span>` +
          `<span class="iqty">${price}</span>` +
          `<button class="item-action-btn" onclick="sellShopItem(${item.id})">Sell</button>`;
        yourItemsEl.appendChild(div);
      });
    }
  } catch (err) {
    forSaleEl.innerHTML = `<p style='color:var(--red)'>Error: ${esc(err.message)}</p>`;
  }
}

async function buyShopItem(itemId) {
  if (!_shopNpcId || !state.character) return;
  try {
    await post(`/api/npcs/${_shopNpcId}/shop/buy`, {
      character_id: state.character.id, item_id: itemId,
    });
    await Promise.all([refreshCharacter(), _reloadInventory(), loadShopModal()]);
  } catch (err) {
    addSystem(`Buy error: ${err.message}`);
  }
}

async function sellShopItem(itemId) {
  if (!_shopNpcId || !state.character) return;
  try {
    await post(`/api/npcs/${_shopNpcId}/shop/sell`, {
      character_id: state.character.id, item_id: itemId,
    });
    await Promise.all([refreshCharacter(), _reloadInventory(), loadShopModal()]);
  } catch (err) {
    addSystem(`Sell error: ${err.message}`);
  }
}

async function dropItem(itemId) {
  if (!state.character) return;
  try {
    await post(`/api/items/${itemId}/drop`, { character_id: state.character.id });
    await Promise.all([loadLocationLoot(), _reloadInventory()]);
  } catch (err) {
    addSystem(`Drop error: ${err.message}`);
  }
}

async function giveItem(itemId) {
  if (!state.character) return;
  const here = state.partyHere || [];
  if (here.length === 0) {
    addSystem("No one else is here to give this to.");
    return;
  }
  const name = prompt(`Give to whom? (${here.map(c => c.name).join(", ")})`);
  if (!name) return;
  const target = here.find(c => c.name.toLowerCase() === name.trim().toLowerCase());
  if (!target) {
    addSystem(`No one named "${name}" is here.`);
    return;
  }
  try {
    await post(`/api/items/${itemId}/give`, {
      character_id: state.character.id, to_type: "player", to_id: target.id,
    });
    await _reloadInventory();
  } catch (err) {
    addSystem(`Give error: ${err.message}`);
  }
}

// Suggested-action lines in the DM's narration ("- Examine the papers...")
// become clickable: clicking one fills the action input with that exact
// text rather than requiring it to be retyped. Runs per-line so only
// actual bullet lines are affected -- ordinary prose (including a bullet
// character that isn't really a suggestion) still renders exactly as
// highlightPartyNames already would. The clickable text is carried in a
// data-action attribute (not inlined into an onclick string) so it can't
// break out of the attribute regardless of what characters the LLM wrote,
// and a single delegated listener on #chat-log reads it back.
//
// "→" is included alongside the usual bullet characters so that story-mode
// hints (app/world/story_progress.py's story_hint/_trigger_directions,
// which prefixes each concrete next-step line with "  → ") become clickable
// the same way -- those lines are literally the engine's own advance_when
// trigger text, not paraphrased, so clicking one and sending it verbatim is
// exactly "the actual part that needs to be typed."
const _BULLET_LINE_RE = /^(\s*[-*•→]\s+)(.+)$/;

// The action box's resting placeholder. Kept here rather than read back off
// the element, so restoring it after the "look around first" lock cannot
// drift if the markup changes.
const PLACEHOLDER_DEFAULT =
  "Describe your action\u2026  \u00b7  type help for commands and tips";

// `isLinkable(actionText)` gates which bullet lines actually become
// clickable; a line it rejects still renders (escaped, party names
// highlighted) but plain, same as an ordinary non-bullet line. Defaults to
// "every bullet line" for ordinary narration. See streamHintResponse's own
// call for why a hint needs a narrower filter: movement ("Go to X") only
// ever happens through the left pane's own exit list, never by
// typing/clicking a filled action box, so making a hint's "Go to X" line
// clickable just fills the box with text that does nothing useful there.
function linkifyNarration(rawText, isLinkable = () => true) {
  return rawText
    .split("\n")
    .map(line => {
      const m = line.match(_BULLET_LINE_RE);
      if (!m) return highlightPartyNames(line);
      const [, prefix, actionText] = m;
      const trimmed = actionText.trim();
      if (!isLinkable(trimmed)) return highlightPartyNames(line);
      const attrSafe = esc(trimmed).replace(/"/g, "&quot;");
      return `${esc(prefix)}<span class="action-suggestion" data-action="${attrSafe}" title="Click to use this action">${highlightPartyNames(trimmed)}</span>`;
    })
    .join("\n");
}

// Hint responses (app/world/story_progress.py's story_hint) mix several
// direction shapes on their own "  → " lines -- "Go to X[...]", "Talk to
// X[...]", "Get hold of the X.", "You are in the right place...". Only
// "Talk to" is a real, typeable action worth a click-to-fill shortcut;
// every other shape is either a movement instruction (handled by the left
// pane, never by typing) or a plain status statement with nothing to fill
// the action box with. User-directed 2026-09-20.
const _HINT_LINKABLE_RE = /^Talk to\b/i;
function linkifyHint(rawText) {
  return linkifyNarration(rawText, actionText => _HINT_LINKABLE_RE.test(actionText));
}

// Turn the subjects an NPC can actually discuss into clickable follow-ups.
//
// The server sends the authored topic list (see npc_followup_topics) because
// it is the only side that knows it. Guessing from the prose would offer
// subjects the NPC has no line for, which is precisely the dead end the
// 2026-07-29 playtest hit: every off-topic question came back as "I don't
// know about that", and the story could not move.
//
// Runs on already-escaped HTML from linkifyNarration, so it must not corrupt
// existing markup: matching is skipped inside tags and inside the data-action
// attributes linkifyNarration has already written.
function linkifyFollowups(html) {
  const fu = state.followups;
  state.followups = null;              // one turn only
  if (!fu || !Array.isArray(fu.topics) || !fu.topics.length) return html;

  // Longest first, so "the beast from water" wins over "the beast".
  const topics = [...fu.topics].sort((a, b) => b.length - a.length);
  const npc = fu.npc || "";

  // Split on tags and only substitute inside the text runs between them.
  const parts = html.split(/(<[^>]*>)/);
  let linked = 0;
  // Depth of enclosing spans that are ALREADY interactive or highlighted.
  // Linking inside one of those nests a second clickable element: clicking a
  // bullet-line suggestion would then insert a topic question instead of the
  // suggested action, and a player name would silently become a link.
  let insideMarked = 0;
  for (let i = 0; i < parts.length; i++) {
    if (parts[i].startsWith("<")) {
      if (/^<span[^>]*\b(action-suggestion|dm-player-name)\b/.test(parts[i])) {
        insideMarked++;
      } else if (/^<\/span>/.test(parts[i]) && insideMarked > 0) {
        insideMarked--;
      }
      continue;                                   // never touch a tag
    }
    if (insideMarked > 0) continue;
    for (const topic of topics) {
      if (!topic) continue;
      const safe = topic.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      // Escaped text, so an apostrophe in a topic is &#x27; by now; compare
      // on the escaped form to stay in sync with esc().
      const pattern = new RegExp(`\\b(${esc(safe)})\\b`, "i");
      if (!pattern.test(parts[i])) continue;
      // Topics are authored from the NPC's point of view ("my glasses"), so
      // flip the possessive round for the player's phrasing.
      const asked = topic.replace(/^my\b/i, "your");
      const action = esc(`Ask ${npc} about ${asked}`).replace(/"/g, "&quot;");
      parts[i] = parts[i].replace(
        pattern,
        `<span class="followup-link action-suggestion" data-action="${action}" ` +
        `title="Ask ${esc(npc)} about this">$1</span>`
      );
      linked++;
      if (linked >= 4) break;   // a wall of links is as unhelpful as none
    }
    if (linked >= 4) break;
  }
  return parts.join("");
}

// Make the DM's "(or I can repeat the original description)" clickable.
//
// In story mode a repeated room description is replaced with a short factual
// delta rather than freshly written prose: these descriptions come from the
// source text, so inventing a variation is a fidelity loss. The full passage
// stays one click away instead.
//
// Clicking runs the SAME deterministic path as the Look Again button
// (/describe-room, no LLM call), so the repeat is verbatim by construction
// and cannot be trimmed by the repeat guard or drift into something new.
//
// The sentence is plain text in the narration too, so if this never runs the
// player still learns the option exists.
function linkifyRepeatOffer(html) {
  const offer = state.repeatOffer;
  state.repeatOffer = null;              // one turn only
  if (!offer || !offer.phrase) return html;

  const needle = esc(offer.phrase);
  const idx = html.indexOf(needle);
  if (idx === -1) return html;           // wording drifted; leave it alone

  const link =
    `<span class="repeat-offer-link" title="Show the full description again">` +
    `${needle}</span>`;
  return html.slice(0, idx) + link + html.slice(idx + needle.length);
}

// Only ever called when the campaign's debug_translation setting is on
// (app/world/language_settings.py) and at least one of understood_input/
// narrated_english arrived this turn (see the debug_translation branch in
// the SSE loop above). Appends a small, unobtrusive link to the message
// div; the actual English text is stashed in data attributes and only
// rendered into a dismissible overlay when clicked (delegated click
// handler further down, `.debug-translation-link`).
function appendDebugTranslationLink(div, debugTranslation) {
  const link = document.createElement("span");
  link.className = "debug-translation-link";
  link.title = "Verify the English the game understood/narrated";
  link.textContent = "🔍 view english text";
  link.dataset.understood = debugTranslation.understood_input || "";
  link.dataset.narrated = debugTranslation.narrated_english || "";
  div.appendChild(document.createElement("br"));
  div.appendChild(link);
}

function showDebugTranslationOverlay(understoodInput, narratedEnglish) {
  const overlay = document.createElement("div");
  overlay.className = "modal-overlay";
  const box = document.createElement("div");
  box.className = "modal-box";
  box.style.width = "480px";
  let html = "<h2>Understood (English)</h2>";
  if (understoodInput) {
    html += `<p><strong>Your action, as understood:</strong><br>${esc(understoodInput)}</p>`;
  }
  if (narratedEnglish) {
    html += `<p><strong>Narrator's response, before translation:</strong><br>${esc(narratedEnglish)}</p>`;
  }
  html += `<div class="btn-row"><button class="btn btn-secondary" type="button">Close</button></div>`;
  box.innerHTML = html;
  overlay.appendChild(box);
  const dismiss = () => overlay.remove();
  box.querySelector("button").addEventListener("click", dismiss);
  overlay.addEventListener("click", e => { if (e.target === overlay) dismiss(); });
  document.body.appendChild(overlay);
}

function highlightPartyNames(text) {
  if (!state.partyNames.length) return esc(text);
  // HTML-escape first, then wrap known player names in a span
  let result = esc(text);
  // Sort longest first to avoid partial matches (e.g. "Bob" inside "Bobby")
  const sorted = [...state.partyNames].sort((a, b) => b.length - a.length);
  for (const name of sorted) {
    if (!name) continue;
    const safe = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    // Word-boundary match, case-sensitive
    result = result.replace(
      new RegExp(`\\b${safe}\\b`, "g"),
      `<span class="dm-player-name">${esc(name)}</span>`
    );
  }
  return result;
}

function subscribeToPartyEvents() {
  if (!state.campaign || !state.character) return;
  if (state.eventSource) { state.eventSource.close(); state.eventSource = null; }
  const url = `/api/campaigns/${state.campaign.id}/events?character_id=${state.character.id}&client_id=${state.clientId}`;
  const es = new EventSource(url);
  state.eventSource = es;
  es.onmessage = (e) => {
    if (!e.data) return;
    try { handlePartyEvent(JSON.parse(e.data)); } catch { /* ignore */ }
  };
  es.onerror = () => console.warn("Party event stream disconnected; browser will retry.");
}

// Active party DM streams keyed by character_id
const _partyDmDivs = new Map();

let _npcTabTimer = null;
function handlePartyEvent(ev) {
  // Anything that can change who is where: refresh the NPCs tab (if it is the one showing) a moment after the last event.
  if (ev && !/chunk|status|chat|dice|action_start/.test(ev.type || "")) {
    clearTimeout(_npcTabTimer);
    _npcTabTimer = setTimeout(() => { if (_currentTab === "npcs" && !state.streaming) loadNPCs(); }, 600);
  }
  const myLoc = state.character?.current_location;
  switch (ev.type) {
    case "player_join":
      addPresenceMsg(`${ev.character_name} has joined the adventure.`);
      loadPartyInRoom();
      break;

    case "player_respawned":
      // Broadcast to every connected client (app/api/combat.py's
      // _publish_respawns / world_engine.py's trap-damage path) --
      // user's explicit ask: anyone else playing needs to know a party
      // member was defeated and woke up at the start, not just the
      // defeated player's own client. The acting player's own client
      // already showed this via handleRespawnedPlayers() from its own
      // request's response, so skip re-showing it to avoid a duplicate.
      if (ev.character_name !== state.character?.name) {
        const where = ev.location_name ? ` at ${ev.location_name}` : " at the beginning";
        addPresenceMsg(`☠ ${ev.character_name} was defeated and has respawned${where}.`);
        loadPartyInRoom();
      }
      break;

    case "player_defeated_awaiting_respawn_choice":
      // Pending-choice counterpart to player_respawned above (see
      // app/api/combat.py's _publish_respawn_choice_pending and
      // app/world/world_engine.py's trap-damage path) -- fires once, when
      // the choice is staged. The defeated player's own client shows the
      // real modal via handleRespawnChoicePending() from its own
      // response, so this is presence-only for everyone else.
      if (ev.character_name !== state.character?.name) {
        addPresenceMsg(`☠ ${ev.character_name} was defeated and is choosing where to wake up.`);
      }
      break;

    case "player_move":
      if (ev.character_id === state.character?.id) {
        // This character was relocated by something other than its own
        // action (an external driver, a companion script, an admin tool) --
        // refresh live instead of leaving the map stale until a reload.
        refreshCharacter();
        loadPartyInRoom();
        loadLocationLoot();
        break;
      }
      if (ev.from_location_id === myLoc) {
        addPresenceMsg(ev.direction ? `${ev.character_name} departs to the ${ev.direction}.` : `${ev.character_name} leaves.`);
        loadPartyInRoom();
      } else if (ev.to_location_id === myLoc) {
        addPresenceMsg(ev.direction ? `${ev.character_name} arrives from the ${ev.direction}.` : `${ev.character_name} arrives.`);
        loadPartyInRoom();
      }
      break;

    case "party_action_start":
      if (ev.location_id === myLoc) {
        // Show the question as a shared player message, then open a streaming DM div
        addSharedPlayerMsg(ev.character_name, ev.action);
        _openPartyDmDiv(ev.character_id);
        // Input stays open: the server answers one action at a time and queues the next.
      }
      break;

    case "party_story":       // story text another player was shown, and I was there for (or it moves us all)
      if (ev.to?.includes(state.character?.id)) {
        const log = $("chat-log");
        const div = document.createElement("div");
        div.className = "msg msg-dm";
        div.textContent = ev.text;
        log.appendChild(div);
        log.scrollTop = log.scrollHeight;
        attachTtsControls(div, ev.text, null);
      }
      break;

    case "party_action_status":
      if (ev.location_id === myLoc) {
        _setPartyDmStatus(ev.character_id, ev.status);
      }
      break;

    case "party_action_chunk":
      if (ev.location_id === myLoc) {
        _appendPartyDmChunk(ev.character_id, ev.text);
      }
      break;

    case "party_dice":
      if (ev.location_id === myLoc && ev.dice) {
        addRoll(ev.dice, ev.character_name);
      }
      break;

    case "party_action_done":
      if (ev.location_id === myLoc) {
        if (ev.text && _partyDmDivs.has(ev.character_id)) _partyDmDivs.get(ev.character_id).text = ev.text;
        _closePartyDmDiv(ev.character_id, ev.character_name);
        // Quests are shared campaign-wide state -- a co-located party
        // member's turn can advance the same quest this client is showing,
        // and nothing else refreshes this panel from an SSE event.
        refreshQuests();
      }
      break;

    case "party_chat":
      if (ev.location_id === myLoc) {
        addPartyMsg(ev.character_name, ev.message);
      }
      break;

    case "chapter_transition":
      // The chapter marker is shared, campaign-wide state (see
      // app/world/chapters.py) -- every connected client sees the modal.
      // The party stays together (app/world/party.py), so it moved us too.
      showChapterTransition(ev, true);     // the party stays together: everyone has moved
      break;

    case "campaign_restarted":
      // The world was just wiped and re-populated out from under this
      // client's stale in-memory session_id -- resync everything instead
      // of leaving the player sending actions into a session that no
      // longer exists.
      addSystem(`This adventure was restarted. Resyncing...`);
      _resyncAfterRestart();
      break;

    case "item_dropped":
      if (ev.location_id === myLoc) {
        addPresenceMsg(`${ev.character_name} drops ${ev.item_name}.`);
        loadLocationLoot();
      }
      break;

    case "item_taken":
      if (ev.location_id === myLoc) {
        addPresenceMsg(`${ev.character_name} takes ${ev.item_name}.`);
        loadLocationLoot();
      }
      break;

    case "item_given":
      if (ev.location_id === myLoc) {
        addPresenceMsg(`${ev.character_name} gives ${ev.item_name} to ${ev.to_name}.`);
        // Only the recipient's own inventory needs a refresh, and only if
        // it's this browser tab's character.
        if (ev.to_type === "player" && ev.to_id === state.character?.id) {
          _reloadInventory();
        }
      }
      break;

    case "arch_applied":
      // Someone else's Arch session just changed the world -- Arch's own
      // confirmArchActions() already refreshes the acting client itself,
      // this is purely for everyone ELSE connected to the same campaign.
      addSystem("The story around you has just been reshaped.");
      _archRefreshSweep();
      break;
  }
}

// ── Party DM streaming helpers ─────────────────────────────────────────────

function addSharedPlayerMsg(charName, action) {
  const log = $("chat-log");
  const div = document.createElement("div");
  div.className = "msg msg-player-shared";
  div.innerHTML = `<span class="shared-player-name">${esc(charName)}</span>${esc(action)}`;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

function _openPartyDmDiv(characterId) {
  const log = $("chat-log");
  const div = document.createElement("div");
  div.className = "msg msg-dm cursor-blink";
  div.textContent = "";
  log.appendChild(div);
  _partyDmDivs.set(characterId, { div, text: "" });
  log.scrollTop = log.scrollHeight;
}

function _setPartyDmStatus(characterId, status) {
  const entry = _partyDmDivs.get(characterId);
  if (!entry) return;
  entry.div.textContent = _statusLabel(status);
  entry.div.classList.add("msg-status-pending");
  $("chat-log").scrollTop = $("chat-log").scrollHeight;
}

function _appendPartyDmChunk(characterId, chunk) {
  const entry = _partyDmDivs.get(characterId);
  if (!entry) return;
  entry.div.classList.remove("msg-status-pending");
  entry.text += chunk;
  entry.div.textContent = entry.text;
  $("chat-log").scrollTop = $("chat-log").scrollHeight;
}

function _closePartyDmDiv(characterId, characterName) {
  const entry = _partyDmDivs.get(characterId);
  if (!entry) return;
  entry.div.classList.remove("cursor-blink", "msg-status-pending");
  if (entry.text) {
    entry.div.innerHTML = linkifyNarration(entry.text);
  } else {
    // No narration chunks ever arrived -- the only way that happens is a
    // "notice" turn (movement/item lockdown, see app/agents/narrator.py),
    // which is private to whoever sent the action and never broadcast.
    // Without this, co-located observers saw a Narrator bubble open and
    // close completely empty, indistinguishable from a real failure.
    entry.div.textContent = `${characterName || "They"} was addressing another player.`;
  }
  $("chat-log").scrollTop = $("chat-log").scrollHeight;
  _partyDmDivs.delete(characterId);
}

function addPartyMsg(charName, message) {
  const log = $("chat-log");
  const div = document.createElement("div");
  div.className = "msg msg-party";
  div.innerHTML = `<span class="party-name">${esc(charName)}</span>: ${esc(message)}`;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

function addPresenceMsg(text) {
  const log = $("chat-log");
  const div = document.createElement("div");
  div.className = "msg msg-presence";
  div.textContent = text;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

async function sendPartyChat(message) {
  if (!state.campaign || !state.character) return;
  try {
    await post(`/api/campaigns/${state.campaign.id}/party-chat`, {
      character_id: state.character.id,
      message,
    });
    // Show own speech locally (the server won't echo it back to us)
    addPartyMsg(state.character.name, message);
  } catch (err) {
    addSystem(`Party chat error: ${err.message}`);
  }
}

// ── Session badge ─────────────────────────────────────────────────────────────
function updateBadge() {
  const badge = $("session-badge");
  if (state.campaign && state.session) {
    badge.textContent = `${state.campaign.name} · Session ${state.session.session_number}`;
  } else if (state.campaign) {
    badge.textContent = state.campaign.name;
  } else {
    badge.textContent = "No campaign";
  }
}

// Story-mode chapter progress (app/world/chapters.py) -- hidden entirely
// for a campaign that doesn't use chapters at all (chapter: null), which
// is every campaign before this feature existed and any story-mode
// import that didn't set `chapters:`.
let _lastChapterSeen = null;
async function refreshChapterBadge() {
  const badgeEl = $("chapter-badge");
  if (!state.campaign) { badgeEl.classList.add("hidden"); _lastChapterSeen = null; return; }
  try {
    const status = await get(`/api/world/${state.campaign.id}/chapter`);
    if (!status.chapter) { badgeEl.classList.add("hidden"); _lastChapterSeen = null; return; }
    // A chapter change can silently teleport the party to the new chapter's
    // opening scene -- flash the gold oval briefly so the jump is noticed.
    // Skip the flash on the very first load (nothing changed, the player
    // just arrived) by only reacting once a chapter has already been seen.
    if (_lastChapterSeen !== null && status.chapter !== _lastChapterSeen) {
      badgeEl.classList.remove("just-changed");
      void badgeEl.offsetWidth;            // restart the animation if mid-flash
      badgeEl.classList.add("just-changed");
      setTimeout(() => badgeEl.classList.remove("just-changed"), 5000);
      if (_currentTab === "npcs") loadNPCs();     // people move with the story: refresh who is where
      // New parts of the world open up as the story moves on (the server hides exits to rooms the
      // story has not reached): reread the map so the new exits appear without a page reload.
      loadLocations();
    }
    _lastChapterSeen = status.chapter;
    badgeEl.textContent = status.chapter;
    badgeEl.title = `Chapter ${status.index + 1} of ${status.total} -- how far the story has progressed`;
    badgeEl.classList.remove("hidden");
  } catch {
    badgeEl.classList.add("hidden");
  }
}

// Story-point counter (story-mode only) -- how many of the campaign's beats
// the player has completed. Hidden entirely for module campaigns and for any
// story campaign with no stages, same contract as the chapter badge above.
//
// Counts STAGES rather than quests: a stage is what one hint asks for, so it
// is what the player experiences as a single step. "2/7 quests" would badly
// understate someone twenty beats into thirty-eight.
let _lastStoryDone = null;

async function refreshStoryProgress() {
  const el = $("story-progress-badge");
  if (!el) return;
  if (!state.campaign) { el.classList.add("hidden"); _lastStoryDone = null; return; }
  try {
    const p = await get(`/api/world/${state.campaign.id}/story-progress`);
    if (!p.story_mode || !p.total) { el.classList.add("hidden"); return; }
    el.textContent = `\u2726 ${p.done} / ${p.total}`;
    el.title = `${p.done} of ${p.total} story points reached`;
    el.classList.remove("hidden");
    // Pulse only on an actual gain, not on the first load of a session.
    // Mirrors the chapter badge: restart the animation if two gains land
    // close together, and clear the class once the finite pulse is done.
    if (_lastStoryDone !== null && p.done > _lastStoryDone) {
      el.classList.remove("advanced");
      void el.offsetWidth;                 // restart the animation if mid-pulse
      el.classList.add("advanced");
      setTimeout(() => el.classList.remove("advanced"), 3500);
    }
    _lastStoryDone = p.done;
    if (p.done >= p.total && !state.streaming) offerEnding();
  } catch {
    el.classList.add("hidden");
  }
}

// Current-objective popup (GET .../current-objective, app/world/
// story_progress.py's current_objective_detail) -- the "why" behind the
// objective line automatically woven into narration (see
// app/agents/narrator.py's _current_story_objective). Refreshed on the
// same cadence chapter/story-progress already are, so it's never more
// than one turn stale. Hidden entirely for a module-mode campaign or a
// story with no beat currently active, same contract as those badges.
let _currentObjective = null;
// While a scene-jumping conversation is held, this is the location id the
// player will be teleported to when they press "Continue to the next scene". Any
// map exit pointing there is suppressed (renderLocationPanel) -- the button
// is the only sanctioned way through, so a competing walkable exit into
// the next chapter must not render. null when no scene is held.
let _sceneHeldTo = null;

async function refreshObjectiveBadge() {
  const btn = $("objective-badge");
  if (!state.campaign) {
    btn.classList.add("hidden"); _currentObjective = null;
    _sceneHeldTo = null;
    setContinueStoryButton(false); return;
  }
  try {
    const detail = await get(`/api/world/${state.campaign.id}/current-objective`);
    if (!detail.objective) {
      btn.classList.add("hidden"); _currentObjective = null;
      _sceneHeldTo = null;
      setContinueStoryButton(false); return;
    }
    _currentObjective = detail;
    btn.classList.remove("hidden");
    _sceneHeldTo = detail.scene_ready ? (detail.scene_held_to || null) : null;
    setContinueStoryButton(!!detail.scene_ready);
    renderLocationPanel();
  } catch {
    btn.classList.add("hidden");
    _currentObjective = null;
    _sceneHeldTo = null;
    setContinueStoryButton(false);
  }
}

// "Continue to the next scene" -- shown only while a scene-jumping conversation is
// being held (GET current-objective's scene_ready). Clicking it forces
// the beat through: the chapter jump + relocation + the "story moves on"
// modal, so the player leaves the conversation on their own terms instead
// of being teleported mid-answer. The button lives in index.html; this
// just toggles its visibility.
function setContinueStoryButton(show) {
  const b = $("continue-story-btn");
  if (b) b.classList.toggle("hidden", !show);
}

async function continueStory() {
  if (!state.campaign || !state.character) return;
  const b = $("continue-story-btn");
  if (b) b.disabled = true;
  const locBefore = state.character.current_location;
  try {
    const r = await post(`/api/world/${state.campaign.id}/advance-scene`,
                         { character_id: state.character.id });
    if (r.advanced) {
      _sceneHeldTo = null;
      setContinueStoryButton(false);
      await refreshCharacter();
      renderLocationPanel();
      refreshOpenSidebarTab();
      _nudgeLookAfterTeleport(locBefore);
      showStoryNotices(r.notices);   // arriving completed a story step
      // Build the modal from this response directly rather than waiting on
      // the server's chapter_transition broadcast (still published, for
      // OTHER connected clients) -- a dropped/delayed event used to mean
      // this button silently relocated the player with no recap narration
      // ever shown and no error either, just the "click Look Around" nudge
      // above as a floor.
      if (r.chapter) {
        showChapterTransition({
          chapter: r.chapter,
          index: r.index,
          total: r.total,
          character_id: state.character.id,
          location_name: r.location_name,
          location_changed: r.location_changed,
          transition_note: r.transition_note,
        }, true);
      }
    }
  } catch (err) {
    addSystem(err.message || "Could not continue the story.");
  } finally {
    if (b) b.disabled = false;
  }
}

function openObjectiveModal() {
  if (!_currentObjective) return;
  $("objective-quest-name").textContent = _currentObjective.quest_name || "Objective";
  $("objective-text").textContent = _currentObjective.objective;
  $("objective-quest-desc").textContent = _currentObjective.quest_description || "";
  // Stale answer/question from a previous objective shouldn't linger --
  // this is a fresh Q&A each time the popup opens.
  $("objective-question-input").value = "";
  const answerEl = $("objective-answer");
  answerEl.textContent = "";
  answerEl.classList.add("hidden");
  $("objective-modal").classList.remove("hidden");
}

function closeObjectiveModal() {
  $("objective-modal").classList.add("hidden");
}

async function askObjectiveQuestion() {
  if (!state.campaign || !state.character) return;
  const input = $("objective-question-input");
  const question = input.value.trim();
  if (!question) return;
  const btn = $("objective-question-btn");
  const answerEl = $("objective-answer");
  btn.disabled = true;
  btn.textContent = "Asking…";
  answerEl.textContent = "";
  answerEl.classList.add("hidden");
  try {
    const result = await post(`/api/world/${state.campaign.id}/objective-question`, {
      character_id: state.character.id, question,
    });
    answerEl.textContent = result.answer;
    answerEl.classList.remove("hidden");
    input.value = "";
  } catch (err) {
    answerEl.textContent = `Couldn't get an answer: ${err.message}`;
    answerEl.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Ask";
  }
}

// Book title/info page (story-mode only) -- real-world author/foreword
// captured at import time (story_chunk_extract.txt's BOOK_INFO block).
// Hidden entirely unless at least one of author/foreword is actually
// present, which is every campaign before this feature existed, every
// module-mode campaign, and any story import whose source had no stated
// author or no foreword at all (most books don't have one).
let _bookInfo = null;

async function refreshBookInfoBadge() {
  const btn = $("book-info-btn");
  if (!state.campaign) { btn.classList.add("hidden"); _bookInfo = null; _linkStoryName(); return; }
  try {
    const info = await get(`/api/campaigns/${state.campaign.id}/book-info`);
    // Music credits count too: a campaign with free (CC BY) music but no author or foreword still needs a place
    // where the player can see who made the music.
    const hasCredits = (info.music_credits && info.music_credits.length) || info.music_credit;
    if (!info.author && !info.foreword && !info.dedication && !hasCredits) { btn.classList.add("hidden"); _bookInfo = null; _linkStoryName(); return; }
    _bookInfo = info;
    btn.classList.remove("hidden");
  } catch {
    btn.classList.add("hidden");
    _bookInfo = null;
  }
  _linkStoryName();
}

// The story's name at the top opens the same page as 📖 About; only a link when there is a page to open.
function _linkStoryName() {
  const badge = $("session-badge");
  const on = !!_bookInfo;
  badge.classList.toggle("is-link", on);
  for (const [attr, value] of [["role", "button"], ["tabindex", "0"], ["title", "About this story"]]) {
    if (on) badge.setAttribute(attr, value); else badge.removeAttribute(attr);
  }
  badge.onclick = on ? openBookInfoModal : null;
  badge.onkeydown = on ? e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openBookInfoModal(); } } : null;
}

// The cover: art/cover.png from the campaign's art pack with the title and byline laid over it as real text. The
// title comes from campaign.yaml `cover_title` (else the name without a trailing "(...)"), the byline from
// `cover_author` (else a short `author`). No cover picture: the box stays hidden and the page is as it was.
async function _renderBookCover() {
  const box = $("book-info-cover");
  box.classList.add("hidden");
  try {
    const art = await _ensureSceneArtManifest();
    if (!art || !art.cover || !_bookInfo) return;
    const title = (_bookInfo.cover_title || String(_bookInfo.title || "").replace(/\s*\([^)]*\)\s*$/, "")).trim().toUpperCase();
    const words = title.split(/\s+/).filter(Boolean);
    const lead = words.length > 2 && ["THE", "A", "AN"].includes(words[0]) ? words.shift() : "";
    const rows = words.length <= 3 ? words : [words.join(" ")];
    const titleEl = $("book-info-cover-title");
    titleEl.textContent = "";
    const add = (cls, text) => { const d = document.createElement("span"); d.className = cls; d.textContent = text; titleEl.appendChild(d); };
    if (lead) add("t-small", lead);
    rows.forEach(w => add("t-big", w));
    add("t-rule", "");
    const by = _bookInfo.cover_author || (_bookInfo.author && _bookInfo.author.length <= 40 ? _bookInfo.author : "");
    $("book-info-cover-author").textContent = by;
    const img = $("book-info-cover-img");
    img.onload = () => box.classList.remove("hidden");
    img.src = _sceneArtUrl(art.cover);
  } catch (_) { /* no cover is fine */ }
}

function openBookInfoModal() {
  if (!_bookInfo) return;
  _renderBookCover();
  $("book-info-title").textContent = _bookInfo.title;
  $("book-info-author").textContent = _bookInfo.author ? `by ${_bookInfo.author}` : "";
  // The author's web page (campaign.yaml `author_url`; the server only passes plain http/https links).
  const linkWrap = $("book-info-link-wrap");
  if (_bookInfo.author_url) {
    $("book-info-link").href = _bookInfo.author_url;
    $("book-info-link").textContent = _bookInfo.author_url_label
      || (_bookInfo.author ? `Visit ${_bookInfo.author}\u2019s website` : "Visit the author\u2019s website");
    linkWrap.classList.remove("hidden");
  } else {
    linkWrap.classList.add("hidden");
  }
  const aboutWrap = $("book-info-about-wrap");
  if (_bookInfo.description) {
    $("book-info-about").textContent = _bookInfo.description;
    aboutWrap.classList.remove("hidden");
  } else {
    aboutWrap.classList.add("hidden");
  }
  // Music credits: the structured list (campaign.yaml `music.credits`), else the older single line. The Music window
  // shows the same thing (static/js/credits.js).
  const musicEl = $("book-info-music");
  musicEl.classList.toggle("hidden", !renderMusicCredits(musicEl, _bookInfo.music_credits, _bookInfo.music_credit));
  const wrap = $("book-info-foreword-wrap");
  if (_bookInfo.foreword) {
    $("book-info-foreword").textContent = _bookInfo.foreword;
    wrap.classList.remove("hidden");
  } else {
    wrap.classList.add("hidden");
  }
  const dedication = $("book-info-dedication");
  dedication.textContent = _bookInfo.dedication || "";
  dedication.classList.toggle("hidden", !_bookInfo.dedication);
  $("book-info-modal").classList.remove("hidden");
}

// ── Campaign selector modal ───────────────────────────────────────────────────

// Gate in front of openCampaignModal() -- switching, creating, restarting,
// or deleting a campaign changes the shared world for every connected
// player, not just whoever clicks the button, so it's PIN-protected
// (configured server-side in config.yaml, never sent to the browser --
// only a true/false match comes back). The button itself is always
// visible; this is the actual access control, not button visibility.
async function openCampaignPicker() {
  const pin = prompt("Enter PIN to manage campaigns:");
  if (pin === null) return; // cancelled
  try {
    const result = await post("/api/admin/verify-campaigns-pin", { pin });
    if (!result.valid) {
      alert("Incorrect PIN.");
      return;
    }
  } catch (err) {
    alert(`Could not verify PIN: ${err.message}`);
    return;
  }
  _campaignsPin = pin;
  await openCampaignModal();
}

let _campaignsPin = null;      // for the campaign builder, opened from inside this window; never persisted

async function openCampaignModal() {
  const modal = $("campaign-modal");
  modal.classList.remove("hidden");
  await Promise.all([refreshCampaignList(), loadTemplateList(), loadWebSearchSetting(), loadLanguageChoices()]);
}

// The language menus offer English, plus each language the server has a read-aloud voice installed for
// (docs/LANGUAGES.md). Asked again every time the screen opens, so newly installed voices show without a restart.
let _allLanguageOptions = null;

async function loadLanguageChoices() {
  const selects = ["new-campaign-input-language", "new-campaign-output-language"].map($);
  _allLanguageOptions ||= [...selects[0].options].map(o => [o.value, o.textContent]);
  let voices = [];
  try { voices = (await get("/api/tts/voices")).voices || []; } catch { /* English only */ }
  const installed = (code) => code === "en" || voices.some(v => v.lang_code === code || v.lang_code.startsWith(code + "-"));
  const offered = _allLanguageOptions.filter(([code]) => installed(code));
  for (const sel of selects) {
    const chosen = sel.value;
    sel.replaceChildren(...offered.map(([code, name]) => new Option(name, code)));
    sel.value = offered.some(([code]) => code === chosen) ? chosen : "en";
  }
}

// The master switch for web lookups; off unless the player turns it on.
async function loadWebSearchSetting() {
  try { $("web-search-toggle").checked = (await get("/api/play/web-search/setting")).enabled; }
  catch { $("web-search-toggle").checked = false; }
}

async function setWebSearch(on) {
  try { $("web-search-toggle").checked = (await post("/api/play/web-search/setting", { enabled: on })).enabled; }
  catch (err) { alert(`Could not save that: ${err.message}`); await loadWebSearchSetting(); }
}

// Installation self-check (app/core/self_check.py): problems first, what passed folded away.
async function runSystemCheck() {
  const box = $("system-check-report");
  box.classList.remove("hidden");
  box.textContent = "Checking… this can take a few seconds.";
  let report;
  try {
    report = await get("/api/admin/system-check");
  } catch (err) {
    box.textContent = "The check could not run. In a terminal, run: python tools/system_check.py";
    return;
  }
  box.textContent = "";
  const line = (parent, text, style) => {
    const el = document.createElement("div");
    el.textContent = text;                       // error text comes from the system: never as HTML
    if (style) el.style.cssText = style;
    parent.appendChild(el);
    return el;
  };
  const { fail, warn, ok } = report.counts;
  const app = report.results.find((r) => r.group === "Amelia Project");
  if (app) line(box, `Amelia Project version ${app.detail}`, "margin-bottom:4px");
  line(box, fail ? `✖ ${fail} problem(s) to fix, ${warn} warning(s)`
    : warn ? `⚠ The game can run. ${warn} warning(s).` : "✔ Everything checked out.", "font-weight:bold;margin-bottom:6px");
  const show = (parent, r) => {
    const mark = { ok: "✔", warn: "⚠", fail: "✖" }[r.status];
    line(parent, `${mark} ${r.group}: ${r.name}${r.detail ? " — " + r.detail : ""}`, "margin-top:4px;word-break:break-word");
    if (r.status !== "ok" && r.fix) line(parent, `What to do: ${r.fix}`, "margin-left:20px;color:var(--text-secondary)");
  };
  for (const status of ["fail", "warn"]) report.results.filter((r) => r.status === status).forEach((r) => show(box, r));
  const passed = document.createElement("details");
  const summary = document.createElement("summary");
  summary.textContent = `${ok} checks passed`;
  summary.style.cssText = "cursor:pointer;margin-top:8px";
  passed.appendChild(summary);
  report.results.filter((r) => r.status === "ok").forEach((r) => show(passed, r));
  box.appendChild(passed);
}

function closeCampaignModal() { $("campaign-modal").classList.add("hidden"); }

async function refreshCampaignList() {
  const list = $("campaign-list");
  list.innerHTML = "<p style='color:var(--text-muted)'>Loading…</p>";
  try {
    const campaigns = await get("/api/campaigns/");
    list.innerHTML = "";
    if (campaigns.length === 0) {
      list.innerHTML = `
        <p style='color:var(--text-muted)'>
          No campaigns yet. Click one of the templates under
          <strong>Load Campaign Template</strong> below to import a
          ready-made adventure. To add your own, drop a
          <code>campaign.yaml</code> file under a new folder in
          <code>campaigns/</code> and reopen this screen.
        </p>`;
      return;
    }
    const grid = document.createElement("div");
    grid.className = "campaign-grid";
    campaigns.forEach(c => {
      const card = document.createElement("div");
      card.className = "campaign-card";
      card.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:6px">
          <h3 style="flex:1;min-width:0">${esc(c.name)}</h3>
          <button class="campaign-restart-btn" title="Edit this campaign's locations, NPCs, quests, items, and lore" onclick="event.stopPropagation();openWorldEditor(${c.id})">✎</button>
          <button class="campaign-restart-btn" title="Restart adventure (reset world, keep characters)" onclick="event.stopPropagation();restartCampaign(${c.id},this)">⟲</button>
          <button class="campaign-delete-btn" title="Delete campaign" onclick="event.stopPropagation();deleteCampaign(${c.id},this)">✕</button>
        </div>
        <p class="campaign-desc">${esc(c.description || c.setting)}</p>
        <div style="margin-top:6px;display:flex;gap:4px;flex-wrap:wrap">
          <span class="tag">${esc(c.tone)}</span>
          <span class="tag">${esc(c.setting)}</span>
        </div>
      `;
      card.onclick = () => selectCampaign(c);
      grid.appendChild(card);
    });
    list.appendChild(grid);
  } catch (err) {
    list.innerHTML = `<p style='color:var(--red)'>Error: ${esc(err.message)}</p>`;
  }
}

async function deleteCampaign(id, btn) {
  if (!confirm("Delete this campaign and all its data (characters, world state, history)? This cannot be undone. The template it was loaded from is not affected.")) return;
  btn.disabled = true;
  try {
    await del(`/api/campaigns/${id}`);
    await refreshCampaignList();
  } catch (err) {
    alert(`Delete failed: ${err.message}`);
    btn.disabled = false;
  }
}

async function restartCampaign(id, btn) {
  if (!confirm(
    "Restart this adventure? NPCs, locations, quests, and history reset back " +
    "to the beginning. Your characters are kept, but reset to full health at " +
    "the starting location. This cannot be undone."
  )) return;
  btn.disabled = true;
  try {
    await post(`/api/campaigns/${id}/restart`, {});
    await refreshCampaignList();
    alert("Adventure restarted.");
  } catch (err) {
    alert(`Restart failed: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

async function selectCampaign(campaign) {
  // Activate this campaign so all connected players share it
  try {
    campaign = await post(`/api/campaigns/${campaign.id}/activate`, {});
  } catch { /* use original if activate fails */ }
  stopWaiting();
  state.campaign = campaign;
  setCurrencyLabels(campaign);
  await _loadCampaignLanguage();
  closeCampaignModal();
  updateBadge();
  $("chat-log").innerHTML = "";
  addSystem(`Campaign: ${campaign.name}`);
  await openCharacterSelectModal();
}

// Shared by createCampaign() and loadTemplate() -- the language config
// section in #campaign-modal applies to whichever path the user actually
// uses. Fixed for the campaign's lifetime once created (see
// app/world/language_settings.py); there is no later way to change it.
// The improvisation slider: 0 Match the book ... 4 Wild (app/world/improvisation.py has the same five stops).
const _IMPROV_STOPS = [
  ["Match the book", "Nothing is invented. The story, people and items stay as the book has them."],
  ["Faithful", "The book leads. Small unscripted details are allowed."],
  ["Balanced", "Room to explore: the story bends when you go your own way."],
  ["Free", "Your choices change what happens, and the narrator invents more."],
  ["Wild", "Anything can happen. Expect surprises."],
];
function _improvisationLevel() {
  const el = $("new-campaign-improvisation");
  const n = el ? parseInt(el.value, 10) : 0;
  return Number.isFinite(n) ? Math.max(0, Math.min(4, n)) : 0;
}
function _showImprovisationStop() {
  const [name, help] = _IMPROV_STOPS[_improvisationLevel()];
  if ($("new-campaign-improvisation-name")) $("new-campaign-improvisation-name").textContent = name;
  if ($("new-campaign-improvisation-help")) $("new-campaign-improvisation-help").textContent = help;
}
document.addEventListener("input", (e) => {
  if (e.target && e.target.id === "new-campaign-improvisation") _showImprovisationStop();
});

function _selectedCampaignLanguage() {
  return {
    input_language: $("new-campaign-input-language").value,
    output_language: $("new-campaign-output-language").value,
    debug_translation: $("new-campaign-debug-translation").checked,
    narrator_check_ins: $("new-campaign-check-ins") ? $("new-campaign-check-ins").checked : false,
  };
}

// Cheap, no-LLM lookup of the now-current campaign's language config --
// called wherever state.campaign is (re)assigned, so panels that have no
// SSE status concept of their own (Quests, Memory) can show an accurate
// "translation is on, this may take a while" message on their first load
// instead of a bare "Loading…" that looks hung on a cold local model.
async function _loadCampaignLanguage() {
  if (!state.campaign) { state.campaignLanguage = null; return; }
  try {
    state.campaignLanguage = await get(`/api/campaigns/${state.campaign.id}/language`);
  } catch {
    state.campaignLanguage = null;
  }
  _enforceCampaignVoiceLanguage();
}

// The active narrator voice must always be able to actually speak the
// CURRENT campaign's language -- an English voice reading Spanish text (or
// vice versa) comes out badly mispronounced/garbled, not just suboptimal.
// So this OVERRIDES even an explicit prior pick when it's incompatible
// with THIS campaign -- a mismatched voice is never a valid choice,
// regardless of how it got selected (auto-defaulted here, manually chosen
// for a different, differently-languaged campaign, or synced in from
// server prefs). A same-language explicit pick (e.g. always preferring one
// particular Spanish voice over another) is left alone -- only an actual
// language MISMATCH forces a change. Never persists the override (no
// localStorage/server-prefs write): it's re-verified fresh every time a
// campaign is (re)loaded, so a later campaign in yet another language gets
// its own independent check the same way, and an explicit same-language
// pick made earlier is still there in localStorage to be found compatible
// and kept next time.
// The narrator's voice matches the sex of the character being played: the default below, or a voice picked in the menu,
// which is remembered for that character. Where the default is not installed or speaks another language, any matching
// voice; where the character's sex is unknown, the player's usual voice.
// Never overrides the language check below (the voice chosen here is in the campaign's own language).
const DEFAULT_VOICE_BY_SEX = { female: "en_GB-alba-medium", male: "en_GB-northern_english_male-medium" };

async function _applyProtagonistVoice(characterId) {
  if (!tts.available || !tts.voices.length) return;
  if (tts.baseVoice === null) tts.baseVoice = tts.voice;   // the player's usual voice, before any matching
  const outLang = state.campaignLanguage?.output || "en";
  const inLang = (v) => v.lang_code === outLang || v.lang_code.startsWith(outLang + "-");
  const find = (id) => tts.voices.find(v => v.id === id);
  let voice = find(localStorage.getItem(`tts.voice.char.${characterId}`));   // picked for this character
  if (!voice || !inLang(voice)) {
    let gender = "unknown";
    try { gender = (await get(`/api/tts/protagonist-gender?character_id=${characterId}`)).gender; } catch { return; }
    const usual = find(tts.baseVoice);
    const preferred = find(DEFAULT_VOICE_BY_SEX[gender]);
    if (gender === "unknown") voice = usual;
    else if (preferred && inLang(preferred)) voice = preferred;
    else if (usual && usual.gender === gender && inLang(usual)) voice = usual;
    else {
      const pool = tts.voices.filter(v => v.gender === gender && inLang(v));
      pool.sort((a, b) => (b.recommended - a.recommended) || a.label.localeCompare(b.label));
      voice = pool[0] || usual;
    }
  }
  if (!voice) return;
  tts.voice = voice.id;
  tts.autoVoice = tts.voice !== tts.baseVoice;
  const sel = $("tts-voice-select");
  if (sel) sel.value = tts.voice;
  _enforceCampaignVoiceLanguage();
}

function _enforceCampaignVoiceLanguage() {
  if (!tts.available || !tts.voices.length) return;
  const outLang = state.campaignLanguage?.output || "en";
  // Piper's lang_code is a bare 2-letter family ("es", "fr"); Kokoro's is
  // occasionally region-qualified ("fr-fr", "pt-br") -- match either shape.
  const matches = (v) => v.lang_code === outLang || v.lang_code.startsWith(outLang + "-");
  const current = tts.voices.find(v => v.id === tts.voice);
  if (current && matches(current)) return;   // already compatible -- leave it alone
  const pool = tts.voices.filter(matches);
  if (!pool.length) return;   // this engine has no voice in that language at all -- nothing to switch to
  pool.sort((a, b) => (b.recommended - a.recommended) || a.label.localeCompare(b.label));
  tts.voice = pool[0].id;
  const sel = $("tts-voice-select");
  if (sel) sel.value = tts.voice;
}

// Called once when starting or resuming a session (selectCharacter), only
// for a campaign with any non-English language configured. Blocks the
// screen with a flashing-cursor notice until the shared model is warmed
// in Ollama (POST /api/admin/ollama/warm), so the panels and first turn
// that come right after this -- which is exactly when quests/memories/
// narration first pay the translation cost -- don't stall silently on a
// cold local model with nothing on screen explaining why.
async function _warmTranslationIfNeeded() {
  if (!state.campaignLanguage?.translate_input && !state.campaignLanguage?.translate_output) return;
  const div = addMessage("system", "Translation system initializing...");
  div.classList.add("cursor-blink");
  try {
    await post("/api/admin/ollama/warm", {});
  } catch { /* best-effort -- the first real translation call just pays the load cost instead */ }
  div.classList.remove("cursor-blink");
  div.textContent = "Translation system ready.";
  _addLanguageNotice();
}

// Said at the start of a game in another language, so players know what to expect (docs/LANGUAGES.md).
function _addLanguageNotice() {
  const out = state.campaignLanguage.output;
  const names = { es: "Spanish", fr: "French", de: "German", it: "Italian", pt: "Portuguese", ja: "Japanese",
                  zh: "Chinese", ko: "Korean", ru: "Russian" };
  const lines = ["Playing in another language: the game translates on your computer, so it can make mistakes and "
    + "replies take longer. Menus and buttons stay in English."];
  if (names[out]) {
    const voices = tts.voices.filter(v => v.lang_code === out || v.lang_code.startsWith(out + "-"));
    if (voices.length === 1) {
      lines.push(`There is only one ${names[out]} voice, so every character sounds like the narrator.`);
    } else if (voices.length > 1 && voices.length < 4) {
      lines.push(`There are only ${voices.length} ${names[out]} voices, so some characters will share one.`);
    }
  }
  addSystem(lines.join(" "));
}

async function createCampaign() {
  const name    = $("new-campaign-name").value.trim();
  const desc    = $("new-campaign-desc").value.trim();
  const setting = $("new-campaign-setting").value;
  const tone    = $("new-campaign-tone").value;
  if (!name) { alert("Campaign name is required"); return; }

  try {
    const campaign = await post("/api/campaigns/", {
      name, description: desc, setting, tone, ..._selectedCampaignLanguage(),
    });
    stopWaiting();
    state.campaign = campaign;
    setCurrencyLabels(campaign);
    await _loadCampaignLanguage();
    closeCampaignModal();
    updateBadge();
    $("chat-log").innerHTML = "";
    addSystem(`Campaign created: ${campaign.name}`);
    await openCharacterSelectModal();
  } catch (err) {
    alert(`Error: ${err.message}`);
  }
}

// ── Character select modal ────────────────────────────────────────────────────
async function openCharacterSelectModal() {
  const modal = $("character-modal");
  modal.classList.remove("hidden");
  await refreshCharacterList();
  await loadProtagonistSuggestion();
  // Keep "in use" status live while this screen is open -- another player
  // (or an LLM-driven session hitting the same claim API) can claim or
  // release a character at any moment. Polls a lightweight status-only
  // update (not a full innerHTML rebuild) so the screen doesn't flicker
  // every 3 seconds. Also re-checks the protagonist suggestion on the same
  // cadence (Phase 38) -- it needs to reappear live the moment whoever was
  // playing the protagonist stand-in disconnects (claim goes stale) or
  // releases, not just the next time this modal happens to be reopened.
  if (state.charPollTimer) clearInterval(state.charPollTimer);
  state.charPollTimer = setInterval(() => {
    refreshCharacterStatuses();
    loadProtagonistSuggestion();
  }, 3000);
}

// Story-mode "play as the detected protagonist" offer (PHASES.md Phase
// 12.4, revised Phase 38). Null for module-mode campaigns, ensemble/
// multi-POV stories with no detected protagonist, or while the role is
// genuinely in active use by someone right now. Two distinct shapes:
// mode "create" (nobody has ever embodied them -- pre-fill the character-
// creation form, same as before) or mode "claim" (the stand-in character
// already exists but its claim has expired/been released, so a different
// player can pick up that exact same character instead of creating a new
// one -- user's explicit requirement: only one ACTIVE Alden at a time,
// but the option returns the moment nobody is playing him).
async function loadProtagonistSuggestion() {
  const slot = $("protagonist-suggestion-slot");
  if (!state.campaign) { slot.innerHTML = ""; return; }
  const suggestion = await get(`/api/campaigns/${state.campaign.id}/protagonist-suggestion`).catch(() => null);
  // Skip the rebuild when nothing actually changed since the last poll
  // (same flicker concern refreshCharacterStatuses already optimizes for)
  // -- this fires every 3s while the modal is open.
  const prev = state.protagonistSuggestion;
  const unchanged = (!prev && !suggestion) ||
    (prev && suggestion && prev.mode === suggestion.mode &&
     prev.character_id === suggestion.character_id && prev.name === suggestion.name);
  state.protagonistSuggestion = suggestion;
  if (unchanged) return;

  slot.innerHTML = "";
  if (!suggestion) return;

  const isClaim = suggestion.mode === "claim";
  const levelNote = (!isClaim && suggestion.suggested_level > 1)
    ? ` — starts at level ${suggestion.suggested_level}, matching their reputation`
    : "";
  const box = document.createElement("div");
  box.style.cssText = "margin-top:10px;padding:10px;border:1px solid var(--accent-dim);border-radius:var(--radius);background:var(--bg-dark)";
  box.innerHTML = `
    <p style="font-size:12px;color:var(--text-muted);margin-bottom:6px">
      This story follows <b style="color:var(--accent)">${esc(suggestion.name)}</b> throughout —
      ${isClaim ? "nobody is currently playing them —" : ""}
      you can play as them instead of a new arrival${levelNote}.
    </p>
    <button class="btn btn-secondary" style="font-size:12px;padding:6px 12px"
      onclick="${isClaim ? "claimProtagonist()" : "playAsProtagonist()"}">
      Play as ${esc(suggestion.name)}
    </button>
  `;
  slot.appendChild(box);
}

// mode "claim" branch of the suggestion above: the protagonist stand-in
// character already exists (someone created it earlier) but isn't
// currently claimed by anyone -- join it the same way picking any other
// unclaimed character from the list does, rather than creating a
// duplicate new character.
async function claimProtagonist() {
  const s = state.protagonistSuggestion;
  if (!s || s.mode !== "claim") return;
  const char = await get(`/api/characters/${s.character_id}`).catch(() => null);
  if (!char) { alert("That character no longer exists."); return; }
  await selectCharacter(char);
}

// Pre-fills the existing create-character form from the protagonist NPC's
// extracted data rather than building a separate creation flow -- the
// player reviews/edits in the same form (can even rename away from the
// detected name; see createCharacter()) before confirming.
async function playAsProtagonist() {
  const s = state.protagonistSuggestion;
  if (!s) return;
  state.pendingProtagonist = s;

  closeCharacterModal();
  await openCreateCharacterModal();

  $("char-name-input").value = s.name;
  if (s.character_class && $("char-class-select") && [...$("char-class-select").options].some(o => o.value === s.character_class)) {
    $("char-class-select").value = s.character_class;
  }
  const raceSelect = $("char-race");
  const own = [...raceSelect.options].find(o => o.value.toLowerCase() === String(s.race || "").toLowerCase());
  if (own) raceSelect.value = own.value;     // no match: the form stays on its default

  // Ability scores reflecting the source material's own depiction of this
  // character's competence (tools/import_adventure.py's
  // generate_protagonist_attributes), pre-filled the same way
  // useStandardArray() fills these inputs -- falls through to whatever the
  // form already had (standard array / manual entry) when the campaign has
  // no suggestion at all, so this never regresses an older import.
  if (s.suggested_attributes) {
    const attrs = ["str", "dex", "con", "int", "wis", "cha"];
    attrs.forEach(a => {
      const el = $(`attr-${a}`);
      const value = s.suggested_attributes[`${a}_score`];
      if (el && value != null) el.value = value;
    });
  }
}

function closeCharacterModal() {
  $("character-modal").classList.add("hidden");
  if (state.charPollTimer) { clearInterval(state.charPollTimer); state.charPollTimer = null; }
}

function _buildCharacterCard(c) {
  const mine = c.claimed_by === state.clientId;
  const takenByOther = c.in_use && !mine;
  const card = document.createElement("div");
  card.dataset.charId = c.id;
  card.className = "campaign-card" + (takenByOther ? " taken" : "");
  card.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:6px">
      <h3 style="flex:1;min-width:0">${esc(c.name)}</h3>
      <button class="campaign-delete-btn" title="${takenByOther ? 'Cannot delete — currently in a game' : 'Delete character'}"
        ${takenByOther ? "disabled" : ""}
        onclick="event.stopPropagation();deleteCharacter(${c.id},this)">✕</button>
    </div>
    <p>${_isNonFantasy() && state.genre !== "childrens" ? "" : esc(c.race) + " "}${esc(c.character_class)} · Level ${c.level}</p>
    <span class="tag">HP ${c.hp}/${c.max_hp}</span>
    <span class="tag">AC ${c.armor_class}</span>
    <span class="status-tag-slot"></span>
  `;
  _updateCharacterCardStatus(card, c, mine, takenByOther);
  card.onclick = takenByOther
    ? () => alert(`${c.name} is currently being played by someone else.`)
    : () => selectCharacter(c);
  return card;
}

function _updateCharacterCardStatus(card, c, mine, takenByOther) {
  card.classList.toggle("taken", takenByOther);
  const btn = card.querySelector(".campaign-delete-btn");
  if (btn) {
    btn.disabled = takenByOther;
    btn.title = takenByOther ? "Cannot delete — currently in a game" : "Delete character";
  }
  const slot = card.querySelector(".status-tag-slot");
  if (slot) {
    slot.innerHTML = takenByOther
      ? `<span class="tag" style="color:var(--red)">In use</span>`
      : (mine ? `<span class="tag" style="color:var(--accent)">Yours</span>` : "");
  }
}

async function refreshCharacterList() {
  if (!state.campaign) return;
  const list = $("character-list");
  list.innerHTML = "";
  const chars = await get(`/api/characters/campaign/${state.campaign.id}`).catch(() => []);
  if (chars.length === 0) {
    list.innerHTML = "<p style='color:var(--text-muted)'>No characters yet. Create one below.</p>";
    return;
  }
  chars.forEach(c => list.appendChild(_buildCharacterCard(c)));
}

async function refreshCharacterStatuses() {
  // Lightweight poll used while the modal is open: updates only the
  // in-use/claimed status of existing cards in place, instead of
  // clearing and rebuilding the whole list (which caused visible flicker
  // every 3 seconds). Falls back to a full rebuild if the actual set of
  // characters changed (one created/deleted elsewhere).
  if (!state.campaign) return;
  const list = $("character-list");
  const chars = await get(`/api/characters/campaign/${state.campaign.id}`).catch(() => null);
  if (!chars) return;

  const existingCards = list.querySelectorAll("[data-char-id]");
  const existingIds = new Set([...existingCards].map(el => el.dataset.charId));
  const currentIds = new Set(chars.map(c => String(c.id)));
  const setChanged = existingIds.size !== currentIds.size
    || [...currentIds].some(id => !existingIds.has(id));
  if (setChanged) {
    await refreshCharacterList();
    return;
  }

  chars.forEach(c => {
    const card = list.querySelector(`[data-char-id="${c.id}"]`);
    if (!card) return;
    const mine = c.claimed_by === state.clientId;
    const takenByOther = c.in_use && !mine;
    _updateCharacterCardStatus(card, c, mine, takenByOther);
    card.onclick = takenByOther
      ? () => alert(`${c.name} is currently being played by someone else.`)
      : () => selectCharacter(c);
  });
}

async function deleteCharacter(id, btn) {
  if (!confirm("Delete this character? This cannot be undone.")) return;
  btn.disabled = true;
  try {
    await del(`/api/characters/${id}`);
    await refreshCharacterList();
  } catch (err) {
    alert(`Delete failed: ${err.message}`);
    btn.disabled = false;
  }
}

async function selectCharacter(char) {
  _showSetupStatus("Loading character…");
  try {
    await post(`/api/characters/${char.id}/claim`, { client_id: state.clientId });
  } catch (err) {
    alert(`Cannot select this character: ${err.message}`);
    _clearSetupStatus();
    await refreshCharacterList();
    return;
  }

  // Joining moves a character to the party's scene (app/world/party.py): take where they are now, not the list's copy.
  char = await get(`/api/characters/${char.id}`).catch(() => char);
  state.character = char;
  closeCharacterModal();
  renderCharacter(char);
  _applyProtagonistVoice(char.id);   // the narrator's voice matches the character's sex
  updateBadge();

  // Create or resume a session
  _showSetupStatus("Setting up your session…");
  const sessions = await get(`/api/sessions/campaign/${state.campaign.id}`).catch(() => []);
  const active = sessions.find(s => s.is_active);
  if (active) {
    state.session = active;
    addSystem(`Resuming Session ${active.session_number}`);
  } else {
    state.session = await post("/api/sessions/", { campaign_id: state.campaign.id });
    addSystem(`Started Session ${state.session.session_number}`);
  }
  updateBadge();

  await _warmTranslationIfNeeded();

  _showSetupStatus("Loading the world…");
  await loadCharacterData();
  await resumeActiveCombat();
  subscribeToPartyEvents();
  await loadPartyInRoom();
  await loadLocationLoot();
  await refreshChapterBadge();
  await refreshStoryProgress();
  await refreshObjectiveBadge();
  await refreshBookInfoBadge();

  // Keep the panels live — refresh every 5 s as a fallback behind SSE events
  // (chapter progress is shared, campaign-wide state, same as party/loot --
  // another player's move can advance it while this client sits idle)
  if (state.partyPollTimer) clearInterval(state.partyPollTimer);
  state.partyPollTimer = setInterval(
    () => {
      loadPartyInRoom(); loadLocationLoot(); syncSharedCombat();
      if (_currentTab === "npcs" && !state.streaming) loadNPCs();     // keep "Here" honest when people move without a turn
      refreshChapterBadge(); refreshStoryProgress(); refreshObjectiveBadge();
    }, 5000
  );

  // Clear our own status line here -- autoAction's streamDmResponse call
  // installs its own chat-log status (sending/waiting/processing, see
  // _statusLabel) immediately, so the handoff is seamless.
  _clearSetupStatus();
  await autoAction(`What is visible from ${_currentLocationName()}?`);
  $("action-input").focus();
}

// ── Character creation modal ──────────────────────────────────────────────────
// Race/class options are genre-aware (app/core/genre_catalog.py) -- keeps
// magic a fantasy-only feature end to end: a non-fantasy campaign never
// shows a caster class as an option in the first place, rather than
// letting one through and just having it silently do nothing at cast
// time. Static <option> markup in index.html is kept only as a fallback
// shown for the instant before this fetch resolves (or if it fails
// outright) -- it always gets replaced with the real, campaign-specific
// list below.
async function populateCharacterOptions() {
  if (!state.campaign) return;
  const opts = await get(`/api/campaigns/${state.campaign.id}/character-options`).catch(() => null);
  if (!opts) return;

  const raceSelect = $("char-race");
  const prevRace = raceSelect.value;
  raceSelect.innerHTML = opts.races.map(r => `<option>${esc(r)}</option>`).join("");
  // a story starts on its protagonist's race; otherwise what was chosen before stays
  if (opts.default_race && opts.races.includes(opts.default_race)) raceSelect.value = opts.default_race;
  else if (opts.races.includes(prevRace)) raceSelect.value = prevRace;

  // Each class entry is {value, label} (app/api/campaigns.py's
  // get_character_options) -- value is the real mechanical archetype
  // (what create_character validates and is_caster()/HIT_DICE/spell
  // slots key off), label is this campaign's own story-specific display
  // name for it when one was extracted, else just the archetype name.
  const classSelect = $("char-class-select");
  const prevClass = classSelect.value;
  classSelect.innerHTML = opts.classes
    .map(c => `<option value="${esc(c.value)}">${esc(c.label)}</option>`).join("");
  if (opts.classes.some(c => c.value === prevClass)) classSelect.value = prevClass;
  else if (opts.default_class && opts.classes.some(c => c.value === opts.default_class)) classSelect.value = opts.default_class;
}

async function openCreateCharacterModal() {
  $("create-char-modal").classList.remove("hidden");
  await populateCharacterOptions();
}
function closeCreateCharacterModal() {
  $("create-char-modal").classList.add("hidden");
  // Cleared here (not just after a successful submit) so backing out of
  // this form doesn't leak protagonist pre-fill data into a later,
  // unrelated "New Character" creation.
  state.pendingProtagonist = null;
}

async function rollStats() {
  try {
    const scores = await get("/api/characters/roll-stats");
    const attrs  = ["STR","DEX","CON","INT","WIS","CHA"];
    attrs.forEach(a => {
      const el = $(`attr-${a.toLowerCase()}`);
      if (el) el.value = scores[a];
    });
  } catch (err) { alert(`Error: ${err.message}`); }
}

function useStandardArray() {
  const arr   = [15, 14, 13, 12, 10, 8];
  const attrs = ["str","dex","con","int","wis","cha"];
  attrs.forEach((a, i) => {
    const el = $(`attr-${a}`);
    if (el) el.value = arr[i];
  });
}

// Re-entrancy guard, same pattern as moveCharacter's _moveInFlight -- the
// button stays clickable while the first request is still in flight, and
// a long local-model pause (see below) makes a second click likely.
let _createCharacterInFlight = false;

async function createCharacter() {
  if (!state.campaign) { alert("Select a campaign first"); return; }
  if (_createCharacterInFlight) return;
  const name  = $("char-name-input").value.trim();
  const race  = $("char-race").value;
  const classSelect = $("char-class-select");
  const cls   = classSelect.value;
  // The selected <option>'s own text is this campaign's story-specific
  // display name when one was extracted (populateCharacterOptions), or
  // just the archetype name again otherwise -- only actually submit it
  // as class_display_name when it differs from the mechanical value, so
  // an ordinary (non-story, or pre-this-feature) campaign stores nothing
  // extra.
  const classLabel = classSelect.options[classSelect.selectedIndex]?.textContent || cls;
  const classDisplayName = classLabel !== cls ? classLabel : null;
  const bg    = $("char-background").value;
  const align = $("char-alignment").value;

  if (!name) { alert("Character name is required"); return; }

  const attrs = {};
  ["str","dex","con","int","wis","cha"].forEach(a => {
    attrs[a.toUpperCase()] = parseInt($(`attr-${a}`).value || "10", 10);
  });

  // Story-mode protagonist stand-in (PHASES.md Phase 12.4): carry over the
  // NPC's personality/ideals/bonds/flaws. protagonist_source_name is always
  // set to the detected name (not just when renamed) -- the narrator's
  // redirect note already no-ops when it matches the current name
  // (app/agents/narrator.py checks source_name != character.name itself),
  // and this field is now also how get_protagonist-suggestion finds this
  // character again later (Phase 38) to re-offer the role once nobody is
  // playing them, which needs it set unconditionally, not only on rename.
  const pending = state.pendingProtagonist;
  const personality_traits = pending ? pending.personality_traits : "";
  const ideals              = pending ? pending.ideals : "";
  const bonds               = pending ? pending.bonds : "";
  const flaws               = pending ? pending.flaws : "";
  const protagonist_source_name = pending ? pending.name : null;
  const level                = pending ? (pending.suggested_level || 1) : 1;

  _createCharacterInFlight = true;
  const createBtn = document.querySelector("#create-char-modal .btn-primary");
  const backBtn   = document.querySelector("#create-char-modal .btn-secondary");
  if (createBtn) { createBtn.disabled = true; createBtn.textContent = "Creating…"; }
  if (backBtn) backBtn.disabled = true;
  // Posted now, before the create request even starts -- it's hidden
  // behind the still-open modal, but is already there (instead of a blank
  // screen) the instant the modal closes below.
  _showSetupStatus("Creating your character…");

  try {
    const char = await post("/api/characters/", {
      campaign_id: state.campaign.id,
      name, race, character_class: cls, class_display_name: classDisplayName,
      background: bg, alignment: align,
      personality_traits, ideals, bonds, flaws,
      protagonist_source_name,
      client_id: state.clientId,
      attributes: attrs,
      level,
    });
    if (pending) {
      await post(`/api/npcs/${pending.npc_id}/absorb-into-character`, { character_id: char.id })
        .catch(err => console.warn("Failed to remove protagonist NPC record:", err));
      state.pendingProtagonist = null;
    }
    closeCreateCharacterModal();
    await selectCharacter(char);
  } catch (err) {
    _clearSetupStatus();
    alert(`Error: ${err.message}`);
  } finally {
    _createCharacterInFlight = false;
    if (createBtn) { createBtn.disabled = false; createBtn.textContent = "Create Character"; }
    if (backBtn) backBtn.disabled = false;
  }
}

// ── Location / world navigation ──────────────────────────────────────────────
async function loadLocations() {
  if (!state.campaign) return;
  try {
    state.locations = await get(`/api/world/${state.campaign.id}/locations`).catch(() => []);
    renderLocationPanel();
  } catch { /* non-fatal */ }
}

// Display name for the character's current location, for the auto-fired
// "what's visible" prompt -- falls back to the raw location_id if
// state.locations hasn't loaded yet, rather than failing outright.
function _currentLocationName() {
  if (!state.character) return "here";
  const loc = state.locations?.find(l => l.location_id === state.character.current_location);
  return loc ? loc.name : state.character.current_location;
}

// Tracks which missing location_id we've already tried a one-shot refetch
// for, so a genuinely unknown id can't trigger a refetch loop.
let _lastLocationRefetchFor = null;

// Connection-key classification for exit-button labels (see
// renderLocationPanel). Anything not here is treated as a semantic key
// (a place-noun like "hatch"/"flat") and the button just shows the
// destination's name.
const _EXIT_FORWARD = new Set(["next", "onward", "forward", "ahead", "continue", "proceed", "on"]);
const _EXIT_BACK    = new Set(["previous", "back", "return", "prev"]);
const _EXIT_COMPASS = new Set([
  "north", "south", "east", "west",
  "northeast", "northwest", "southeast", "southwest",
  "up", "down", "in", "out", "inside", "outside",
  "enter", "exit", "left", "right", "upstairs", "downstairs",
]);

// A room's authored `on_arrival` text (a radio call, a sign), printed once the moment the player's room changes, however
// they got there (exit button, typed move, story teleport). The server returns it once per campaign.
let _arrivalCheckedFor = null;
async function _checkArrivalMessage(locationId) {
  if (!state.campaign || !locationId) return;
  try {
    const r = await get(`/api/world/${state.campaign.id}/arrival-message/${encodeURIComponent(locationId)}?character_id=${state.character.id}`);
    if (r && r.message) {
      // Shown as narration (the story's own text, not a grey system note) and read aloud when voice is on.
      const log = $("chat-log");
      const div = document.createElement("div");
      div.className = "msg msg-dm msg-arrival";   // the little radio icon is drawn by CSS, so it is never read aloud
      div.textContent = r.message;
      log.appendChild(div);
      log.scrollTop = log.scrollHeight;
      const reader = startAutoRead();   // null unless voice is on
      if (reader) { reader.setTarget(div, log); reader.drive(r.message); }
      else attachTtsControls(div, r.message, null);
    }
  } catch { /* a nicety: never block play */ }
}

// The manual Start Combat button, left out in a room where the server would refuse a fight anyway (`no_combat`).
function _showCombatStart() {
  const here = (state.locations || []).find(l => l.location_id === state.character?.current_location);
  $("combat-start-btn").style.display = here?.state?.no_combat ? "none" : "";
}

function renderLocationPanel() {
  if (state.character && state.character.current_location && state.character.current_location !== _arrivalCheckedFor) {
    _arrivalCheckedFor = state.character.current_location;
    _checkArrivalMessage(_arrivalCheckedFor);
  }
  const el = $("location-exits");
  if (!state.character || !state.locations.length) {
    el.innerHTML = "<span style='color:var(--text-muted);font-size:11px'>—</span>";
    renderMiniMap();
    return;
  }
  const currentId = state.character.current_location;
  const loc = state.locations.find(l => l.location_id === currentId);
  if (!loc) {
    if (_lastLocationRefetchFor !== currentId) {
      // Not in our cached location list -- likely a location created mid-session
      // (e.g. off-graph improvisation). Refresh the list once and re-render;
      // avoids the stale map that previously required a hard page reload.
      _lastLocationRefetchFor = currentId;
      el.innerHTML = "<span style='color:var(--text-muted);font-size:11px'>Loading…</span>";
      loadLocations();
      return;
    }
    el.innerHTML = "<span style='color:var(--text-muted);font-size:11px'>Unknown</span>";
    renderMiniMap();
    return;
  }
  _lastLocationRefetchFor = null;
  if (typeof combatState === "undefined" || !combatState.encounter) _showCombatStart();
  if (_stickyExit.room && _stickyExit.room !== currentId) clearStickyExit();   // moved on some other way
  // The room you are standing in has been visited, however you got here. state.locations is only reloaded now and
  // then, so mark it here too -- otherwise walking back out shows the room you just left as unexplored.
  loc.is_visited = true;
  el.innerHTML = "";
  const connections = loc.connections || {};
  // Story-mode spine links (`previous:`/`onward:`) are authored across every
  // scene, including the seams between chapters -- but you never *walk* a
  // chapter seam: the story moves you across it (a beat advancing, the
  // "Continue to the next scene" button, a chapter teleport). So a connection whose
  // target sits in a different chapter than the room you're standing in is
  // not a real exit: showing it as one lets the player walk back into a
  // scene that's over (onto the A320 from headquarters) or forward past a held
  // conversation into the next chapter (and straight into the chapter lock).
  const chapterOf = id => {
    const t = state.locations.find(l => l.location_id === id);
    return (t && t.state && t.state.chapter) || null;
  };
  const usesChapters = state.locations.some(l => l.state && l.state.chapter);
  const hereChapter = loc.state && loc.state.chapter;
  const crossesChapter = tid => usesChapters && hereChapter &&
    chapterOf(tid) && chapterOf(tid) !== hereChapter;
  let suppressedAny = false;
  const dirs = Object.keys(connections).filter(d => {
    const tid = connections[d];
    if (_sceneHeldTo && tid === _sceneHeldTo) { suppressedAny = true; return false; }
    if (crossesChapter(tid)) { suppressedAny = true; return false; }
    return true;
  });
  // When a scene is held and we hid its only ways out, the "Continue the
  // story" button is the sole way forward -- give it a brief pulse (not a
  // constant one).
  const soleWayForward = !!_sceneHeldTo && suppressedAny && dirs.length === 0;
  const cb = $("continue-story-btn");
  if (cb && soleWayForward && !cb.classList.contains("hidden")) {
    cb.classList.add("sole-exit");
  } else if (cb) {
    cb.classList.remove("sole-exit");
  }
  if (dirs.length === 0) {
    el.innerHTML = (suppressedAny && _sceneHeldTo)
      ? "<span style='color:var(--text-muted);font-size:11px'>Press <b>Continue to the next scene</b> to move on</span>"
      : "<span style='color:var(--text-muted);font-size:11px'>No exits</span>";
  } else {
    dirs.forEach(dir => {
      const btn = document.createElement("button");
      const targetId = connections[dir];
      const targetLoc = state.locations.find(l => l.location_id === targetId);
      // Rooms the party has been in are drawn in a quieter colour than ones not yet explored.
      const seen = !!(targetLoc && targetLoc.is_visited);
      btn.className = "exit-btn " + (seen ? "exit-visited" : "exit-new");
      const targetName = targetLoc ? targetLoc.name : targetId;
      // Tags every exit with its real destination name (regardless of
      // connection type) so highlightMentionedExit() can match it against
      // the narrator's response -- the narrator prompt now grounds
      // direction-giving in these exact names (app/llm/prompts.py
      // ACTUAL EXITS section), so a real answer like "head to Harrow Town"
      // can be pointed at with more than just prose.
      btn.dataset.destName = targetName;
      // Only real compass / spatial words read naturally as a bare
      // direction ("North", "Up"). Story-mode chain keys ("onward",
      // "previous", "back") and semantic keys ("hatch", "flat", "road")
      // are meaningless on a button -- and the hint says "Go to <the
      // location name>", so the button must show that same name or the
      // player can't tell which exit the hint means (confirmed live: hint
      // said "Go to The Crowded Dock" while the button just said
      // "Onward").
      if (_EXIT_FORWARD.has(dir)) {
        btn.textContent = `${targetName} →`;
        btn.title = `Go to ${targetName}`;
      } else if (_EXIT_BACK.has(dir)) {
        btn.textContent = `← ${targetName}`;
        btn.title = `Go to ${targetName}`;
      } else if (_EXIT_COMPASS.has(dir)) {
        btn.textContent = dir.charAt(0).toUpperCase() + dir.slice(1);
        btn.title = `Go ${dir} — ${targetName}`;
      } else {
        btn.textContent = targetName;
        btn.title = `Go to ${targetName}`;
      }
      btn.title += seen ? " (already visited)" : " (not explored yet)";
      btn.onclick = () => { clearStickyExit(); moveCharacter(dir); };
      if (_stickyExit.room === currentId && _stickyExit.names.has(targetName)) btn.classList.add("exit-btn-mentioned");
      el.appendChild(btn);
    });
  }
  renderMiniMap();
}

// The area map: rooms as pictures on a compass grid around you, north at the top. Rooms you have been in are solid, rooms you have only
// seen a way into are dashed; a star marks the way to the current objective; click a room to walk there.
const _MAP_CELL = { w: 42, h: 42, bw: 32, bh: 32 };

// The same exits the Exits panel offers: a held scene's room and the far side of a chapter seam are not ways to walk.
function _mapExits(room) {
  const usesChapters = state.locations.some(l => l.state && l.state.chapter);
  const here = room.state && room.state.chapter;
  return Object.entries(room.connections || {}).filter(([, id]) => {
    if (_sceneHeldTo && id === _sceneHeldTo) return false;
    const t = state.locations.find(l => l.location_id === id);
    return t && !(usesChapters && here && t.state && t.state.chapter && t.state.chapter !== here);
  });
}

// The first room to step into on the shortest way from `from` to `to`, or null.
function _mapFirstStep(from, to) {
  if (!to || from === to) return null;
  const seen = new Set([from]);
  let queue = [[from, null]];
  while (queue.length) {
    const next = [];
    for (const [id, first] of queue) {
      const room = state.locations.find(l => l.location_id === id);
      for (const [, n] of room ? _mapExits(room) : []) {
        if (seen.has(n)) continue;
        seen.add(n);
        if (n === to) return first || n;
        next.push([n, first || n]);
      }
    }
    queue = next;
  }
  return null;
}

// The exits to take, in order, to get from `from` to `to`, going only through rooms already visited.
function _mapRoute(from, to) {
  const seen = new Set([from]);
  let queue = [[from, []]];
  while (queue.length) {
    const next = [];
    for (const [id, steps] of queue) {
      const room = state.locations.find(l => l.location_id === id);
      for (const [dir, n] of room ? _mapExits(room) : []) {
        if (seen.has(n)) continue;
        seen.add(n);
        const route = [...steps, [dir, n]];
        if (n === to) return route;
        const t = state.locations.find(l => l.location_id === n);
        if (t && t.is_visited) next.push([n, route]);
      }
    }
    queue = next;
  }
  return null;
}

// Walk there one room at a time. A refused move, a fight or anything that puts you somewhere else ends the walk.
let _mapWalking = false;
let _mapStopWalk = false;
async function _walkTo(roomId) {
  if (_mapWalking || _moveInFlight) return;
  const route = _mapRoute(state.character.current_location, roomId);
  if (!route) return;
  _mapWalking = true;
  try {
    for (const [dir, expected] of route) {
      clearStickyExit();
      _mapStopWalk = false;
      await moveCharacter(dir);
      if (_mapStopWalk || state.character.current_location !== expected) break;
    }
  } finally {
    _mapWalking = false;
  }
}

// Where a room may be drawn relative to the one that leads to it, best first. Every choice for a compass exit stays on
// that side, so the map never shows north as south; a room that fits nowhere on its side is left off.
const _MAP_SPOTS = {
  north: [[0, -1], [0, -2], [-1, -2], [1, -2]], south: [[0, 1], [0, 2], [-1, 2], [1, 2]],
  east: [[1, 0], [2, 0], [2, -1], [2, 1]], west: [[-1, 0], [-2, 0], [-2, -1], [-2, 1]],
  northeast: [[1, -1], [2, -2], [1, -2], [2, -1]], northwest: [[-1, -1], [-2, -2], [-1, -2], [-2, -1]],
  southeast: [[1, 1], [2, 2], [1, 2], [2, 1]], southwest: [[-1, 1], [-2, 2], [-1, 2], [-2, 1]],
  up: [[1, -1], [-1, -1], [2, -2], [-2, -2]], down: [[-1, 1], [1, 1], [-2, 2], [2, 2]],
};
// exits that are not compass words but still have a side
const _MAP_SAME_AS = { onward: "north", forward: "north", in: "north", inside: "north",
                       previous: "south", back: "south", out: "south", outside: "south", aft: "south", fore: "north" };
const _MAP_ANYWHERE = [[1, 0], [-1, 0], [0, -1], [0, 1], [1, -1], [-1, -1], [1, 1], [-1, 1], [2, 0], [-2, 0]];

// Put rooms on the grid, walking outwards from the current one: visited rooms lead further, unexplored ones do not.
function _mapLayout(current) {
  const cells = new Map([[current.location_id, [0, 0]]]);
  const taken = new Set(["0,0"]);
  const fits = (x, y) => Math.abs(x) <= 2 && Math.abs(y) <= 2 && !taken.has(`${x},${y}`);
  let queue = [current];
  while (queue.length) {
    const next = [];
    for (const room of queue) {
      const [x, y] = cells.get(room.location_id);
      for (const [dir, id] of _mapExits(room)) {
        if (cells.has(id)) continue;
        const key = dir.toLowerCase();
        const spot = (_MAP_SPOTS[_MAP_SAME_AS[key] || key] || _MAP_ANYWHERE)
          .map(([a, b]) => [x + a, y + b]).find(([a, b]) => fits(a, b));
        if (!spot) continue;
        cells.set(id, spot);
        taken.add(`${spot[0]},${spot[1]}`);
        const t = state.locations.find(l => l.location_id === id);
        if (t && t.is_visited) next.push(t);
      }
    }
    queue = next;
  }
  return cells;
}

// A picture for each kind of place, chosen by words in its name: line drawings on a 24 x 24 grid. The first match
// wins, so the more telling words come first; anything unrecognised is a doorway.
const _MAP_ICONS = [
  [/stair|ladder|steps\b/, "M3 20h5v-4h4v-4h4V8h5"],
  [/bed|sleeping|nursery/, "M3 19V6M3 15h18v4M3 11h5v4M10 15v-4h8a3 3 0 0 1 3 3v1"],
  [/kitchen/, "M5 10h14v7a3 3 0 0 1-3 3H8a3 3 0 0 1-3-3zM3 10h18M9 6c0-2 2-1 2-3M14 6c0-2 2-1 2-3"],
  [/pantry|storeroom|storehouse|\bstore\b|hold\b|powder|cellar/, "M7 3h10c2 5 2 13 0 18H7C5 16 5 8 7 3zM6 8h12M6 16h12"],
  [/library|archive|study/, "M4 4h4v16H4zM8 4h4v16H8zM13 5l4-1 4 15-4 1z"],
  [/banquet|supper|dining/, "M7 3v7a2 2 0 0 0 4 0V3M9 3v18M17 21V3c-3 2-3 7-3 10h3"],
  [/throne/, "M3 18h18M4 15L3 6l5 4 4-6 4 6 5-4-1 9z"],
  [/vault|tomb|crypt|grave/, "M6 21V9a6 6 0 0 1 12 0v12M4 21h16M12 7v6M9 9h6"],
  [/chapel|church|temple|shrine/, "M12 2v5M10 4h4M5 21V12l7-5 7 5v9zM10 21v-4a2 2 0 0 1 4 0v4"],
  [/tavern|\binn\b|hotel|\bbar\b/, "M5 8h11v12H5zM16 11h3v5h-3M8 11v6M12 11v6M5 8c0-4 4-4 5-2 2-3 6-1 6 2"],
  [/\bdoors?\b/, "M7 21V4h10v17M4 21h16M14 12v2"],
  [/cave|tunnel|\bmine\b|passage|burrow|under the mountain/, "M2 20C3 10 7 5 12 5s9 5 10 15zM8 20c0-5 2-8 4-8s4 3 4 8"],
  [/sloop|\bship\b|\bdeck\b|bows|boat|service port/, "M3 15h18l-3 5H6zM12 15V3M12 4l7 9h-7M12 6l-6 7h6"],
  [/\btent\b|camp/, "M12 4L3 20h18zM12 11l-4 9M12 11l4 9"],
  [/\bgate\b/, "M4 21V7M20 21V7M4 9c5-6 11-6 16 0M8 21v-10M12 21v-12M16 21v-10"],
  [/castle|palace|fortress/, "M4 21V7h3v3h3V7h4v3h3V7h3v14zM10 21v-4a2 2 0 0 1 4 0v4"],
  [/tower|spire/, "M8 21V8h8v13M7 8V4h3v2h4V4h3v4zM12 12v3"],
  [/river|water|stream|inlet|anchorage|shoal|\bford\b|gulf|ditch|lake|\bsea\b|\bisland\b|weir/, "M2 8c3-3 5 3 8 0s5 3 8 0l4 0M2 13c3-3 5 3 8 0s5 3 8 0l4 0M2 18c3-3 5 3 8 0s5 3 8 0l4 0"],
  [/\bwoods?\b|forest|\btrees?\b/, "M8 3l-5 8h3l-4 6h12l-4-6h3zM8 17v4M18 8l-4 6h2l-3 4h9l-3-4h2zM18 18v3"],
  [/\broad\b|\blane\b|\bpath\b|highway/, "M8 3L4 21M16 3l4 18M12 4v3M12 11v3M12 18v3"],
  [/garden|field|meadow|lawn|clearing|\byard\b|plain|country|picnic/, "M12 21v-9M12 12a4 4 0 1 1 0-8 4 4 0 0 1 0 8zM12 17c-3 0-5-1-6-4 3 0 5 1 6 4zM12 18c3 0 5-1 6-4-3 0-5 1-6 4z"],
  [/mountain|rock|\bhill\b|plateau|\bpass\b|overhang|precipice|rising ground|gorge|canyon|ravine|valley/, "M2 20L9 6l4 8 3-5 6 11zM7 10l2 2 2-2"],
  [/courtyard|\bcourt\b|forecourt/, "M3 21V9h4v12M17 21V9h4v12M7 21h10M12 6v15"],
  [/dungeon|prison|\bcell\b|\bjail\b|holding/, "M4 3h16v18H4zM8 3v18M12 3v18M16 3v18M4 12h16"],
  [/\broof|balcony|terrace/, "M2 12l10-7 10 7M5 12v8M19 12v8M3 16h18M8 16v4M12 16v4M16 16v4"],
  [/\bruin|deserted|\bdead city/, "M3 21h18M5 21V6l3 2 2-3v16M14 21v-9l3-2 2 3v8"],
  [/plaza|\bcity\b|street|avenue|market|bazaar|turnpike|district|edifice|building/, "M3 21V10h6v11M9 21V4h7v17M16 21v-8h5v8M2 21h20M12 8h1M12 12h1M12 16h1"],
  [/\bsky\b|balloon|\bair\b|flight|\bplane\b|liner|airport/, "M7 18a4 4 0 0 1 0-8 6 6 0 0 1 11 1 3.5 3.5 0 0 1 0 7z"],
  [/office|headquarters|security|duty desk|interview|conference|briefing/, "M3 10h18M5 10v10M19 10v10M13 10v6h6M8 10V7h6v3M9 7V4h4v3"],
  [/\bshop\b|trading|merchant/, "M4 10v11h16V10M3 10l2-6h14l2 6zM9 21v-6h6v6"],
  [/house|cottage|cabin|\bhome\b|\bend\b|village|parlour|annex|farm|\bloft\b/, "M3 11l9-7 9 7M5 10v10h14V10M10 20v-6h4v6"],
  [/\bhall\b|chamber|gallery|cradle/, "M3 8l9-5 9 5zM5 10v8M10 10v8M14 10v8M19 10v8M3 21h18"],
];
const _MAP_DOORWAY = "M7 21V4h10v17M4 21h16M14 12v2";

// Science fiction has its own set, tried before the ordinary one: ships, stations and other worlds.
const _MAP_ICONS_SCIFI = [
  // net or simulated space
  [/cyberspace|construct\b|matrix|simulation|virtual/, "M12 2l9 5v10l-9 5-9-5V7zM3 7l9 5 9-5M12 12v10"],
  // out on the surface in a suit: a helmet
  [/outside|away from|\beva\b|spacewalk/, "M12 3a8 8 0 0 1 8 8v6l-2 2H6l-2-2v-6a8 8 0 0 1 8-8zM7.500 11a4.500 3.500 0 0 0 9 0 4.500 3.500 0 0 0-9 0zM6 22h12"],
  [/airlock|hatch|\block\b/, "M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20zM12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8zM12 2v6M12 16v6M2 12h6M16 12h6"],
  [/corridor|passage|tunnel|\btube\b|gangway|concourse/, "M2 3l7 6h6l7-6M2 21l7-6h6l7 6M9 9v6M15 9v6"],
  [/elevator|\blift\b|\bshaft\b/, "M5 3h14v18H5zM12 3v18M8 10l1-2 1 2M14 14l1 2 1-2"],
  // bridge, cockpit, operations: a ship's wheel of screens
  [/bridge\b|cockpit|\bops\b|operations|navigation|control|\bpod\b/, "M3 4h18v10H3zM3 14l-1 6h20l-1-6M7 11l3-3 3 2 4-4M8 17h8"],
  [/engine|reactor|foundry|power|thermal|fission|\bcore/, "M12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6zM12 2v3M12 19v3M2 12h3M19 12h3M5 5l2 2M17 17l2 2M19 5l-2 2M7 17l-2 2M12 5a7 7 0 1 0 0 14 7 7 0 0 0 0-14z"],
  [/mech\b|machine|maintenance|workshop|repair/, "M14 7a4 4 0 0 1 6-4l-3 3 1 3 3 1 3-3a4 4 0 0 1-6 5L9 21l-3-3 9-9z"],
  [/med|sick ?bay|infirmary|clinic/, "M9 3h6v6h6v6h-6v6H9v-6H3V9h6z"],
  [/laz|comm?s?\b|relay|antenna|radio|signal/, "M4 9a11 11 0 0 0 11 11zM10 14l5-5M15 5a4 4 0 0 1 4 4M15 2a7 7 0 0 1 7 7M7 22h8"],
  [/server|data|console|computer|silicon|software/, "M5 3h14v6H5zM5 9h14v6H5zM5 15h14v6H5zM8 6h1M8 12h1M8 18h1"],
  [/cargo|supply|warehouse|storage|storeroom|\bhold\b/, "M3 13h8v8H3zM13 13h8v8h-8zM8 3h8v8H8zM7 13v3M17 13v3M12 3v3"],
  [/dock|hangar|spaceport|landing|launch|\bport\b|shuttle|receiving/, "M12 2c4 3 5 8 3 14H9C7 10 8 5 12 2zM9 12l-4 6h4M15 12l4 6h-4M12 8v1M10 19v3M14 19v3"],
  [/galley|mess\b|kitchen|sushi|coffee|restaurant|cafe/, "M5 10h11v5a5 5 0 0 1-5 5h-1a5 5 0 0 1-5-5zM16 11h2a2.500 2.500 0 0 1 0 5h-2M8 3v4M12 3v4"],
  [/quarters|cabin|bunk|coffin|crew|suite|room\b.*hotel|flophouse|apartment/, "M3 19V6M3 15h18v4M3 11h5v4M10 15v-4h8a3 3 0 0 1 3 3v1"],
  [/vault|strongroom|sealed/, "M6 11h12v10H6zM8 11V8a4 4 0 0 1 8 0v3M12 15v3"],
  [/\bhall\b|chamber|gallery|cradle|compartment|lobby|lounge/, "M2 21V10l5-6h10l5 6v11M2 21h20M7 21v-8h10v8M12 4v4"],
  [/habitat|dome|bunker|annex|\bbase\b|colony|enclosure|incubator/, "M3 19a9 9 0 0 1 18 0zM2 19h20M12 10v9M6 13h12M10 19v-3h4v3"],
  [/moon|lunar|surface|plateau|crater|regolith|\bflats\b|basin|barren|desert|martian (territory|hills|valley)|\bfield\b|\bground\b|\bhills?\b|scrub/, "M2 17c4-3 16-3 20 0M2 21h20M6 18a2 1 0 1 0 4 0 2 1 0 0 0-4 0M14 19a2 1 0 1 0 4 0 2 1 0 0 0-4 0M16 4a3.500 3.500 0 1 0 0 7 3.500 3.500 0 0 0 0-7zM4 5h1M9 9h1M8 3h1"],
  [/station|ring\b|orbit/, "M12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6zM12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM12 3v6M12 15v6M3 12h6M15 12h6"],
  [/\bship\b|\bdeck\b/, "M12 2l4 9 5 8-6-2-3 4-3-4-6 2 5-8zM12 8v5"],
];
// anywhere unrecognised aboard: a pressure hatch, not a house door
const _MAP_HATCH = "M8 3h8l3 3v12l-3 3H8l-3-3V6zM9 8h6v8H9zM12 12h1";

// "Ship, Room" names are read by the room first, so that every room aboard does not get the ship's picture.
function _mapIcon(name, genre) {
  const n = String(name).toLowerCase().replace(/_/g, " ");
  const room = n.slice(n.lastIndexOf(",") + 1).trim();
  const scifi = genre === "sci-fi";
  if (scifi && _MAP_ICONS_SCIFI[0][0].test(n)) return _MAP_ICONS_SCIFI[0][1];   // all of cyberspace looks alike
  const sets = scifi ? [_MAP_ICONS_SCIFI, _MAP_ICONS] : [_MAP_ICONS];
  for (const text of [room, n]) {
    for (const set of sets) {
      const hit = set.find(([words]) => words.test(text));
      if (hit) return hit[1];
    }
  }
  return scifi ? _MAP_HATCH : _MAP_DOORWAY;
}

function renderMiniMap() {
  const svg = $("minimap-svg");
  if (!svg) return;
  const current = state.character && state.locations.find(l => l.location_id === state.character.current_location);
  if (!current) {
    svg.innerHTML = "";
    svg.setAttribute("height", "0");
    return;
  }
  const esc_ = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const { w, h, bw, bh } = _MAP_CELL;
  const cells = _mapLayout(current);
  const pos = id => [cells.get(id)[0] * w, cells.get(id)[1] * h];
  const goal = _currentObjective && _currentObjective.map_target;
  const towards = _mapFirstStep(current.location_id, goal);
  const exitTo = new Map(_mapExits(current).map(([dir, id]) => [id, dir]));

  let lines = "", boxes = "";
  const drawn = new Set();
  for (const id of cells.keys()) {
    const room = state.locations.find(l => l.location_id === id);
    for (const [, other] of room.is_visited ? _mapExits(room) : []) {
      const key = [id, other].sort().join("|");
      if (!cells.has(other) || drawn.has(key)) continue;
      drawn.add(key);
      const [x1, y1] = pos(id), [x2, y2] = pos(other);
      const onPath = towards && ((id === current.location_id && other === towards) || (other === current.location_id && id === towards));
      lines += `<line class="map-path${onPath ? " map-path-goal" : ""}" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"/>`;
    }
  }
  for (const id of cells.keys()) {
    const room = state.locations.find(l => l.location_id === id);
    const [x, y] = pos(id);
    const here = id === current.location_id;
    const dir = exitTo.get(id);
    const route = here || dir ? null : _mapRoute(current.location_id, id);
    const cls = ["minimap-dest", here ? "map-here" : room.is_visited ? "map-seen" : "map-new",
                 dir || route ? "map-walk" : "", id === goal ? "map-goal" : ""].join(" ");
    const tip = here ? "You are here." : dir ? "Click to go there."
      : route ? `Click to walk there (${route.length} rooms).` : "";
    // the name is the picture's text alternative: in the tooltip on hover, and read by a screen reader
    boxes += `<g class="${cls}" data-name="${esc_(room.name)}" data-desc="${esc_(tip)}" aria-label="${esc_(room.name + ". " + tip)}"` +
      (dir || route ? ` data-room="${esc_(id)}" role="button" tabindex="0">` : ` role="img">`) +
      (here ? `<rect class="map-pulse" x="${x - bw / 2 - 3}" y="${y - bh / 2 - 3}" width="${bw + 6}" height="${bh + 6}" rx="11"/>` : "") +
      `<rect class="map-room" x="${x - bw / 2}" y="${y - bh / 2}" width="${bw}" height="${bh}" rx="8"/>` +
      `<path class="map-icon" transform="translate(${x - 11} ${y - 11}) scale(0.92)" d="${_mapIcon(room.name, state.genre)}"/>` +
      (id === goal || id === towards ? `<text class="map-star" x="${x + bw / 2 - 2}" y="${y - bh / 2 + 4}" text-anchor="middle">★</text>` : "") +
      (dir === "up" || dir === "down" ? `<text class="map-floor" x="${x - bw / 2 + 5}" y="${y - bh / 2 + 3}">${dir === "up" ? "▲" : "▼"}</text>` : "") +
      `</g>`;
  }

  const xs = [...cells.values()].map(c => c[0] * w), ys = [...cells.values()].map(c => c[1] * h);
  // at least four cells wide, so the pictures stay large; wider only when the area needs it
  const width = Math.max(4 * w, Math.max(...xs) - Math.min(...xs) + bw + 12);
  const midX = (Math.min(...xs) + Math.max(...xs)) / 2;
  const top = Math.min(...ys) - bh / 2 - 16, height = Math.max(...ys) + bh / 2 + 8 - top;
  const north = `<text class="map-north" x="${midX + width / 2 - 4}" y="${top + 10}" text-anchor="end">N ▲</text>`;
  svg.setAttribute("viewBox", `${midX - width / 2} ${top} ${width} ${height}`);
  svg.setAttribute("width", "100%");
  svg.removeAttribute("height");
  svg.style.aspectRatio = `${width} / ${height}`;
  svg.innerHTML = lines + boxes + north;
  initMiniMapTooltip(svg);
}

// Delegated hover listeners survive re-renders (innerHTML swaps) since
// they're bound once to the svg element itself, not the nodes inside it.
let minimapTooltipBound = false;
function initMiniMapTooltip(svg) {
  if (minimapTooltipBound) return;
  minimapTooltipBound = true;
  const tip = $("minimap-tooltip");
  if (!tip) return;

  function showTip(g, evt) {
    const name = g.dataset.name;
    const desc = g.dataset.desc;
    tip.innerHTML = `<span class="mt-name">${esc(name)}</span>` +
      (desc ? `<span class="mt-desc">${esc(desc)}</span>` : "");
    tip.classList.add("visible");
    positionTip(evt);
  }

  function positionTip(evt) {
    const pad = 14;
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    const rect = tip.getBoundingClientRect();
    if (x + rect.width > window.innerWidth) x = evt.clientX - rect.width - pad;
    if (y + rect.height > window.innerHeight) y = evt.clientY - rect.height - pad;
    tip.style.left = `${Math.max(4, x)}px`;
    tip.style.top = `${Math.max(4, y)}px`;
  }

  svg.addEventListener("click", (evt) => {
    const g = evt.target.closest(".minimap-dest");
    if (g && g.dataset.room) {
      tip.classList.remove("visible");
      _walkTo(g.dataset.room);
    }
  });
  svg.addEventListener("keydown", (evt) => {
    const g = evt.target.closest(".minimap-dest");
    if (g && g.dataset.room && (evt.key === "Enter" || evt.key === " ")) { evt.preventDefault(); _walkTo(g.dataset.room); }
  });
  svg.addEventListener("mouseover", (evt) => {
    const g = evt.target.closest(".minimap-dest");
    if (g) showTip(g, evt);
  });
  svg.addEventListener("mousemove", (evt) => {
    const g = evt.target.closest(".minimap-dest");
    if (g) positionTip(evt);
  });
  svg.addEventListener("mouseout", (evt) => {
    const g = evt.target.closest(".minimap-dest");
    if (g && !g.contains(evt.relatedTarget)) tip.classList.remove("visible");
  });
}

// Confirmed real: a fast double-click on an exit button (the old
// buttons stay live for the whole in-flight request -- renderLocationPanel
// only replaces them once the response lands) could fire two concurrent
// /move requests. Both landed inside arrival_context_quotes's own
// read-then-write window (it marks a room "shown" only after picking a
// quote), so both independently picked -- and both rendered -- the exact
// same arrival quote. Same re-entrancy-guard pattern as
// sendCombatAction's own combatState.streaming flag.
let _moveInFlight = false;

async function moveCharacter(direction) {
  if (!state.campaign || !state.character || _moveInFlight) return;
  _moveInFlight = true;
  try {
    const newLoc = await post(`/api/world/${state.campaign.id}/move`, {
      character_id: state.character.id,
      direction,
    });
    state.character.current_location = newLoc.location_id;
    $("char-location").textContent = newLoc.name;
    renderLocationPanel();
    addSystem(`You move ${direction} → ${newLoc.name}`);
    addArrivalEpigraph(newLoc.context_quotes);
    if (newLoc.transit_note) {
      // Set only when this connection replaced a chain of one or more
      // eliminated vehicle scenes / pruned sparse locations (see
      // app/campaign_loader/loader.py's _collapse_locations) -- a plain
      // direction move is otherwise unnarrated, but a collapsed connection
      // can represent real, sometimes substantial, travel that would
      // otherwise vanish with no acknowledgment at all.
      addSystem(newLoc.transit_note);
    }
    showStoryNotices(newLoc.notices);   // arriving completed a story step
    await loadPartyInRoom();
    await refreshChapterBadge();
    await refreshStoryProgress();
    await refreshObjectiveBadge();
    // Quests/NPCs/Memory all went stale after a move -- quests can advance
    // just by arriving (a location-triggered stage), the NPC roster's "HERE"
    // badges are keyed off current_location (updated above), and the Memory
    // panel is itself location-filtered (loadMemories's own location_id
    // query param) -- so of the three, Memory was the most visibly wrong:
    // it kept showing the OLD room's memories until the player switched
    // tabs away and back. Same tab-conditional pattern loadCharacterData
    // already uses, so a panel not currently open still refreshes lazily
    // next time it's opened rather than paying for an unseen fetch now.
    await refreshQuests();
    if (_currentTab === "npcs") loadNPCs();
    if (_currentTab === "memories") loadMemories();
    if (newLoc.pending_encounter) {
      _mapStopWalk = true;
      // A staged on-enter encounter is mandatory -- the player cannot
      // safely stay ignorant of it the way they can an ordinary room (the
      // very next move attempt would already refuse to let them leave), so
      // unlike a ordinary silent arrival this can't wait for them to
      // remember to click Look Around. Runs the exact same pipeline that
      // button uses (narration + Begin Encounter offer), just automatically.
      await requestLookAgain({ auto: true });
    } else if (!newLoc.described) {
      // Arriving no longer fires an automatic "What is visible from X?" turn.
      // That spent an LLM call describing a room the player might be walking
      // straight through, and repeated itself verbatim every time they passed
      // back through. They ask instead -- and until they do, the action box is
      // locked, so their first input cannot be a question about a room they
      // have not been shown.
      setAwaitingLook(true);
    } else {
      setAwaitingLook(false);   // already described this game: nothing to nudge, and nothing is repeated
    }
  } catch (err) {
    addSystem(`Cannot move ${direction}: ${err.message}`);
  } finally {
    _moveInFlight = false;
  }
}

// ── Campaign templates ────────────────────────────────────────────────────────
const NO_TRADING_POST_NOTE = "This story begins in its own first scene: it has no trading post.";

// A story with `trading_post: false` ignores the checkbox, so show that. The tick is left as the person set it.
function greyTradingPost(grey) {
  const box = $("new-campaign-trading-post");
  if (!box) return;
  box.disabled = grey;
  box.closest("label").style.opacity = grey ? "0.4" : "";
  $("trading-post-note").textContent = grey ? NO_TRADING_POST_NOTE : "";
}

async function loadTemplateList() {
  const el = $("template-list");
  try {
    const templates = await get("/api/campaigns/templates").catch(() => []);
    el.innerHTML = "";
    templates.forEach(t => {
      const wrap = document.createElement("div");
      wrap.style.cssText = "display:flex;align-items:stretch;gap:2px";
      const btn = document.createElement("button");
      btn.className = "btn btn-import";
      btn.style.cssText = "font-size:12px;padding:5px 14px";
      btn.textContent = t.name;
      btn.onclick = () => loadTemplate(t.template_name, btn);
      if (t.trading_post === false) {
        // one click starts a story, so the checkbox is greyed while this button is pointed at or focused
        btn.title = NO_TRADING_POST_NOTE;
        btn.onmouseenter = btn.onfocus = () => greyTradingPost(true);
        btn.onmouseleave = btn.onblur = () => greyTradingPost(false);
      }
      const doctorBtn = document.createElement("button");
      doctorBtn.className = "campaign-restart-btn";
      doctorBtn.title = `Review ${t.name} with the import model -- describe problems, it proposes fixes`;
      doctorBtn.textContent = "🩺";
      doctorBtn.onclick = () => openReviewModal(t.template_name, t.name);
      const editBtn = document.createElement("button");
      editBtn.className = "campaign-restart-btn";
      editBtn.title = `Edit ${t.name}'s raw YAML`;
      editBtn.textContent = "✎";
      editBtn.onclick = () => openTemplateEditor(t.template_name);
      const deleteBtn = document.createElement("button");
      deleteBtn.className = "campaign-restart-btn";
      deleteBtn.title = `Delete ${t.name}`;
      deleteBtn.textContent = "🗑";
      deleteBtn.onclick = () => deleteTemplate(t.template_name, t.name);
      wrap.appendChild(btn);
      wrap.appendChild(doctorBtn);
      wrap.appendChild(editBtn);
      wrap.appendChild(deleteBtn);
      el.appendChild(wrap);
    });
    const newBtn = document.createElement("button");
    newBtn.className = "btn btn-secondary";
    newBtn.style.cssText = "font-size:12px;padding:5px 14px";
    newBtn.textContent = "+ New Template";
    newBtn.onclick = () => createNewTemplate();
    el.appendChild(newBtn);
    if (!templates.length) {
      const note = document.createElement("span");
      note.style.cssText = "color:var(--text-muted);font-size:12px";
      note.textContent = "No templates found.";
      el.insertBefore(note, newBtn);
    }
  } catch {
    el.innerHTML = "<span style='color:var(--text-muted);font-size:12px'>Failed to load templates</span>";
  }
}

async function deleteTemplate(templateName, displayName) {
  if (!confirm(`Permanently delete the "${displayName}" template?\n\nThis removes it from disk -- including any chunk extracts -- AND deletes every campaign currently running from it (characters, world state, history, all gone too). This cannot be undone.`)) {
    return;
  }
  try {
    await del(`/api/campaigns/templates/${templateName}`);
    await loadTemplateList();
  } catch (err) {
    alert(`Failed to delete template: ${err.message}`);
  }
}

async function loadTemplate(templateName, btn) {
  if (btn) { btn.disabled = true; btn.textContent = "Loading…"; }
  try {
    let forceNew = false;
    try {
      const existing = await get(`/api/campaigns/load-template/${templateName}/existing`);
      if (existing.exists) {
        const resume = confirm(
          `A "${existing.campaign.name}" campaign is already in progress.\n\n` +
          `Click OK to jump back into it, or Cancel to start a brand-new one.`
        );
        forceNew = !resume;
      }
    } catch { /* if the check fails, fall through to existing reuse behavior */ }

    const eliminateVehicles = $("new-campaign-eliminate-vehicles").checked;
    const pruneSparseLocations = $("new-campaign-prune-sparse-locations").checked;
    if (eliminateVehicles) {
      // Preview first (app/api/campaigns.py's analyze-vehicles) -- a
      // vehicle location with real content (an NPC, an encounter, a
      // quest reference) needs the player's own keep/remove call, not a
      // silent decision made for them. Locations with nothing to lose
      // are auto-collapsed either way, with no review needed.
      const plan = await get(`/api/campaigns/load-template/${templateName}/analyze-vehicles`);
      if (plan.needs_decision && plan.needs_decision.length) {
        state.pendingVehicleReview = { templateName, btn, forceNew, pruneSparseLocations, needsDecision: plan.needs_decision };
        _renderVehicleReviewModal(plan.needs_decision);
        return; // loadTemplate resumes from confirmVehicleReviewAndLoad()
      }
    }

    await _finishLoadTemplate(templateName, btn, forceNew, eliminateVehicles, {}, pruneSparseLocations);
  } catch (err) {
    alert(`Failed to load template: ${err.message}`);
    if (btn) { btn.disabled = false; btn.textContent = templateName; }
  }
}

async function _finishLoadTemplate(templateName, btn, forceNew, eliminateVehicles, vehicleDecisions, pruneSparseLocations) {
  const campaign = await post(
    `/api/campaigns/load-template/${templateName}`,
    {
      ..._selectedCampaignLanguage(), force_new: forceNew,
      eliminate_vehicle_scenes: eliminateVehicles, vehicle_decisions: vehicleDecisions,
      prune_sparse_locations: !!pruneSparseLocations,
      trading_post: !($("new-campaign-trading-post") && !$("new-campaign-trading-post").checked),
      improvisation: _improvisationLevel() > 0,
      improvisation_level: _improvisationLevel(),
    },
  );
  stopWaiting();
  state.campaign = campaign;
  setCurrencyLabels(campaign);
  await _loadCampaignLanguage();
  closeCampaignModal();
  updateBadge();
  $("chat-log").innerHTML = "";
  addSystem(`Campaign loaded: ${campaign.name}`);
  await openCharacterSelectModal();
}

// ── Vehicle scene review ────────────────────────────────────────────────────
function _renderVehicleReviewModal(entries) {
  const list = $("vehicle-review-list");
  list.innerHTML = "";
  entries.forEach(e => {
    const bits = [];
    if (e.npc_count) bits.push(`${e.npc_count} NPC${e.npc_count === 1 ? "" : "s"}`);
    if (e.encounter_count) bits.push(`${e.encounter_count} encounter${e.encounter_count === 1 ? "" : "s"}`);
    if (e.has_secrets_or_features) bits.push("secrets/features");
    if (e.referenced_by_quest) bits.push("a quest requires reaching it");
    if (e.is_chapter_start) bits.push("a chapter starts here");
    const row = document.createElement("div");
    row.style.cssText = "display:flex;justify-content:space-between;align-items:center;gap:10px;padding:8px;background:var(--bg-medium);border-radius:4px";
    row.innerHTML = `
      <div>
        <div style="font-weight:600">${esc(e.name)}</div>
        <div style="color:var(--text-muted);font-size:11px">${esc(bits.join(", "))}</div>
      </div>
      <select data-loc-id="${esc(e.id)}" style="background:var(--bg-input);color:var(--text-primary);border:1px solid var(--border);border-radius:4px;padding:4px 8px;font-size:12px">
        <option value="keep" selected>Keep as a real location</option>
        <option value="remove">Remove entirely</option>
      </select>
    `;
    list.appendChild(row);
  });
  $("vehicle-review-modal").classList.remove("hidden");
}

function closeVehicleReviewModal() {
  $("vehicle-review-modal").classList.add("hidden");
  const pending = state.pendingVehicleReview;
  state.pendingVehicleReview = null;
  if (pending && pending.btn) {
    pending.btn.disabled = false;
    pending.btn.textContent = pending.templateName;
  }
}

async function confirmVehicleReviewAndLoad() {
  const pending = state.pendingVehicleReview;
  if (!pending) return;
  const decisions = {};
  $("vehicle-review-list").querySelectorAll("select[data-loc-id]").forEach(sel => {
    decisions[sel.dataset.locId] = sel.value;
  });
  $("vehicle-review-modal").classList.add("hidden");
  state.pendingVehicleReview = null;
  try {
    await _finishLoadTemplate(pending.templateName, pending.btn, pending.forceNew, true, decisions, pending.pruneSparseLocations);
  } catch (err) {
    alert(`Failed to load template: ${err.message}`);
    if (pending.btn) { pending.btn.disabled = false; pending.btn.textContent = pending.templateName; }
  }
}

// ── Campaign template raw-YAML editor ───────────────────────────────────────────
let _templateEditorName = null;

async function openTemplateEditor(templateName) {
  _templateEditorName = templateName;
  $("template-editor-title").textContent = `Edit Template: ${templateName}`;
  $("template-raw-editor").value = "Loading…";
  $("template-editor-meta").textContent = "";
  $("template-editor-modal").classList.remove("hidden");
  try {
    const result = await get(`/api/campaigns/templates/${templateName}/raw`);
    $("template-raw-editor").value = result.yaml;
    const modified = result.modified ? new Date(result.modified).toLocaleString() : "unknown";
    $("template-editor-meta").textContent = `${result.folder}  ·  last modified ${modified}`;
  } catch (err) {
    alert(`Failed to load template: ${err.message}`);
    closeTemplateEditor();
  }
}

function closeTemplateEditor() {
  $("template-editor-modal").classList.add("hidden");
  $("template-editor-meta").textContent = "";
  _templateEditorName = null;
}

async function createNewTemplate() {
  const slug = prompt("Folder name for the new template (letters, numbers, - and _ only):");
  if (!slug) return;
  if (!/^[a-zA-Z0-9_-]+$/.test(slug)) {
    alert("Use only letters, numbers, - and _.");
    return;
  }
  const skeleton =
`name: New Campaign
description: ""
setting: Forgotten Realms
tone: serious
world_lore: []
locations: []
npcs: []
quests: []
`;
  _templateEditorName = slug;
  $("template-editor-title").textContent = `New Template: ${slug}`;
  $("template-editor-meta").textContent = "Not yet saved to disk";
  $("template-raw-editor").value = skeleton;
  $("template-editor-modal").classList.remove("hidden");
}

async function saveTemplateRaw() {
  if (!_templateEditorName) return;
  try {
    await api("PUT", `/api/campaigns/templates/${_templateEditorName}/raw`, {
      yaml: $("template-raw-editor").value,
    });
    closeTemplateEditor();
    await loadTemplateList();
  } catch (err) {
    alert(`Save failed: ${err.message}`);
  }
}

// ── Arch (in-game architect console) ─────────────────────────────────────────
// A PIN-gated LLM tool-calling console that edits the LIVE campaign
// database on request (never the campaign.yaml template) -- see
// app/api/arch.py. Every action, create/edit/delete alike, is proposed
// and previewed here first; nothing touches the database until the
// player explicitly clicks Confirm.
let _archPin = null;           // verified once per browser session, never persisted
let _archPendingActions = [];  // the last proposed batch, awaiting Confirm/Cancel
function _archTarget() {
  return { campaignId: state.campaign?.id, characterId: state.character?.id };
}

async function openArchModal(prefillMessage) {
  if (!state.campaign || !state.character) return;
  if (!_archPin) {
    const pin = prompt("Enter PIN to open Arch:");
    if (pin === null) return; // cancelled
    try {
      const result = await post("/api/admin/verify-campaigns-pin", { pin });
      if (!result.valid) { alert("Incorrect PIN."); return; }
    } catch (err) {
      alert(`Could not verify PIN: ${err.message}`);
      return;
    }
    _archPin = pin;
  }
  $("arch-modal").classList.remove("hidden");
  if (prefillMessage) {
    await sendArchMessage(prefillMessage);
  }
}

function closeArchModal() {
  $("arch-modal").classList.add("hidden");
  cancelArchActions();
}

function _archLog(role, text) {
  const log = $("arch-log");
  const div = document.createElement("div");
  div.className = `arch-line arch-line-${role}`;
  div.textContent = text;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

async function sendArchHelp() {
  await sendArchMessage("What can you do? Give me a few examples.");
}

async function sendArchMessage(prefill) {
  const input = $("arch-input");
  const message = (prefill != null ? prefill : input.value).trim();
  if (!message) return;
  if (prefill == null) input.value = "";
  _archLog("you", message);
  cancelArchActions();
  try {
    const target = _archTarget();
    const url = `/api/campaigns/${target.campaignId}/arch/propose`;
    const ask = { message, character_id: target.characterId, pin: _archPin };
    let result = await post(url, ask);
    if (result.lookup_query) {
      const allow = confirmWebSearch("Arch", result.lookup_query);
      result = await post(url, { ...ask, lookup_query: result.lookup_query, lookup_allowed: allow });
    }
    _archLog("arch", result.reply);
    if (result.truncated) {
      _archLog("arch", "(Only the first 8 requested changes are shown -- ask for the rest separately.)");
    }
    _archPendingActions = result.actions || [];
    _renderArchActions();
  } catch (err) {
    _archLog("arch", `Error: ${err.message}`);
  }
}

function _renderArchActions() {
  const container = $("arch-pending-actions");
  container.innerHTML = "";
  if (!_archPendingActions.length) return;
  _archPendingActions.forEach(a => {
    const kind = a.tool.startsWith("delete_") ? "delete"
      : a.tool.startsWith("create_") ? "create" : "update";
    const card = document.createElement("div");
    card.className = `arch-action-card arch-action-${kind}`;
    const warn = (a.warnings || []).length
      ? `<div class="arch-action-warning">${esc(a.warnings.join(" "))}</div>` : "";
    card.innerHTML = `<div class="arch-action-summary">${esc(a.summary)}</div>${warn}`;
    container.appendChild(card);
  });
  const n = _archPendingActions.length;
  const btnRow = document.createElement("div");
  btnRow.className = "btn-row";
  btnRow.innerHTML = `
    <button class="btn btn-secondary" onclick="cancelArchActions()">Cancel</button>
    <button class="btn btn-primary" onclick="confirmArchActions()">Confirm ${n} change${n === 1 ? "" : "s"}</button>
  `;
  container.appendChild(btnRow);
}

function cancelArchActions() {
  _archPendingActions = [];
  const container = $("arch-pending-actions");
  if (container) container.innerHTML = "";
}

async function confirmArchActions() {
  if (!_archPendingActions.length) return;
  const actions = _archPendingActions;
  try {
    const target = _archTarget();
    const result = await post(`/api/campaigns/${target.campaignId}/arch/apply`, {
      actions, pin: _archPin, character_id: target.characterId,
    });
    result.results.forEach(r => {
      _archLog("arch", r.success ? `✓ Done: ${r.tool}` : `✗ ${r.tool} failed -- ${r.error}`);
    });
    cancelArchActions();
    await _archRefreshSweep();
  } catch (err) {
    _archLog("arch", `Error: ${err.message}`);
  }
}

// Arch can touch NPCs/items/locations/quests/the player's own stats --
// refresh every panel that could plausibly be showing stale data now,
// same "just refresh everything relevant" approach confirmArchActions'
// own confirm already implies.
async function _archRefreshSweep() {
  await refreshCharacter();
  await refreshQuests();
  await loadPartyInRoom();
  await _reloadInventory();
  if (_editorState.campaignId) {
    await switchEditorTab(_editorState.tab);
  }
}

// ── Arch history (persistent, technical log -- app/api/arch.py's
// GET .../arch/log) -- separate from the ephemeral chat transcript
// above (#arch-log), which vanishes when this modal closes or the page
// reloads. Explicit about the exact call made (tool + args), not a
// paraphrase, since that's the whole point of a real log.
async function openArchHistory() {
  const target = _archTarget();
  if (!target.campaignId) return;
  $("arch-history-modal").classList.remove("hidden");
  const list = $("arch-history-list");
  list.innerHTML = "<p style='color:var(--text-muted);font-size:12px'>Loading…</p>";
  try {
    const entries = await get(`/api/campaigns/${target.campaignId}/arch/log`);
    if (!entries.length) {
      list.innerHTML = "<p style='color:var(--text-muted);font-size:12px'>No Arch actions recorded yet.</p>";
      return;
    }
    list.innerHTML = "";
    entries.forEach(e => {
      const row = document.createElement("div");
      row.className = `arch-action-card ${e.success ? "arch-action-update" : "arch-action-delete"}`;
      const who = e.character_name ? esc(e.character_name) : "unknown";
      const when = new Date(e.created_at + "Z").toLocaleString();
      const argsText = esc(JSON.stringify(e.args));
      const statusLine = e.success
        ? `<div class="arch-action-summary">✓ ${esc(e.summary)}</div>`
        : `<div class="arch-action-summary">✗ ${esc(e.summary)}</div><div class="arch-action-warning">${esc(e.error || "")}</div>`;
      row.innerHTML = `
        ${statusLine}
        <div class="arch-log-call">${esc(e.tool)}(${argsText})</div>
        <div class="arch-log-meta">${who} · ${when}</div>
      `;
      list.appendChild(row);
    });
  } catch (err) {
    list.innerHTML = `<p style='color:var(--red)'>Error: ${esc(err.message)}</p>`;
  }
}

function closeArchHistory() {
  $("arch-history-modal").classList.add("hidden");
}

// ── Campaign world editor ───────────────────────────────────────────────────────
// Live-campaign data (locations, NPCs, quests, items, lore) is edited here as a
// direct write through the same tables the normal gameplay panels read from.
// Restarting a campaign reloads it from its original YAML template, so any
// edit made here that isn't also reflected in the template is lost on restart
// -- expected, matches how restart already behaves for everything else.
let _editorState = { campaignId: null, tab: "info", locations: [], npcs: [], quests: [], items: [], lore: [] };

async function openWorldEditor(campaignId) {
  _editorState = { campaignId, tab: "info", locations: [], npcs: [], quests: [], items: [], lore: [] };
  $("world-editor-modal").classList.remove("hidden");
  document.querySelectorAll("#world-editor-modal .editor-tab").forEach(
    t => t.classList.toggle("active", t.dataset.tab === "info")
  );
  await renderEditorInfoTab();
}

function closeWorldEditor() {
  $("world-editor-modal").classList.add("hidden");
}

async function switchEditorTab(tab) {
  _editorState.tab = tab;
  document.querySelectorAll("#world-editor-modal .editor-tab").forEach(
    t => t.classList.toggle("active", t.dataset.tab === tab)
  );
  const loaders = {
    info: renderEditorInfoTab,
    locations: loadEditorLocations,
    npcs: loadEditorNpcs,
    quests: loadEditorQuests,
    items: loadEditorItems,
    lore: loadEditorLore,
  };
  await loaders[tab]();
}

function _parseJsonField(id, label) {
  try {
    return { ok: true, value: JSON.parse($(id).value || "null") };
  } catch {
    alert(`${label} is not valid JSON`);
    return { ok: false };
  }
}

// -- Info tab ---------------------------------------------------------------
async function renderEditorInfoTab() {
  const content = $("editor-tab-content");
  content.innerHTML = "<p style='color:var(--text-muted)'>Loading…</p>";
  try {
    const c = await get(`/api/campaigns/${_editorState.campaignId}`);
    $("editor-campaign-name").textContent = `Edit Campaign: ${c.name}`;
    const rulesList = (c.campaign_rules || []).length
      ? `<ul style="margin:4px 0 0;padding-left:18px">${c.campaign_rules.map(r => `<li>${esc(r)}</li>`).join("")}</ul>`
      : `<p style="color:var(--text-muted);margin:4px 0 0">(none)</p>`;
    content.innerHTML = `
      <div class="form-row">
        <div class="form-group"><label>Name *</label><input id="ed-info-name" value="${esc(c.name)}"></div>
        <div class="form-group"><label>Setting</label><input id="ed-info-setting" value="${esc(c.setting)}"></div>
      </div>
      <div class="form-group"><label>Description</label>
        <textarea id="ed-info-desc" class="mono-textarea" style="min-height:80px">${esc(c.description)}</textarea></div>
      <div class="form-group"><label>Narrator Tone</label><input id="ed-info-tone" value="${esc(c.tone)}"></div>
      <div class="form-group"><label>Active Campaign Rules (set via Arch)</label>${rulesList}</div>
      <div class="btn-row"><button class="btn btn-primary" onclick="saveEditorInfo()">Save</button></div>`;
  } catch (err) {
    content.innerHTML = `<p style='color:var(--red)'>Error: ${esc(err.message)}</p>`;
  }
}

async function saveEditorInfo() {
  const name = $("ed-info-name").value.trim();
  if (!name) { alert("Name is required"); return; }
  try {
    await patch(`/api/campaigns/${_editorState.campaignId}`, {
      name,
      description: $("ed-info-desc").value,
      setting: $("ed-info-setting").value.trim(),
      tone: $("ed-info-tone").value.trim(),
    });
    await renderEditorInfoTab();
  } catch (err) {
    alert(`Error: ${err.message}`);
  }
}

// -- Locations tab ------------------------------------------------------------
async function loadEditorLocations() {
  const content = $("editor-tab-content");
  content.innerHTML = "<p style='color:var(--text-muted)'>Loading…</p>";
  try {
    _editorState.locations = await get(`/api/world/${_editorState.campaignId}/locations`);
    renderEditorLocationList();
  } catch (err) {
    content.innerHTML = `<p style='color:var(--red)'>Error: ${esc(err.message)}</p>`;
  }
}

function renderEditorLocationList() {
  const content = $("editor-tab-content");
  const rows = _editorState.locations.map(l => `
    <div class="editor-row">
      <div style="min-width:0">
        <strong>${esc(l.name)}</strong> <span style="color:var(--text-muted);font-size:11px">(${esc(l.location_id)})</span>
        <div style="color:var(--text-muted);font-size:12px">${esc(l.location_type)}${l.region ? " · " + esc(l.region) : ""}</div>
      </div>
      <div class="editor-row-actions">
        <button onclick="showEditorLocationForm('${esc(l.location_id)}')" title="Edit">✎</button>
        <button class="editor-delete-btn" onclick="deleteEditorLocation('${esc(l.location_id)}')" title="Delete">✕</button>
      </div>
    </div>`).join("") || "<p style='color:var(--text-muted)'>No locations yet.</p>";
  content.innerHTML = `
    <div class="btn-row" style="justify-content:flex-start;margin-bottom:8px">
      <button class="btn btn-secondary" onclick="showEditorLocationForm(null)">+ Add Location</button>
    </div>
    ${rows}`;
}

function showEditorLocationForm(locationId) {
  const loc = locationId ? _editorState.locations.find(l => l.location_id === locationId) : null;
  const content = $("editor-tab-content");
  content.innerHTML = `
    <div class="form-row">
      <div class="form-group"><label>Location ID (slug)${loc ? "" : " *"}</label>
        <input id="ed-loc-id" value="${loc ? esc(loc.location_id) : ""}" ${loc ? "disabled" : ""} placeholder="e.g. croaker_cave"></div>
      <div class="form-group"><label>Name *</label><input id="ed-loc-name" value="${loc ? esc(loc.name) : ""}"></div>
    </div>
    <div class="form-row">
      <div class="form-group"><label>Type</label><input id="ed-loc-type" value="${loc ? esc(loc.location_type) : "room"}"></div>
      <div class="form-group"><label>Region</label><input id="ed-loc-region" value="${loc ? esc(loc.region) : ""}"></div>
    </div>
    <div class="form-group"><label>Description</label>
      <textarea id="ed-loc-desc" class="mono-textarea" style="min-height:70px">${loc ? esc(loc.description) : ""}</textarea></div>
    <div class="form-group"><label>Connections (JSON: {"direction": "location_id"})</label>
      <textarea id="ed-loc-connections" class="mono-textarea" style="min-height:60px">${loc ? esc(JSON.stringify(loc.connections, null, 2)) : "{}"}</textarea></div>
    ${loc ? `<div class="form-group"><label>State (JSON: encounters/features/dm_notes)</label>
      <textarea id="ed-loc-state" class="mono-textarea" style="min-height:60px">${esc(JSON.stringify(loc.state, null, 2))}</textarea></div>` : ""}
    <div class="btn-row">
      <button class="btn btn-secondary" onclick="renderEditorLocationList()">Cancel</button>
      <button class="btn btn-primary" onclick="saveEditorLocation(${loc ? `'${esc(locationId)}'` : "null"})">Save</button>
    </div>`;
}

async function saveEditorLocation(existingId) {
  const name = $("ed-loc-name").value.trim();
  if (!name) { alert("Name is required"); return; }
  const conn = _parseJsonField("ed-loc-connections", "Connections");
  if (!conn.ok) return;

  try {
    if (!existingId) {
      const locationId = $("ed-loc-id").value.trim();
      if (!locationId) { alert("Location ID is required"); return; }
      await post(`/api/world/${_editorState.campaignId}/locations`, {
        campaign_id: _editorState.campaignId,
        location_id: locationId,
        name,
        description: $("ed-loc-desc").value,
        location_type: $("ed-loc-type").value.trim() || "room",
        region: $("ed-loc-region").value.trim(),
        connections: conn.value || {},
      });
    } else {
      const body = {
        name,
        description: $("ed-loc-desc").value,
        location_type: $("ed-loc-type").value.trim() || "room",
        region: $("ed-loc-region").value.trim(),
        connections: conn.value || {},
      };
      const state = _parseJsonField("ed-loc-state", "State");
      if (!state.ok) return;
      body.state = state.value || {};
      await patch(`/api/world/${_editorState.campaignId}/locations/${existingId}`, body);
    }
  } catch (err) {
    alert(`Error: ${err.message}`);
    return;
  }
  await loadEditorLocations();
}

async function deleteEditorLocation(locationId) {
  if (!confirm(`Delete location "${locationId}"? Items lying there are removed too.`)) return;
  try {
    await del(`/api/world/${_editorState.campaignId}/locations/${locationId}`);
    await loadEditorLocations();
  } catch (err) {
    alert(`Delete failed: ${err.message}`);
  }
}

// -- NPCs tab -------------------------------------------------------------------
async function loadEditorNpcs() {
  const content = $("editor-tab-content");
  content.innerHTML = "<p style='color:var(--text-muted)'>Loading…</p>";
  try {
    [_editorState.npcs, _editorState.locations] = await Promise.all([
      get(`/api/npcs/campaign/${_editorState.campaignId}`),
      get(`/api/world/${_editorState.campaignId}/locations`),
    ]);
    renderEditorNpcList();
  } catch (err) {
    content.innerHTML = `<p style='color:var(--red)'>Error: ${esc(err.message)}</p>`;
  }
}

function renderEditorNpcList() {
  const content = $("editor-tab-content");
  const rows = _editorState.npcs.map(n => `
    <div class="editor-row">
      <div style="min-width:0">
        <strong>${esc(n.name)}</strong> ${n.is_alive ? "" : "<span style='color:var(--red);font-size:11px'>(dead)</span>"}
        <div style="color:var(--text-muted);font-size:12px">${esc(n.race)} ${esc(n.npc_class || "")} · HP ${n.hp}/${n.max_hp} · ${esc(n.location || "no location")}</div>
      </div>
      <div class="editor-row-actions">
        <button onclick="showEditorNpcForm(${n.id})" title="Edit">✎</button>
        <button class="editor-delete-btn" onclick="deleteEditorNpc(${n.id})" title="Delete">✕</button>
      </div>
    </div>`).join("") || "<p style='color:var(--text-muted)'>No NPCs yet.</p>";
  content.innerHTML = `
    <div class="btn-row" style="justify-content:flex-start;margin-bottom:8px">
      <button class="btn btn-secondary" onclick="showEditorNpcForm(null)">+ Add NPC</button>
    </div>
    ${rows}`;
}

function _locationOptions(selectedId) {
  const opts = ['<option value="">(none)</option>'];
  for (const l of _editorState.locations) {
    opts.push(`<option value="${esc(l.location_id)}" ${l.location_id === selectedId ? "selected" : ""}>${esc(l.name)}</option>`);
  }
  return opts.join("");
}

function showEditorNpcForm(npcId) {
  const n = npcId ? _editorState.npcs.find(x => x.id === npcId) : null;
  const content = $("editor-tab-content");
  content.innerHTML = `
    <div class="form-row">
      <div class="form-group"><label>Name *</label><input id="ed-npc-name" value="${n ? esc(n.name) : ""}"></div>
      <div class="form-group"><label>Race</label><input id="ed-npc-race" value="${n ? esc(n.race) : "Human"}"></div>
    </div>
    <div class="form-row">
      <div class="form-group"><label>Class</label><input id="ed-npc-class" value="${n ? esc(n.npc_class) : ""}"></div>
      <div class="form-group"><label>Faction</label><input id="ed-npc-faction" value="${n ? esc(n.faction) : ""}"></div>
    </div>
    <div class="form-row">
      <div class="form-group"><label>Alignment</label><input id="ed-npc-alignment" value="${n ? esc(n.alignment) : "True Neutral"}"></div>
      <div class="form-group"><label>Location</label><select id="ed-npc-location">${_locationOptions(n ? n.location : "")}</select></div>
    </div>
    <div class="attr-grid">
      ${["str","dex","con","int","wis","cha"].map(a => `
        <div class="form-group"><label>${a.toUpperCase()}</label>
          <input type="number" class="attr-input" id="ed-npc-${a}" value="${n ? n[a + "_score"] : 10}"></div>`).join("")}
    </div>
    <div class="form-row">
      <div class="form-group"><label>HP</label><input type="number" id="ed-npc-hp" value="${n ? n.hp : 10}"></div>
      <div class="form-group"><label>Max HP</label><input type="number" id="ed-npc-maxhp" value="${n ? n.max_hp : 10}"></div>
    </div>
    <div class="form-row">
      <div class="form-group"><label>Armor Class</label><input type="number" id="ed-npc-ac" value="${n ? n.armor_class : 10}"></div>
      <div class="form-group"><label>Challenge Rating</label><input id="ed-npc-cr" value="${n ? esc(n.challenge_rating) : "0"}"></div>
    </div>
    ${n ? `<div class="form-group"><label><input type="checkbox" id="ed-npc-alive" ${n.is_alive ? "checked" : ""}> Alive</label></div>` : ""}
    <div class="form-group"><label>History</label>
      <textarea id="ed-npc-history" class="mono-textarea" style="min-height:60px">${n ? esc(n.history) : ""}</textarea></div>
    <div class="form-group"><label>Personality (JSON: traits/ideals/bonds/flaws)</label>
      <textarea id="ed-npc-personality" class="mono-textarea" style="min-height:60px">${esc(JSON.stringify(n ? n.personality : {traits:"",ideals:"",bonds:"",flaws:""}, null, 2))}</textarea></div>
    <div class="form-row">
      <div class="form-group"><label>Goals (JSON array)</label>
        <textarea id="ed-npc-goals" class="mono-textarea" style="min-height:50px">${esc(JSON.stringify(n ? n.goals : [], null, 2))}</textarea></div>
      <div class="form-group"><label>Secrets (JSON array)</label>
        <textarea id="ed-npc-secrets" class="mono-textarea" style="min-height:50px">${esc(JSON.stringify(n ? n.secrets : [], null, 2))}</textarea></div>
    </div>
    <div class="form-group"><label>Currency (JSON: cp/sp/ep/gp/pp)</label>
      <textarea id="ed-npc-currency" class="mono-textarea" style="min-height:50px">${esc(JSON.stringify(n ? n.currency : {cp:0,sp:0,ep:0,gp:0,pp:0}, null, 2))}</textarea></div>
    <div class="btn-row">
      <button class="btn btn-secondary" onclick="renderEditorNpcList()">Cancel</button>
      <button class="btn btn-primary" onclick="saveEditorNpc(${npcId || "null"})">Save</button>
    </div>`;
}

async function saveEditorNpc(npcId) {
  const name = $("ed-npc-name").value.trim();
  if (!name) { alert("Name is required"); return; }
  const personality = _parseJsonField("ed-npc-personality", "Personality");
  const goals = _parseJsonField("ed-npc-goals", "Goals");
  const secrets = _parseJsonField("ed-npc-secrets", "Secrets");
  const currency = _parseJsonField("ed-npc-currency", "Currency");
  if (!personality.ok || !goals.ok || !secrets.ok || !currency.ok) return;

  const body = {
    name,
    race: $("ed-npc-race").value.trim() || "Human",
    npc_class: $("ed-npc-class").value.trim(),
    faction: $("ed-npc-faction").value.trim(),
    alignment: $("ed-npc-alignment").value.trim() || "True Neutral",
    location: $("ed-npc-location").value,
    str_score: Number($("ed-npc-str").value) || 10,
    dex_score: Number($("ed-npc-dex").value) || 10,
    con_score: Number($("ed-npc-con").value) || 10,
    int_score: Number($("ed-npc-int").value) || 10,
    wis_score: Number($("ed-npc-wis").value) || 10,
    cha_score: Number($("ed-npc-cha").value) || 10,
    hp: Number($("ed-npc-hp").value) || 0,
    max_hp: Number($("ed-npc-maxhp").value) || 1,
    armor_class: Number($("ed-npc-ac").value) || 10,
    challenge_rating: $("ed-npc-cr").value.trim() || "0",
    history: $("ed-npc-history").value,
    personality: personality.value || {},
    goals: goals.value || [],
    secrets: secrets.value || [],
    currency: currency.value || {},
  };
  const aliveEl = $("ed-npc-alive");
  if (aliveEl) body.is_alive = aliveEl.checked;

  try {
    if (npcId) {
      await patch(`/api/npcs/${npcId}`, body);
    } else {
      await post("/api/npcs/", { campaign_id: _editorState.campaignId, ...body });
    }
  } catch (err) {
    alert(`Error: ${err.message}`);
    return;
  }
  await loadEditorNpcs();
}

async function deleteEditorNpc(npcId) {
  if (!confirm("Delete this NPC? Any quest that has them as the giver will have that link cleared.")) return;
  try {
    await del(`/api/npcs/${npcId}`);
    await loadEditorNpcs();
  } catch (err) {
    alert(`Delete failed: ${err.message}`);
  }
}

// -- Quests tab -------------------------------------------------------------------
async function loadEditorQuests() {
  const content = $("editor-tab-content");
  content.innerHTML = "<p style='color:var(--text-muted)'>Loading…</p>";
  try {
    [_editorState.quests, _editorState.npcs] = await Promise.all([
      get(`/api/quests/campaign/${_editorState.campaignId}?include_undiscovered=true`),
      get(`/api/npcs/campaign/${_editorState.campaignId}`),
    ]);
    renderEditorQuestList();
  } catch (err) {
    content.innerHTML = `<p style='color:var(--red)'>Error: ${esc(err.message)}</p>`;
  }
}

function renderEditorQuestList() {
  const content = $("editor-tab-content");
  const rows = _editorState.quests.map(q => `
    <div class="editor-row">
      <div style="min-width:0">
        <strong>${esc(q.name)}</strong> <span class="quest-badge ${esc(q.status)}">${esc(q.status)}</span>
        <div style="color:var(--text-muted);font-size:12px">${esc(q.description.slice(0, 80))}${q.description.length > 80 ? "…" : ""}</div>
      </div>
      <div class="editor-row-actions">
        <button onclick="showEditorQuestForm(${q.id})" title="Edit">✎</button>
        <button class="editor-delete-btn" onclick="deleteEditorQuest(${q.id})" title="Delete">✕</button>
      </div>
    </div>`).join("") || "<p style='color:var(--text-muted)'>No quests yet.</p>";
  content.innerHTML = `
    <div class="btn-row" style="justify-content:flex-start;margin-bottom:8px">
      <button class="btn btn-secondary" onclick="showEditorQuestForm(null)">+ Add Quest</button>
    </div>
    ${rows}`;
}

function _npcOptions(selectedId) {
  const opts = ['<option value="">(none)</option>'];
  for (const n of _editorState.npcs) {
    opts.push(`<option value="${n.id}" ${n.id === selectedId ? "selected" : ""}>${esc(n.name)}</option>`);
  }
  return opts.join("");
}

function showEditorQuestForm(questId) {
  const q = questId ? _editorState.quests.find(x => x.id === questId) : null;
  const content = $("editor-tab-content");
  content.innerHTML = `
    <div class="form-group"><label>Name *</label><input id="ed-quest-name" value="${q ? esc(q.name) : ""}"></div>
    <div class="form-group"><label>Description</label>
      <textarea id="ed-quest-desc" class="mono-textarea" style="min-height:60px">${q ? esc(q.description) : ""}</textarea></div>
    <div class="form-row">
      <div class="form-group"><label>Status</label>
        <select id="ed-quest-status">
          ${["active","completed","failed"].map(s => `<option value="${s}" ${q && q.status === s ? "selected" : ""}>${s}</option>`).join("")}
        </select></div>
      <div class="form-group"><label>Giver NPC</label><select id="ed-quest-giver">${_npcOptions(q ? q.giver_npc_id : null)}</select></div>
    </div>
    <div class="form-row">
      <div class="form-group"><label><input type="checkbox" id="ed-quest-discovered" ${!q || q.discovered ? "checked" : ""}> Discovered by party</label></div>
      <div class="form-group"><label>Current Stage (index)</label><input type="number" id="ed-quest-stage" value="${q ? q.current_stage : 0}"></div>
    </div>
    <div class="form-group"><label>Stages (JSON array of {description, completed, dm_notes})</label>
      <textarea id="ed-quest-stages" class="mono-textarea" style="min-height:80px">${esc(JSON.stringify(q ? q.stages : [], null, 2))}</textarea></div>
    <div class="form-group"><label>Rewards (JSON)</label>
      <textarea id="ed-quest-rewards" class="mono-textarea" style="min-height:50px">${esc(JSON.stringify(q ? q.rewards : {}, null, 2))}</textarea></div>
    <div class="btn-row">
      <button class="btn btn-secondary" onclick="renderEditorQuestList()">Cancel</button>
      <button class="btn btn-primary" onclick="saveEditorQuest(${questId || "null"})">Save</button>
    </div>`;
}

async function saveEditorQuest(questId) {
  const name = $("ed-quest-name").value.trim();
  if (!name) { alert("Name is required"); return; }
  const stages = _parseJsonField("ed-quest-stages", "Stages");
  const rewards = _parseJsonField("ed-quest-rewards", "Rewards");
  if (!stages.ok || !rewards.ok) return;

  const giverVal = $("ed-quest-giver").value;
  const body = {
    name,
    description: $("ed-quest-desc").value,
    status: $("ed-quest-status").value,
    discovered: $("ed-quest-discovered").checked,
    current_stage: Number($("ed-quest-stage").value) || 0,
    stages: stages.value || [],
    rewards: rewards.value || {},
    giver_npc_id: giverVal ? Number(giverVal) : null,
  };
  try {
    if (questId) {
      await patch(`/api/quests/${questId}`, body);
    } else {
      await post("/api/quests/", { campaign_id: _editorState.campaignId, ...body });
    }
  } catch (err) {
    alert(`Error: ${err.message}`);
    return;
  }
  await loadEditorQuests();
}

async function deleteEditorQuest(questId) {
  if (!confirm("Delete this quest?")) return;
  try {
    await del(`/api/quests/${questId}`);
    await loadEditorQuests();
  } catch (err) {
    alert(`Delete failed: ${err.message}`);
  }
}

// -- Items tab --------------------------------------------------------------------
async function loadEditorItems() {
  const content = $("editor-tab-content");
  content.innerHTML = "<p style='color:var(--text-muted)'>Loading…</p>";
  try {
    [_editorState.items, _editorState.locations, _editorState.npcs] = await Promise.all([
      get(`/api/items/campaign/${_editorState.campaignId}`),
      get(`/api/world/${_editorState.campaignId}/locations`),
      get(`/api/npcs/campaign/${_editorState.campaignId}`),
    ]);
    renderEditorItemList();
  } catch (err) {
    content.innerHTML = `<p style='color:var(--red)'>Error: ${esc(err.message)}</p>`;
  }
}

function _ownerLabel(item) {
  if (item.owner_type === "location") {
    const loc = _editorState.locations.find(l => l.id === item.owner_id);
    return loc ? `at ${loc.name}` : "at an unknown location";
  }
  if (item.owner_type === "npc") {
    const npc = _editorState.npcs.find(n => n.id === item.owner_id);
    return npc ? `held by ${npc.name}` : "held by an unknown NPC";
  }
  if (item.owner_type === "player") return "held by a character";
  return "unowned";
}

function renderEditorItemList() {
  const content = $("editor-tab-content");
  const rows = _editorState.items.map(i => `
    <div class="editor-row">
      <div style="min-width:0">
        <strong>${esc(i.name)}</strong> <span style="color:var(--text-muted);font-size:11px">×${i.quantity}</span>
        <div style="color:var(--text-muted);font-size:12px">${esc(i.item_type)} · ${esc(_ownerLabel(i))}</div>
      </div>
      <div class="editor-row-actions">
        <button onclick="showEditorItemForm(${i.id})" title="Edit">✎</button>
        <button class="editor-delete-btn" onclick="deleteEditorItem(${i.id})" title="Delete">✕</button>
      </div>
    </div>`).join("") || "<p style='color:var(--text-muted)'>No items yet.</p>";
  content.innerHTML = `
    <div class="btn-row" style="justify-content:flex-start;margin-bottom:8px">
      <button class="btn btn-secondary" onclick="showEditorItemForm(null)">+ Add Item</button>
    </div>
    ${rows}`;
}

function showEditorItemForm(itemId) {
  const i = itemId ? _editorState.items.find(x => x.id === itemId) : null;
  const content = $("editor-tab-content");
  content.innerHTML = `
    <div class="form-row">
      <div class="form-group"><label>Name *</label><input id="ed-item-name" value="${i ? esc(i.name) : ""}"></div>
      <div class="form-group"><label>Type</label><input id="ed-item-type" value="${i ? esc(i.item_type) : "misc"}"></div>
    </div>
    <div class="form-group"><label>Description</label>
      <textarea id="ed-item-desc" class="mono-textarea" style="min-height:60px">${i ? esc(i.description) : ""}</textarea></div>
    <div class="form-row">
      <div class="form-group"><label>Weight</label><input type="number" step="0.1" id="ed-item-weight" value="${i ? i.weight : 0}"></div>
      <div class="form-group"><label>Value (cp)</label><input type="number" id="ed-item-value" value="${i ? i.value_cp : 0}"></div>
    </div>
    <div class="form-row">
      <div class="form-group"><label>Quantity</label><input type="number" id="ed-item-qty" value="${i ? i.quantity : 1}"></div>
      <div class="form-group">
        <label><input type="checkbox" id="ed-item-magical" ${i && i.is_magical ? "checked" : ""}> Magical</label>
        <label style="margin-left:12px"><input type="checkbox" id="ed-item-attune" ${i && i.attunement_required ? "checked" : ""}> Requires attunement</label>
      </div>
    </div>
    <div class="form-group"><label>Properties (JSON)</label>
      <textarea id="ed-item-properties" class="mono-textarea" style="min-height:60px">${esc(JSON.stringify(i ? i.properties : {}, null, 2))}</textarea></div>
    ${i
      ? `<p style="color:var(--text-muted);font-size:12px">Owner: ${esc(_ownerLabel(i))} — use the in-game Give/Drop/Transfer actions to change ownership.</p>`
      : `<div class="form-row">
          <div class="form-group"><label>Starting owner</label>
            <select id="ed-item-owner-type" onchange="_updateItemOwnerTarget()">
              <option value="none">Unowned (world pool)</option>
              <option value="location">At a location</option>
              <option value="npc">Held by an NPC</option>
            </select></div>
          <div class="form-group"><label>&nbsp;</label><select id="ed-item-owner-target"></select></div>
        </div>`}
    <div class="btn-row">
      <button class="btn btn-secondary" onclick="renderEditorItemList()">Cancel</button>
      <button class="btn btn-primary" onclick="saveEditorItem(${itemId || "null"})">Save</button>
    </div>`;
  if (!i) _updateItemOwnerTarget();
}

function _updateItemOwnerTarget() {
  const type = $("ed-item-owner-type").value;
  const target = $("ed-item-owner-target");
  if (type === "location") {
    target.innerHTML = _editorState.locations.map(l => `<option value="${l.id}">${esc(l.name)}</option>`).join("")
      || "<option value=''>(no locations)</option>";
  } else if (type === "npc") {
    target.innerHTML = _editorState.npcs.map(n => `<option value="${n.id}">${esc(n.name)}</option>`).join("")
      || "<option value=''>(no NPCs)</option>";
  } else {
    target.innerHTML = "";
  }
}

async function saveEditorItem(itemId) {
  const name = $("ed-item-name").value.trim();
  if (!name) { alert("Name is required"); return; }
  const properties = _parseJsonField("ed-item-properties", "Properties");
  if (!properties.ok) return;

  const body = {
    name,
    item_type: $("ed-item-type").value.trim() || "misc",
    description: $("ed-item-desc").value,
    weight: Number($("ed-item-weight").value) || 0,
    value_cp: Number($("ed-item-value").value) || 0,
    quantity: Number($("ed-item-qty").value) || 1,
    is_magical: $("ed-item-magical").checked,
    attunement_required: $("ed-item-attune").checked,
    properties: properties.value || {},
  };
  try {
    if (itemId) {
      await patch(`/api/items/${itemId}`, body);
    } else {
      const ownerType = $("ed-item-owner-type").value;
      const ownerTargetEl = $("ed-item-owner-target");
      const ownerId = ownerType !== "none" && ownerTargetEl.value ? Number(ownerTargetEl.value) : null;
      await post("/api/items/", {
        campaign_id: _editorState.campaignId,
        owner_type: ownerId !== null ? ownerType : "none",
        owner_id: ownerId,
        ...body,
      });
    }
  } catch (err) {
    alert(`Error: ${err.message}`);
    return;
  }
  await loadEditorItems();
}

async function deleteEditorItem(itemId) {
  if (!confirm("Delete this item?")) return;
  try {
    await del(`/api/items/${itemId}`);
    await loadEditorItems();
  } catch (err) {
    alert(`Delete failed: ${err.message}`);
  }
}

// -- Lore tab ---------------------------------------------------------------------
async function loadEditorLore() {
  const content = $("editor-tab-content");
  content.innerHTML = "<p style='color:var(--text-muted)'>Loading…</p>";
  try {
    _editorState.lore = await get(`/api/campaigns/${_editorState.campaignId}/memories?memory_type=lore&limit=200&translate=false`);
    renderEditorLoreList();
  } catch (err) {
    content.innerHTML = `<p style='color:var(--red)'>Error: ${esc(err.message)}</p>`;
  }
}

function renderEditorLoreList() {
  const content = $("editor-tab-content");
  const rows = _editorState.lore.map(m => `
    <div class="editor-row">
      <div style="flex:1;min-width:0">${esc(m.content.slice(0, 140))}${m.content.length > 140 ? "…" : ""}</div>
      <div class="editor-row-actions">
        <button onclick="showEditorLoreForm(${m.id})" title="Edit">✎</button>
        <button class="editor-delete-btn" onclick="deleteEditorLore(${m.id})" title="Delete">✕</button>
      </div>
    </div>`).join("") || "<p style='color:var(--text-muted)'>No lore entries yet.</p>";
  content.innerHTML = `
    <div class="btn-row" style="justify-content:flex-start;margin-bottom:8px">
      <button class="btn btn-secondary" onclick="showEditorLoreForm(null)">+ Add Lore</button>
    </div>
    ${rows}`;
}

function showEditorLoreForm(memoryId) {
  const m = memoryId ? _editorState.lore.find(x => x.id === memoryId) : null;
  const content = $("editor-tab-content");
  content.innerHTML = `
    <div class="form-group"><label>Content *</label>
      <textarea id="ed-lore-content" class="mono-textarea" style="min-height:100px">${m ? esc(m.content) : ""}</textarea></div>
    <div class="form-group"><label>Importance (1-10)</label>
      <input type="number" id="ed-lore-importance" min="1" max="10" value="${m ? m.importance : 8}"></div>
    <div class="btn-row">
      <button class="btn btn-secondary" onclick="renderEditorLoreList()">Cancel</button>
      <button class="btn btn-primary" onclick="saveEditorLore(${memoryId || "null"})">Save</button>
    </div>`;
}

async function saveEditorLore(memoryId) {
  const content = $("ed-lore-content").value.trim();
  if (!content) { alert("Content is required"); return; }
  const importance = Number($("ed-lore-importance").value) || 8;
  try {
    if (memoryId) {
      await patch(`/api/campaigns/${_editorState.campaignId}/memories/${memoryId}`, { content, importance });
    } else {
      await post(`/api/campaigns/${_editorState.campaignId}/memories`, { content, importance });
    }
  } catch (err) {
    alert(`Error: ${err.message}`);
    return;
  }
  await loadEditorLore();
}

async function deleteEditorLore(memoryId) {
  if (!confirm("Delete this lore entry?")) return;
  try {
    await del(`/api/campaigns/${_editorState.campaignId}/memories/${memoryId}`);
    await loadEditorLore();
  } catch (err) {
    alert(`Delete failed: ${err.message}`);
  }
}

// ── Combat system ─────────────────────────────────────────────────────────────
const combatState = { encounter: null, streaming: false, autobattle: false };

// Challenge rating as a comparable number -- bestiary CRs are either a
// plain integer ("2") or a fraction ("1/8", "1/2"), never a decimal.
function _crValue(cr) {
  if (!cr) return 0;
  const s = String(cr).trim();
  if (s.includes("/")) {
    const [num, den] = s.split("/").map(Number);
    return den ? num / den : 0;
  }
  return Number(s) || 0;
}

// Off by default at the start of every encounter -- the player must check
// the box themselves each time, never carried over from a previous fight
// (or a stale checked box surviving a reconnect into an already-active one).
function _resetAutobattle(encounter) {
  combatState.autobattle = false;
  const cb = $("autobattle-toggle");
  if (cb) cb.checked = false;
  // "Subdue, don't kill" is likewise per-fight: cleared at every
  // encounter boundary so a lethal fight never inherits it.
  const nl = $("combat-nonlethal-toggle");
  if (nl) nl.checked = false;
  // "Two-weapon attack" defaults to CHECKED instead, whenever the
  // player's own combatant actually has a real off-hand weapon equipped
  // (Combatant.off_hand_weapon_name, e.g. Alden with both his Silver
  // Sword and Steel Sword on) -- no reason to make someone re-tick a box
  // every single fight just to use gear they already have equipped in
  // both hands. Still just a starting default: the player can uncheck it
  // for a fight where they'd rather not, same as any other standing
  // intent here.
  const dw = $("combat-dual-wield-toggle");
  if (dw) {
    const mine = encounter?.combatants?.find(c => c.combatant_id === `player_${state.character?.id}`);
    dw.checked = !!(mine && mine.off_hand_weapon_name);
  }
}

function toggleAutobattle(checked) {
  combatState.autobattle = checked;
  if (checked) _maybeAutobattleAttack();
}

// Keeps itself going: sendCombatAction re-renders the tracker after each
// exchange (its own action plus every NPC turn the server auto-resolves in
// the same request -- see CombatManager._auto_resolve_npc_turns, which
// always leaves the encounter either back on a player's turn or over), and
// this is called at the end of both renderCombatTracker and
// sendCombatAction itself, so each attack's aftermath re-triggers the next
// one on its own. Targets whatever combat-target-select already holds --
// the strongest living opponent by default (see the CR-sort in
// renderCombatTracker), unless the player picked someone else.
function _maybeAutobattleAttack() {
  if (!combatState.autobattle) return;
  if (!combatState.encounter || combatState.encounter.is_over) return;
  if (!state.character) return;
  if (combatState.encounter.current_turn !== `player_${state.character.id}`) return;
  sendCombatAction("attack");
}

// ── Combat dice log ─────────────────────────────────────────────────────────
// An optional, default-hidden pane showing the raw attack + damage rolls for
// every turn -- the combat narrator itself never sees numbers, so this is the
// only quantitative read on how a fight is going. The show/hide choice is a
// per-viewer convenience, remembered across sessions in localStorage.
const _DICE_LOG_KEY = "dndDiceLogVisible";

function _diceLogVisible() {
  try { return localStorage.getItem(_DICE_LOG_KEY) === "1"; } catch { return false; }
}

function toggleDiceLog(checked) {
  try { localStorage.setItem(_DICE_LOG_KEY, checked ? "1" : "0"); } catch { /* private mode */ }
  const pane = $("combat-dice-log");
  if (pane) pane.classList.toggle("hidden", !checked);
}

// Restore the remembered state onto the checkbox + pane. Called from
// renderCombatTracker so it applies every time the tracker is shown.
function _syncDiceLogToggle() {
  const on = _diceLogVisible();
  const cb = $("dice-log-toggle");
  if (cb) cb.checked = on;
  const pane = $("combat-dice-log");
  if (pane) pane.classList.toggle("hidden", !on);
}

function clearDiceLog() {
  const rows = $("combat-dice-log-rows");
  if (rows) rows.innerHTML = "";
}

// ── Combat sound effects ─────────────────────────────────────────────────────
// Synthesised entirely via Web Audio (no asset files to ship/license) so a
// weapon hit/miss gets an audible accent matching the actual weapon in hand
// (gunshot/energy/slashing/piercing/bludgeoning/unarmed/ranged, from the
// roll's own damage_type/weapon -- see _roll_details() in app/api/combat.py)
// and the outcome (hit/crit/miss/fumble). Reuses tts's shared AudioContext
// (_ttsCtx()) rather than opening a second one. Gated on voice narration
// being on (tts.available && tts.autoread) per an explicit user request --
// these are meant to accentuate the narration experience, not play for
// players with it off.
//
// Confirmed real (user report): the original 0.15-0.35 gain range was
// "barely audible", guns/bows shared one generic twangy "ranged" sound with
// no actual gunshot crack, unarmed strikes were indistinguishable from a
// mace hit (both damage_type "bludgeoning"), and a landed hit had no sense
// of the target actually being hurt. _SFX_VOLUME is one knob for further
// tuning; every effect below was also given a directly higher base gain
// (roughly 1.5-2x the old values) rather than relying on the multiplier
// alone, so a handful of overlapping layers still can't clip hard.
const _SFX_VOLUME = 1.15;

function _sfxNoiseBurst(ctx, t0, { duration = 0.15, filterType = "bandpass", freq = 1200, endFreq = null, Q = 1, gain = 0.3 } = {}) {
  const size = Math.max(1, Math.floor(ctx.sampleRate * duration));
  const buffer = ctx.createBuffer(1, size, ctx.sampleRate);
  const data = buffer.getChannelData(0);
  for (let i = 0; i < size; i++) data[i] = Math.random() * 2 - 1;
  const src = ctx.createBufferSource();
  src.buffer = buffer;
  const filter = ctx.createBiquadFilter();
  filter.type = filterType;
  filter.frequency.setValueAtTime(freq, t0);
  // Sweeping the filter's own center frequency (rather than a fixed one)
  // is what makes a blade whoosh or a shot's whistle read as MOVING air
  // instead of a static hiss.
  if (endFreq != null) filter.frequency.exponentialRampToValueAtTime(Math.max(1, endFreq), t0 + duration);
  filter.Q.value = Q;
  const g = ctx.createGain();
  g.gain.setValueAtTime(gain * _SFX_VOLUME, t0);
  g.gain.exponentialRampToValueAtTime(0.001, t0 + duration);
  src.connect(filter).connect(g).connect(ctx.destination);
  src.start(t0);
  src.stop(t0 + duration + 0.02);
}

function _sfxTone(ctx, t0, { freq = 440, endFreq = null, type = "sine", duration = 0.15, gain = 0.3 } = {}) {
  const osc = ctx.createOscillator();
  osc.type = type;
  osc.frequency.setValueAtTime(freq, t0);
  if (endFreq != null) osc.frequency.exponentialRampToValueAtTime(Math.max(1, endFreq), t0 + duration);
  const g = ctx.createGain();
  g.gain.setValueAtTime(gain * _SFX_VOLUME, t0);
  g.gain.exponentialRampToValueAtTime(0.001, t0 + duration);
  osc.connect(g).connect(ctx.destination);
  osc.start(t0);
  osc.stop(t0 + duration + 0.02);
}

// ── Real recorded samples (CC0) for the weapons an explicit user report
// singled out as unrealistic when purely synthesised -- see static/sfx/
// SOURCES.md for exactly where each file came from and its license.
// Energy/blunt/piercing hits and every miss but a sword's stay synthesised
// below; nothing was found/needed for those.
const _SFX_SAMPLE_FILES = {
  gunshot: ["/static/sfx/gunshot/gunshot1.wav", "/static/sfx/gunshot/gunshot2.mp3"],
  bow: ["/static/sfx/bow/bow1.wav"],
  sword_swing: [1, 2, 3, 4].map(n => `/static/sfx/sword_swing/swing${n}.ogg`),
  sword_hit: [1, 2, 3, 4].map(n => `/static/sfx/sword_hit/hit${n}.ogg`),
  punch: [1, 2, 3, 4, 5].map(n => `/static/sfx/punch/punch${n}.ogg`),
  grunt: ["/static/sfx/grunt/grunt1.mp3", "/static/sfx/grunt/grunt2.mp3"],
};

// url -> decoded AudioBuffer (or the in-flight Promise<AudioBuffer> while
// loading) -- fetched+decoded once per url, ever, then reused for every
// subsequent play. _sfxPreloadSamples warms this at TTS init so the FIRST
// combat sound of a session doesn't stall on a network fetch.
const _sfxBufferCache = new Map();

function _sfxLoadSample(ctx, url) {
  let entry = _sfxBufferCache.get(url);
  if (entry) return Promise.resolve(entry).then(v => v);
  const p = fetch(url)
    .then(r => { if (!r.ok) throw new Error(`${r.status} ${r.statusText}`); return r.arrayBuffer(); })
    .then(buf => ctx.decodeAudioData(buf))
    .then(decoded => { _sfxBufferCache.set(url, decoded); return decoded; })
    .catch(e => {
      // A missing/corrupt file just means that play() silently no-ops --
      // but SILENTLY was the problem: confirmed real, this hid a stale-
      // server-process bug (an old app.js -- built before a sample file
      // got renamed -- kept requesting the old, now-404 path) with no
      // sign anything was wrong beyond "that one sound never plays".
      console.warn(`[sfx] failed to load ${url}:`, e);
      return null;
    });
  _sfxBufferCache.set(url, p);
  return p;
}

function _sfxPreloadSamples(ctx) {
  for (const urls of Object.values(_SFX_SAMPLE_FILES)) {
    for (const url of urls) _sfxLoadSample(ctx, url);
  }
}

function _sfxRandomUrl(category) {
  const urls = _SFX_SAMPLE_FILES[category];
  return urls[Math.floor(Math.random() * urls.length)];
}

// Plays a random sample from `category` at `t0` and returns the actual
// clip's own duration in seconds (0 if it hasn't loaded yet) so a caller
// can schedule what comes next (a clash landing right as a swing's own
// whoosh peaks, a grunt right after either) relative to a REAL clip
// length instead of a guessed constant.
function _sfxPlaySample(ctx, t0, category, gain = 1) {
  const url = _sfxRandomUrl(category);
  const cached = _sfxBufferCache.get(url);
  const buffer = cached instanceof AudioBuffer ? cached : null;
  const play = (buf) => {
    if (!buf) return;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    const g = ctx.createGain();
    g.gain.setValueAtTime(gain * _SFX_VOLUME, t0);
    src.connect(g).connect(ctx.destination);
    src.start(Math.max(t0, ctx.currentTime));
  };
  if (buffer) { play(buffer); return buffer.duration; }
  _sfxLoadSample(ctx, url).then(play);   // first-ever use only; cached after
  return 0.3;   // reasonable guess for scheduling until it's loaded once
}

// A short vocal-ish reaction grunt -- played after EVERY landed hit
// (any weapon category), on top of the weapon's own impact sound, so a
// connecting blow reads as actually hurting someone, not just a clank.
function _sfxGrunt(ctx, t0) {
  _sfxPlaySample(ctx, t0, "grunt", 0.9);
}

// A blade cutting empty air on a miss -- a fast, breathy whoosh distinct
// from the generic "swing missed" noise every other melee category still
// uses, per an explicit user request that swords/knives specifically sound
// like a slash even when they don't connect.
function _sfxSlashWhoosh(ctx, t0) {
  return _sfxPlaySample(ctx, t0, "sword_swing", 1);
}

const _sfxHitByCategory = {
  // A real sword swing sample leading into a real clash/impact sample,
  // timed off the swing's own actual duration rather than a guess.
  slash(ctx, t0) {
    const swingDur = _sfxSlashWhoosh(ctx, t0);
    const clashAt = Math.max(0.08, swingDur - 0.12);
    _sfxPlaySample(ctx, t0 + clashAt, "sword_hit", 1);
    return clashAt + 0.1;   // when playCombatSound should fire the grunt
  },
  pierce(ctx, t0) {
    _sfxNoiseBurst(ctx, t0, { duration: 0.06, filterType: "highpass", freq: 3500, gain: 0.4 });
    _sfxTone(ctx, t0 + 0.01, { freq: 700, endFreq: 200, type: "sine", duration: 0.09, gain: 0.45 });
  },
  blunt(ctx, t0) {
    _sfxTone(ctx, t0, { freq: 160, endFreq: 60, type: "sine", duration: 0.18, gain: 0.6 });
    _sfxNoiseBurst(ctx, t0, { duration: 0.1, filterType: "lowpass", freq: 500, gain: 0.4 });
  },
  // Unarmed strike -- a real recorded punch impact instead of a
  // synthesised thud indistinguishable from a mace hit.
  punch(ctx, t0) {
    _sfxPlaySample(ctx, t0, "punch", 1);
  },
  // A real bowstring release (recorded, not synthesised) -- same clip on
  // hit or miss, since a bow fires identically either way; only the
  // grunt is conditional on actually connecting.
  ranged(ctx, t0) {
    _sfxPlaySample(ctx, t0, "bow", 1);
  },
  // A real firearm recording -- deliberately NOT the bowstring "ranged"
  // sample above, per an explicit user request that guns sound like an
  // actual gunshot. Same clip on hit or miss (a gun fires the same way
  // regardless); only the grunt is conditional on connecting.
  gunshot(ctx, t0) {
    _sfxPlaySample(ctx, t0, "gunshot", 1);
  },
  // Sci-fi energy weapon (laser/plasma/blaster) -- a fast descending
  // pitch sweep instead of a percussive crack, so it reads as a distinct
  // weapon type from both a firearm and a bowstring. No free realistic
  // sample was needed/searched for -- this is a deliberately synthetic
  // sound to begin with.
  energy(ctx, t0) {
    _sfxTone(ctx, t0, { freq: 3200, endFreq: 260, type: "sawtooth", duration: 0.1, gain: 0.5 });
    _sfxNoiseBurst(ctx, t0 + 0.02, { duration: 0.07, filterType: "highpass", freq: 4000, gain: 0.25 });
  },
};

function _sfxPunchWhiff(ctx, t0) {
  _sfxNoiseBurst(ctx, t0, { duration: 0.1, filterType: "bandpass", freq: 900, endFreq: 500, Q: 1, gain: 0.28 });
}

function _sfxMiss(ctx, t0, category) {
  if (category === "slash") { _sfxSlashWhoosh(ctx, t0); return; }
  if (category === "gunshot") { _sfxPlaySample(ctx, t0, "gunshot", 1); return; }
  if (category === "ranged") { _sfxPlaySample(ctx, t0, "bow", 1); return; }
  if (category === "punch") { _sfxPunchWhiff(ctx, t0); return; }
  if (category === "energy") {
    _sfxNoiseBurst(ctx, t0, { duration: 0.22, filterType: "bandpass", freq: 2800, endFreq: 1400, Q: 0.6, gain: 0.4 }); // shot whistling past
    return;
  }
  _sfxNoiseBurst(ctx, t0, { duration: 0.18, filterType: "bandpass", freq: 1600, Q: 0.7, gain: 0.32 });
}

function _sfxCritSting(ctx, t0) {
  _sfxTone(ctx, t0, { freq: 1200, endFreq: 2400, type: "square", duration: 0.08, gain: 0.3 });
}

function _sfxFumble(ctx, t0) {
  _sfxTone(ctx, t0, { freq: 300, endFreq: 90, type: "sawtooth", duration: 0.3, gain: 0.45 });
  _sfxNoiseBurst(ctx, t0 + 0.05, { duration: 0.15, filterType: "lowpass", freq: 400, gain: 0.3 });
}

// Blade weapons that D&D's own damage_type files as "piercing" (a rapier's
// thrust, a dagger's stab) rather than "slashing" -- per an explicit user
// request that swords AND knives both sound like a slash, this pulls them
// out of the generic `pierce` bucket (a spear/javelin/arrow thrust, which
// stays as-is) and into `slash`.
const _BLADE_WEAPON_RE = /\b(dagger|knife|sword|rapier|saber|sabre|cutlass|kris|stiletto)\b/i;

function _combatSfxCategory(r) {
  // weapon_name is null for an unarmed strike -- damage_type alone can't
  // tell a punch from a mace hit, since 5e gives both "bludgeoning".
  if (!r.weapon && !r.weapon_ranged) return "punch";
  if (r.damage_type === "ballistic") return "gunshot";
  if (r.damage_type === "energy") return "energy";
  if (r.weapon_ranged) return "ranged";
  if (r.damage_type === "slashing") return "slash";
  if (r.damage_type === "piercing" && _BLADE_WEAPON_RE.test(r.weapon || "")) return "slash";
  if (r.damage_type === "piercing") return "pierce";
  return "blunt";
}

function playCombatSound(r) {
  const ctx = _ttsCtx();
  if (!ctx) return;
  try { ctx.resume(); } catch { /* best-effort */ }
  const t0 = ctx.currentTime + 0.02;
  const category = _combatSfxCategory(r);
  try {
    if (r.fumble) { _sfxFumble(ctx, t0); return; }
    if (r.hit === false) { _sfxMiss(ctx, t0, category); return; }
    // A hit function MAY return how long (seconds after t0) its own
    // impact takes to actually land (slash's swing-then-clash sequence);
    // the grunt and crit-sting wait for that instead of a fixed guess.
    const impactDelay = _sfxHitByCategory[category](ctx, t0) || 0.09;
    _sfxGrunt(ctx, t0 + impactDelay);   // the target reacting to a landed hit, any weapon
    if (r.critical) _sfxCritSting(ctx, t0 + impactDelay - 0.04);
  } catch { /* Web Audio glitch -- never let a sound effect break combat */ }
}

// Only the acting client's OWN character's attacks get a sound -- not other
// party members' and not NPCs' (r.actor_type is "player" for any human
// player's character, so this is filtered to state.character by name, the
// same identity check used elsewhere for "is this event about me").
// Several attacks in one action (e.g. Extra Attack) are staggered slightly
// so they're heard as distinct swings rather than one overlapped blur.
function playCombatSoundsForRolls(rolls) {
  if (!(tts.available && tts.autoread)) return;
  if (!Array.isArray(rolls) || !rolls.length) return;
  const mine = rolls.filter(r => r.actor_type === "player" && r.actor === state.character?.name);
  mine.forEach((r, i) => setTimeout(() => playCombatSound(r), i * 180));
}

function _diceRowHtml(r) {
  const npc = r.actor_type === "npc";
  const arrow = r.target ? ` &rarr; ${esc(String(r.target).split(" ")[0])}` : "";
  const weapon = r.weapon ? ` <span class="dr-sub">(${esc(r.weapon)})</span>` : "";
  const mod = (r.attack_mod || 0) >= 0 ? `+${r.attack_mod || 0}` : `${r.attack_mod}`;
  const atk = `d20 ${r.d20} ${mod} = ${r.attack_total} vs AC ${r.vs_ac}`;
  let outcome, dmg = "";
  if (r.fumble) {
    outcome = `<span class="dr-miss">FUMBLE</span>`;
  } else if (r.hit === false) {
    outcome = `<span class="dr-miss">MISS</span>`;
  } else {
    outcome = r.critical ? `<span class="dr-crit">CRIT</span>` : `<span class="dr-hit">HIT</span>`;
    const rolls = (r.damage_rolls || []).join(", ");
    const bonus = (r.damage_bonus || 0) !== 0 ? ` ${r.damage_bonus > 0 ? "+" : "-"} ${Math.abs(r.damage_bonus)}` : "";
    const dice = r.damage_dice ? `${esc(r.damage_dice)} [${rolls}]${bonus}` : `[${rolls}]${bonus}`;
    const reduced = (r.damage_before_reduction != null && r.damage_before_reduction !== r.damage)
      ? ` <span class="dr-sub">(${r.damage_before_reduction} before resistance)</span>` : "";
    dmg = ` &nbsp;·&nbsp; <span class="dr-dmg">${dice} = ${r.damage} dmg</span>${reduced}`
        + ` <span class="dr-sub">${r.target_hp_before}&rarr;${r.target_hp_after} HP</span>`;
  }
  return `<span class="dr-actor">${esc(String(r.actor).split(" ")[0])}</span>${arrow}${weapon} `
       + `&nbsp;·&nbsp; ${atk} &nbsp;·&nbsp; ${outcome}${dmg}`;
}

function appendDiceRows(rolls) {
  if (!Array.isArray(rolls) || !rolls.length) return;
  const rows = $("combat-dice-log-rows");
  if (!rows) return;
  for (const r of rolls) {
    const div = document.createElement("div");
    div.className = `dice-row${r.actor_type === "npc" ? " dr-npc" : ""}`;
    div.innerHTML = _diceRowHtml(r);
    rows.appendChild(div);
  }
  rows.scrollTop = rows.scrollHeight;
}

// Called whenever a character is (re)selected -- including every reconnect,
// since claims go stale after 45s and the player has to re-pick themselves
// from the character modal. Without this, a fight already active server-side
// (e.g. an on-enter ambush the player was mid-turn in when the tab closed)
// left the client showing "Start Combat" with no tracker at all: /move kept
// correctly refusing to let them leave, but nothing on screen explained why
// -- indistinguishable from the game being stuck.
async function resumeActiveCombat() {
  try {
    const encounter = await get(`/api/combat/active/${state.session.id}`);
    _resetAutobattle(encounter);
    combatState.encounter = encounter;
    renderCombatTracker(encounter);
  } catch {
    // No active encounter for this session -- the normal case.
    combatState.encounter = null;
    _showCombatStart();
  }
}

// In a fight myself, not merely watching one go on.
function inCombat() {
  const e = combatState.encounter;
  return !!e && !e.is_over && e.combatants.some(c => c.combatant_id === `player_${state.character?.id}`);
}

async function joinCombat() {
  if (!combatState.encounter || !state.character) return;
  try {
    combatState.encounter = await post(`/api/combat/${combatState.encounter.encounter_id}/join`,
      { character_id: state.character.id, client_id: state.clientId });
    renderCombatTracker(combatState.encounter);
    addSystem(`${state.character.name} joins the fight.`);
  } catch (err) {
    addSystem(err.message);
  }
}

// With several players a fight moves without this tab doing anything: fetch it while one is on, or may start.
async function syncSharedCombat() {
  if (!state.session || combatState.streaming || state.streaming) return;
  if (!combatState.encounter && state.partyNames.length < 2) return;
  let encounter = null;
  try {
    encounter = await get(`/api/combat/active/${state.session.id}`);
  } catch (err) {
    if (!/No active encounter/i.test(err.message)) return;
  }
  // Redraw when the fight changes, and when I move: that decides whether I may join it.
  const seen = JSON.stringify([encounter, state.character?.current_location]);
  if (combatState.streaming || seen === combatState.seen) return;
  combatState.seen = seen;
  const over = !encounter;
  combatState.encounter = encounter;
  renderCombatTracker(encounter);
  if (over) await refreshCharacter();
}

async function openCombatModal() {
  if (!state.campaign) { addSystem("Select a campaign first."); return; }
  if (!state.character) { addSystem("Select a character first."); return; }
  if (state.character.hp <= 0) {
    // Backend rejects this too (CombatManager.start/start_from_bestiary),
    // but catching it here means the player never even sees the picker
    // for a fight they can't actually start.
    addSystem(`${state.character.name} is unconscious (0 HP) and cannot start a fight. Rest or get healed first.`);
    return;
  }
  // Same reasoning: CombatManager._raise_if_no_combat_location rejects
  // this server-side too (e.g. the universal trading post), but checking
  // here means the player never sees the picker for a fight the current
  // location refuses outright.
  const here = await get(
    `/api/world/${state.campaign.id}/locations/${state.character.current_location}`
  ).catch(() => null);
  if (here?.state?.no_combat) {
    addSystem(`Combat cannot happen here -- ${here.name} is neutral ground.`);
    return;
  }
  const modal = $("combat-modal");
  const list  = $("combat-npc-list");
  list.innerHTML = "<p style='color:var(--text-muted);font-size:12px'>Loading NPCs…</p>";
  modal.classList.remove("hidden");
  try {
    // NPCs actually present at the player's own location -- was
    // previously every NPC in the whole campaign regardless of where
    // they are, which let you "fight" a king sitting in the throne room
    // while standing in the tavern. Bestiary monsters tied to a location's
    // scripted `encounters:` block (e.g. a hidden wraith ambush) still
    // won't appear here -- they don't exist as an NPC row until that
    // location's own on_enter trigger fires; this picker only ever lists
    // persistent, already-present NPCs, not upcoming scripted encounters.
    const npcs = await get(`/api/world/${state.campaign.id}/locations/${state.character.current_location}/npcs?character_id=${state.character.id}`).catch(() => []);
    list.innerHTML = "";
    // pending_combatant rows have no NPC id -- they're fought via Begin
    // Encounter, not hand-picked here.
    const living = npcs.filter(n => n.is_alive && !n.pending_combatant);
    if (!living.length) { list.innerHTML = "<p style='color:var(--text-muted)'>No living NPCs here to fight.</p>"; return; }
    living.forEach(npc => {
      const label = document.createElement("label");
      label.style.cssText = "display:flex;align-items:center;gap:8px;padding:6px 0;font-size:13px;cursor:pointer;border-bottom:1px solid var(--border)";
      label.innerHTML = `<input type="checkbox" data-npc-id="${npc.id}" style="accent-color:var(--red)"${npc.fight_settled ? " disabled" : ""}>
        <span><b>${esc(npc.name)}</b>${npc.fight_settled ? " <i>(settled without a fight)</i>" : ""} &nbsp;<span style="color:var(--text-muted);font-size:11px">CR ${esc(npc.challenge_rating || '0')} · ${esc(npc.race)}</span></span>
        <span style="margin-left:auto;font-size:11px;color:var(--green)">HP ${npc.hp}/${npc.max_hp}</span>`;
      list.appendChild(label);
    });
  } catch (err) {
    list.innerHTML = `<p style='color:var(--red)'>Error: ${esc(err.message)}</p>`;
  }
}

async function confirmStartCombat() {
  if (!state.session || !state.character) { addSystem("Need an active session and character."); return; }
  const checked = [...document.querySelectorAll("#combat-npc-list input[type=checkbox]:checked")];
  if (!checked.length) { alert("Select at least one enemy."); return; }
  const npc_ids = checked.map(el => parseInt(el.dataset.npcId));
  $("combat-modal").classList.add("hidden");

  try {
    const encounter = await post("/api/combat/start", {
      session_id: state.session.id,
      campaign_id: state.campaign.id,
      character_id: state.character.id,
      enemy_npc_ids: npc_ids,
    });
    _resetAutobattle(encounter);
    clearDiceLog();
    combatState.encounter = encounter;
    addSystem("⚔ Combat begins! Roll for initiative…");
    // If an NPC won initiative, their turn (and any further consecutive
    // NPC turns) already happened server-side -- otherwise the encounter
    // would start stuck on a turn the player can never take. Show what
    // happened deterministically rather than leaving an HP change
    // unexplained.
    (encounter.leading_npc_hints || []).forEach(line => addSystem(`⚔ ${line}`));
    await handleRespawnedPlayers(encounter.respawned_players);
    handleRespawnChoicePending(encounter.respawn_choice_pending);
    renderCombatTracker(encounter);
    appendDiceRows(encounter.rolls);
    playCombatSoundsForRolls(encounter.rolls);
  } catch (err) {
    addSystem(`Combat error: ${err.message}`);
  }
}

let _trackerShowedFight = false;

function renderCombatTracker(encounter) {
  if (!!encounter !== _trackerShowedFight) {       // a fight began or ended: portraits may change with it
    _trackerShowedFight = !!encounter;
    loadPartyInRoom();
  }
  if (!encounter) {
    $("combat-tracker").classList.add("hidden");
    _showCombatStart();
    $("combat-flee-btn").style.display = "none";
    _resetAutobattle();
    return;
  }

  $("combat-tracker").classList.remove("hidden");
  $("combat-start-btn").style.display = "none";
  $("combat-flee-btn").style.display = "";
  $("combat-round-label").textContent = `Round ${encounter.round_number}`;
  $("combat-turn-label").textContent  = encounter.current_turn_name
    ? `${encounter.current_turn_name}'s Turn` : "—";

  // Initiative chips
  const list = $("combat-initiative-list");
  list.innerHTML = "";
  encounter.initiative_order.forEach(cid => {
    const c = encounter.combatants.find(x => x.combatant_id === cid);
    if (!c) return;
    const chip = document.createElement("div");
    const isActive = cid === encounter.current_turn;
    const hpPct = c.max_hp > 0 ? (c.hp / c.max_hp) * 100 : 0;
    chip.className = `combatant-chip${c.combatant_type === "npc" ? " npc-chip" : ""}${isActive ? " active-turn" : ""}${!c.is_alive ? " dead" : ""}`;
    chip.innerHTML = `
      <span class="chip-init">init ${c.initiative}</span>
      <span class="chip-name" title="${esc(c.name)}">${esc(c.name.length > 11 ? c.name.slice(0, 10) + "…" : c.name)}</span>
      <span class="chip-hp${hpPct <= 25 ? " crit" : hpPct <= 50 ? " low" : ""}">${c.hp}/${c.max_hp}</span>
    `;
    list.appendChild(chip);
  });

  // A fight I am not in: offer to join it if I am where it is.
  const inIt = encounter.combatants.some(c => c.combatant_id === `player_${state.character?.id}`);
  const joinBtn = $("combat-join-btn");
  joinBtn.classList.toggle("hidden", inIt);
  joinBtn.disabled = !!encounter.location && encounter.location !== state.character?.current_location;
  joinBtn.textContent = joinBtn.disabled ? "Go where the fight is to join it" : "Join the fight";
  if (!inIt) $("combat-flee-btn").style.display = "none";

  // Actions panel
  const isPlayerTurn = encounter.current_turn === `player_${state.character?.id}`;     // mine, not just a player's
  $("combat-actions").classList.toggle("hidden", !isPlayerTurn || combatState.streaming);
  fillCombatSystems();
  $("combat-waiting").classList.toggle("hidden", isPlayerTurn || combatState.streaming || encounter.is_over);
  $("combat-waiting").textContent = String(encounter.current_turn).startsWith("player_")
    ? `Waiting for ${encounter.current_turn_name}…` : "Enemies acting…";

  // Populate target dropdown, strongest (by challenge rating) first.
  const sel = $("combat-target-select");
  const previousTarget = sel.value;
  const aliveEnemies = encounter.combatants
    .filter(c => c.combatant_type === "npc" && c.is_alive)
    .sort((a, b) => _crValue(b.cr) - _crValue(a.cr));

  sel.innerHTML = "<option value=''>Select target…</option>";
  aliveEnemies.forEach(c => {
    const opt = document.createElement("option");
    opt.value = c.combatant_id;
    opt.textContent = `${c.name} (HP ${c.hp}/${c.max_hp})`;
    sel.appendChild(opt);
  });

  // The others in the fight, for Help and for giving someone a potion.
  const allies = encounter.combatants
    .filter(c => c.combatant_type === "player" && c.combatant_id !== `player_${state.character?.id}`);
  allies.forEach(c => {
    const opt = document.createElement("option");
    opt.value = c.combatant_id;
    opt.textContent = `${c.name}, ally (HP ${c.hp}/${c.max_hp})`;
    sel.appendChild(opt);
  });
  $("combat-help-btn").classList.toggle("hidden", !allies.length);

  // Keep whatever the player already had targeted if it's still alive --
  // this runs on every streamed state update during a turn, not just once,
  // so re-defaulting every time would keep yanking a deliberately-chosen
  // (e.g. nearly-dead) target back to the strongest enemy mid-decision.
  // Only fall back to auto-picking the strongest when there's no valid
  // selection to preserve (combat just started, or the prior target died).
  if (previousTarget && [...aliveEnemies, ...allies].some(c => c.combatant_id === previousTarget)) {
    sel.value = previousTarget;
  } else if (aliveEnemies.length) {
    sel.value = aliveEnemies[0].combatant_id;
  }

  populateCombatItemSelect();
  _syncDiceLogToggle();
  _maybeAutobattleAttack();
}

// Populates the "Use Item" dropdown from the character's actual
// inventory (PHASES.md Phase 40) -- fire-and-forget from
// renderCombatTracker rather than making that function async, since most
// items have nothing to do with combat and this only matters when the
// player actually picks one. The server (not this list) decides whether
// a given item does anything against the selected target.
async function populateCombatItemSelect() {
  const sel = $("combat-item-select");
  if (!sel) return;
  if (!state.character) { sel.innerHTML = "<option value=''>Select item…</option>"; return; }
  const items = await get(`/api/items/owner/player/${state.character.id}`).catch(() => []);
  // Build the whole option list before touching the DOM, and replace it in
  // one assignment at the end -- renderCombatTracker calls this from
  // several places during a single action (once per streamed state
  // update, then again when the stream finishes), each an independent,
  // un-awaited async fetch. The previous clear-then-await-then-append
  // shape let two overlapping calls interleave: call A's fetch resolving
  // after call B had already cleared and re-populated the dropdown
  // doubled every item, weapons included -- confirmed real. A single
  // innerHTML replacement means whichever call's fetch resolves last just
  // overwrites the dropdown wholesale with its own complete list.
  const options = ["<option value=''>Select item…</option>"];
  for (const it of items) {
    options.push(`<option value="${it.id}">${esc(it.name)}${it.quantity > 1 ? ` (x${it.quantity})` : ""}</option>`);
  }
  sel.innerHTML = options.join("");
}

async function sendCombatAction(actionType) {
  if (combatState.streaming || !combatState.encounter || !state.character) return;
  combatState.streaming = true;

  // "Subdue, don't kill" is a standing intent, not its own action -- a
  // plain Attack becomes a nonlethal one while the box is ticked.
  if (actionType === "attack" && $("combat-nonlethal-toggle")?.checked) {
    actionType = "attack_nonlethal";
  // "Two-weapon attack" is the same kind of standing intent, but mutually
  // exclusive with nonlethal (action_type is one string) -- nonlethal wins
  // if somehow both are ticked, since a subdue strike matters more than an
  // extra swing. Safe to send even with no off-hand weapon equipped: the
  // backend (CombatManager._execute_action) just no-ops the extra swing.
  } else if (actionType === "attack" && $("combat-dual-wield-toggle")?.checked) {
    actionType = "attack_dual";
  }

  const target_id  = $("combat-target-select").value || null;
  const weapon_dice = $("combat-weapon-dice").value.trim() || null;
  const item_id = actionType === "use_item"
    ? (parseInt($("combat-item-select").value, 10) || null) : null;
  if (actionType === "use_item" && !item_id) {
    alert("Select an item first.");
    return;
  }
  const power_id = actionType === "power" ? ($("combat-power-select").value || null) : null;
  if (actionType === "power" && !power_id) {
    alert("Select a system first.");
    return;
  }

  $("combat-actions").classList.add("hidden");
  $("combat-waiting").classList.remove("hidden");

  const encId = combatState.encounter.encounter_id;
  const div = document.createElement("div");
  div.className = "msg msg-dm cursor-blink";
  div.textContent = "";
  $("chat-log").appendChild(div);

  try {
    const body = JSON.stringify({
      character_id: state.character.id,
      client_id: state.clientId,
      action_type: actionType,
      target_id,
      weapon_dice,
      item_id,
      power_id,
    });
    const res = await fetch(`/api/combat/${encId}/action`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
    });
    if (!res.ok) {
      // fetch() only rejects on a network failure, never on an HTTP error
      // status -- a rejected action (e.g. "It is not the player's turn",
      // returned as a plain 400 JSON body, not an SSE stream) previously
      // fell straight into the reader loop below, which found no "data: "
      // lines to parse and left the already-created blank Narrator div
      // sitting there forever with no explanation. Confirmed live: three
      // separate rejected attacks left three permanently blank bubbles.
      const err = await res.json().catch(() => ({}));
      div.remove();
      addSystem(`Combat error: ${err.detail || res.statusText}`);
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "", fullText = "";
    let debugTranslation = null;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const payload = line.slice(6).trim();
        if (payload === "[DONE]") { div.classList.remove("cursor-blink"); break; }
        try {
          const data = JSON.parse(payload);
          if (data.status) { div.textContent = _statusLabel(data.status); $("chat-log").scrollTop = $("chat-log").scrollHeight; }
          if (data.text) { fullText += data.text; div.textContent = fullText; $("chat-log").scrollTop = $("chat-log").scrollHeight; }
          if (data.debug_translation) {
            debugTranslation = { ...debugTranslation, ...data.debug_translation };
          }
          if (data.state_update) {
            const su = data.state_update;
            if (su.state) { combatState.encounter = su.state; renderCombatTracker(su.state); }
            appendDiceRows(su.rolls);
            playCombatSoundsForRolls(su.rolls);
            if (!su.combat_over && su.state && !su.state.combatants.some(c => c.combatant_id === `player_${state.character?.id}`)) {
              addSystem("⚔ You break off from the fight. The others fight on.");
              refreshCharacter();
            }
            if (su.level_up) {
              $("levelup-detail").textContent = `You gained ${su.xp_gained} XP and reached a new level!`;
              $("levelup-xp").textContent = `Total XP: ${su.xp_gained} earned this encounter`;
              $("levelup-modal").classList.remove("hidden");
            }
            if (Array.isArray(su.quests_failed) && su.quests_failed.length > 0) {
              // Guaranteed visible regardless of what the LLM's narration
              // chose to mention -- a quest whose only giver just died
              // must be an obvious, not silent, dead end.
              su.quests_failed.forEach(line => addSystem(`💀 ${line}`));
              get(`/api/quests/campaign/${state.campaign.id}`)
                .then(quests => { state.quests = quests; renderQuests(quests); })
                .catch(() => {});
            }
            if (su.combat_over) {
              const msg =
                su.victor === "players"    ? "Victory! The enemies are defeated." :
                su.victor === "disengaged" ? "You break off from the fight. The way out is clear." :
                                             "Defeat… the party has fallen.";
              addSystem(`⚔ ${msg}`);
              combatState.encounter = null;
              renderCombatTracker(null);
              // Block here, before any of the refreshes/relocations below
              // (including a defeat's own respawn teleport and a win's
              // possible quest-stage-driven chapter transition) -- the
              // player needs to actually register the result before the
              // scene moves on out from under them.
              if (su.victor === "players" || su.victor === "enemies") {
                await showCombatResultModal(su.victor);
              }
              await refreshCharacter();
              await _reloadInventory();  // spent ammunition is written back on combat end
              // A win (or a loss/flee, via the reopen-on-loss fix) can
              // resolve/reopen a mandatory encounter and advance or
              // unblock a quest stage server-side -- confirmed real: the
              // quest panel kept showing "Pursue the fleeing creature
              // through the palace corridors" as the current stage after
              // the wraith was already defeated and the stage was marked
              // completed server-side. Same gap as Attempt Diplomacy's
              // fix above (a plain combat-action stream, not
              // streamDmResponse, so none of an ordinary turn's panel
              // refreshes ever ran here either).
              await refreshQuests();
              await refreshStoryProgress();
              await refreshObjectiveBadge();
              await loadPartyInRoom();
            }
            await handleRespawnedPlayers(su.respawned_players, su.respawn_location_name);
            handleRespawnChoicePending(su.respawn_choice_pending);
          }
        } catch { /* partial JSON */ }
      }
    }
    div.classList.remove("cursor-blink");
    if (debugTranslation) appendDebugTranslationLink(div, debugTranslation);
    $("chat-log").scrollTop = $("chat-log").scrollHeight;
    if (combatState.encounter && !combatState.encounter.is_over) {
      renderCombatTracker(combatState.encounter);
    }
    await refreshCharacter();
    await _reloadInventory();  // keep the ammo readout current as rounds are spent
  } catch (err) {
    addSystem(`Combat error: ${err.message}`);
    div.classList.remove("cursor-blink");
  } finally {
    combatState.streaming = false;
    $("combat-waiting").classList.add("hidden");
  }
  // Autobattle's next swing, if it's still on and still this character's
  // turn. Deliberately outside the finally block, not inside it -- the
  // renderCombatTracker calls above run while combatState.streaming is
  // still true (sendCombatAction's own re-entrancy guard would just no-op
  // a call made then), so this only actually continues the chain once
  // streaming has genuinely been reset to false.
  _maybeAutobattleAttack();
}

// ── Combat result modal ──────────────────────────────────────────────────────
// Resolves once the player clicks OK. showChapterTransition() checks this
// (see its own guard) and holds off if it's pending -- a quest-stage
// completion can chain a win straight into a chapter transition/teleport,
// and the result needs its own acknowledgment moment first.
let _combatResultResolve = null;
let combatResultPending = null;

function showCombatResultModal(victor) {
  const titleEl = $("combat-result-title");
  if (victor === "players") {
    titleEl.textContent = "You were victorious!";
    titleEl.style.color = "var(--green)";
  } else {
    titleEl.textContent = "You have been defeated.";
    titleEl.style.color = "var(--red)";
  }
  $("combat-result-modal").classList.remove("hidden");
  combatResultPending = new Promise(resolve => { _combatResultResolve = resolve; });
  return combatResultPending;
}

function dismissCombatResult() {
  $("combat-result-modal").classList.add("hidden");
  const resolve = _combatResultResolve;
  _combatResultResolve = null;
  combatResultPending = null;
  if (resolve) resolve();
}

async function endCombat() {
  if (!combatState.encounter) return;
  if (!confirm("End the current combat encounter?")) return;
  try {
    await post(`/api/combat/${combatState.encounter.encounter_id}/end`,
      { character_id: state.character?.id || 0 });
    addSystem("Combat ended.");
  } catch (err) {
    addSystem(`Error ending combat: ${err.message}`);
  } finally {
    combatState.encounter = null;
    renderCombatTracker(null);
  }
}

// ── Spell system ─────────────────────────────────────────────────────────────
function _ordinal(n) {
  return ["1st","2nd","3rd","4th","5th","6th","7th","8th","9th"][n-1] || `${n}th`;
}

async function loadSpells() {
  if (!state.character) return;
  try {
    const data = await get(`/api/characters/${state.character.id}/spells`).catch(() => null);
    if (data) renderSpellSlots(data);
  } catch { /* non-fatal */ }
}

function renderSpellSlots(data) {
  const xpEl    = $("spell-xp");
  const slotsEl = $("spell-slots");
  const knownEl = $("spell-known");

  // XP line
  if (data.xp !== undefined) {
    const next = data.xp_to_next_level;
    xpEl.textContent = next > 0
      ? `XP: ${data.xp} · ${next} to next level`
      : `XP: ${data.xp} · Max level`;
  }

  // Slot pips
  slotsEl.innerHTML = "";
  if (!data.is_caster) {
    slotsEl.innerHTML = "<span style='color:var(--text-muted);font-size:11px'>Non-caster</span>";
  } else {
    const remaining = (data.spell_state || {}).remaining_slots || [];
    const maxSlots  = (data.spell_state || {}).max_slots || [];
    let anySlots = false;
    remaining.forEach((rem, i) => {
      const max = maxSlots[i] || 0;
      if (max === 0) return;
      anySlots = true;
      const row   = document.createElement("div");
      row.className = "spell-level-row";
      const lbl   = document.createElement("span");
      lbl.className = "spell-level-label";
      lbl.textContent = _ordinal(i + 1);
      const grp   = document.createElement("div");
      grp.className = "pip-group";
      for (let p = 0; p < max; p++) {
        const pip = document.createElement("span");
        pip.className = "pip" + (p >= rem ? " spent" : "");
        grp.appendChild(pip);
      }
      row.appendChild(lbl);
      row.appendChild(grp);
      slotsEl.appendChild(row);
    });
    if (!anySlots) {
      slotsEl.innerHTML = "<span style='color:var(--text-muted);font-size:11px'>No slots at this level</span>";
    }
  }

  // Known spells list
  knownEl.innerHTML = "";
  const known = (data.spell_state || {}).known || [];
  if (known.length > 0) {
    const hdr = document.createElement("div");
    hdr.style.cssText = "font-size:10px;color:var(--text-muted);text-transform:uppercase;letter-spacing:.05em;margin:8px 0 4px";
    hdr.textContent = "Known Spells";
    knownEl.appendChild(hdr);
    known.forEach(name => {
      const div = document.createElement("div");
      div.className = "spell-known-item";
      div.textContent = name;
      knownEl.appendChild(div);
    });
  }

  // Cantrips
  const cantrips = (data.spell_state || {}).cantrips || [];
  if (cantrips.length > 0) {
    const hdr = document.createElement("div");
    hdr.style.cssText = "font-size:10px;color:var(--text-muted);text-transform:uppercase;letter-spacing:.05em;margin:8px 0 4px";
    hdr.textContent = "Cantrips";
    knownEl.appendChild(hdr);
    cantrips.forEach(name => {
      const div = document.createElement("div");
      div.className = "spell-known-item";
      div.innerHTML = `${esc(name)} <span class="slvl">cantrip</span>`;
      knownEl.appendChild(div);
    });
  }
}

// Long rest requested from the action row (the "Rest" button, or typing
// "rest" / "long rest"). Only surfaced for non-fantasy campaigns, where the
// Spells tab -- which holds the normal Rest buttons -- is hidden.
async function requestLongRest() {
  if (!state.session || !state.character) { addSystem("No active character."); return; }
  if (inCombat()) {
    addSystem("You can't take a long rest during combat.");
    return;
  }
  if (state.character.hp >= state.character.max_hp) {
    addSystem("You're already at full health.");
    return;
  }
  if (!confirm("Take a long rest? This represents several hours of downtime and restores all HP.")) return;
  addPlayerMsg("long rest");
  await takeRest("long");
}

async function takeRest(restType) {
  if (!state.character) { addSystem("No character selected."); return; }
  if (inCombat()) {
    addSystem("You can't rest during combat.");
    return;
  }
  try {
    const result = await post(`/api/characters/${state.character.id}/rest/${restType}`, {});
    addSystem(result.message || `${restType === "long" ? "Long" : "Short"} rest taken.`);
    await Promise.all([refreshCharacter(), loadSpells(), refreshRestButtons()]);
  } catch (err) {
    // A story-mode "already rested this chapter" rejection is a rule, not
    // an error -- surface the server's sentence plainly.
    addSystem(err.message || "Rest failed.");
    refreshRestButtons();
  }
}

// Story-mode limits the LONG rest to once per chapter (it heals to full
// and there's no in-world day clock). Short rest stays enabled -- it
// restores spell slots, not HP, so there's nothing to abuse. No-op for a
// campaign with no chapters (long_available stays true).
async function refreshRestButtons() {
  if (!state.character) return;
  let s;
  try {
    s = await get(`/api/characters/${state.character.id}/rest-status`);
  } catch { return; }
  const lb = $("long-rest-btn");
  if (lb) {
    lb.disabled = !s.long_available;
    lb.title = s.long_available
      ? ""
      : "Long rest already taken this chapter — the story has to move forward first.";
  }
  const rb = $("action-rest-btn");
  if (rb) {
    rb.disabled = !s.long_available;
    rb.title = s.long_available
      ? "Take a long rest to recover all HP (out of combat only)"
      : "Long rest already taken this chapter — the story has to move forward first.";
  }
}

// Story-mode chapter transition (app/world/chapters.py) -- a blocking
// modal, not a passive banner: the story just moved forward (and may
// have relocated the acting character to a new scene entirely, see
// app/world/story_progress.py's advance_story), so the player needs an
// explicit acknowledgment moment before continuing, the same way a
// level-up does. mine is true only for the client whose OWN character
// was actually relocated -- see the chapter_transition case in
// handlePartyEvent for why every OTHER connected client still sees the
// chapter announcement but not the location-specific line/refresh.
// continueStory() now shows this modal directly from its own API response
// (see its own comment) instead of only waiting on this same event
// broadcast server-side. For the acting client that means both fire --
// its direct call, moments later the broadcast too. Skip the redundant
// second one (same character, same chapter, within a few seconds) so it
// doesn't restart the narration mid-read; a real second transition to the
// same chapter name that fast is not a real scenario in this game.
let _lastChapterTransitionShown = null;

function showChapterTransition(ev, mine) {
  // A win/loss that just fired this same beat server-side may still be
  // waiting on its own OK click (combatResultPending, set in
  // showCombatResultModal above) -- hold the teleport until that's
  // acknowledged instead of stacking it on top or racing it.
  if (combatResultPending) {
    combatResultPending.then(() => showChapterTransition(ev, mine));
    return;
  }
  // The reply that finished the step may still be on its way or being read aloud. The pop-up covers it and reads its own
  // note, which silenced the character's line, so wait for the reading to end (Stop ends the wait; 2 minutes at most).
  const reading = state.ttsReader;
  if (mine && reading && !reading.audioDone && !reading.cancelled
      && Date.now() - (ev._heldSince ??= Date.now()) < _NPC_HOLD_MAX_MS) {
    setTimeout(() => showChapterTransition(ev, mine), 400);
    return;
  }
  const dupKey = `${ev.character_id}:${ev.chapter}`;
  const now = Date.now();
  if (_lastChapterTransitionShown
      && _lastChapterTransitionShown.key === dupKey
      && now - _lastChapterTransitionShown.at < 5000) {
    return;
  }
  _lastChapterTransitionShown = { key: dupKey, at: now };
  const title = ev.index != null && ev.total
    ? `Chapter ${ev.index + 1} of ${ev.total}`
    : "A new chapter begins";
  $("chapter-transition-title").textContent = `${title}: ${ev.chapter}`;
  // What happened since the chapter the player was actually in -- an
  // authored, source-grounded note if the campaign has one, else a bare
  // "Chapter N, 'X', passes without you" naming whatever got skipped.
  // Absent entirely for a plain sequential advance (app/world/chapters.py's
  // chapter_transition_note). Shown to every connected client, not just
  // the one who moved -- everyone's story just advanced together.
  const noteEl = $("chapter-transition-note");
  noteEl.textContent = ev.transition_note || "";
  noteEl.hidden = !ev.transition_note;
  // Read the note aloud, with the same word-paced color reveal as ordinary
  // narration, but only for the client whose action actually advanced the
  // chapter -- matching how party-broadcast narration on OTHER clients never
  // gets auto-read either (see startAutoRead()'s callers). Voice is a
  // per-client preference (tts.autoread); everyone still sees the text.
  if (_chapterTransitionReader) { _chapterTransitionReader.cancel(); _chapterTransitionReader = null; }
  _ttsDebug("chapter transition narration gate", {
    mine, hasNote: !!ev.transition_note, available: tts.available, autoread: tts.autoread,
  });
  if (mine && ev.transition_note && tts.available && tts.autoread) {
    if (state.ttsReader) { state.ttsReader.cancel(); state.ttsReader = null; }
    ttsStop();
    _chapterTransitionReader = new AutoReader();
    _chapterTransitionReader.setTarget(noteEl, null);
    _chapterTransitionReader.drive(ev.transition_note, { noControls: true });
  }
  $("chapter-transition-location").textContent =
    mine && ev.location_name
      ? (ev.location_changed === false ? `Your location has not changed. You are still at ${ev.location_name}.`
                                       : `You find yourself at ${ev.location_name}.`)
      : "";
  $("chapter-transition-modal").classList.remove("hidden");
  $("action-input").disabled = true;
  $("send-btn").disabled = true;
  _sceneHeldTo = null;
  setContinueStoryButton(false);  // the scene just advanced
  if (mine) {
    refreshCharacter();
    renderLocationPanel();
    loadPartyInRoom();
    loadLocationLoot();
    refreshRestButtons();  // a new chapter re-arms both rest types
    refreshOpenSidebarTab();  // NPCs/memories/quests here just changed
    // The teleport dropped the player into a brand-new scene with the
    // PREVIOUS room's narration still on screen and no description of where
    // they now are -- a blank-feeling "what do I do?" moment (worse than an
    // ordinary silent arrival, which at least they caused by walking). Hold
    // the action box and, once they dismiss the modal, auto-run the same
    // Look Around pipeline a mandatory on-enter encounter uses -- they get
    // the new room described without having to think to ask.
    if (ev.location_changed === false && ev.location_name) {
      // The new scene starts in the room the player is already standing in: no need to describe it all again.
      _unchangedLocationName = ev.location_name;
    } else {
      setAwaitingLook(true);
      _lookAfterChapterModal = true;
    }
  }
}

let _lookAfterChapterModal = false;
let _unchangedLocationName = null;
let _chapterTransitionReader = null;

// The new objective is normally spoken as part of the room description. When the scene stays in the same room that
// description is skipped, so say the new objective here instead -- shown in the chat and, with narration on, read aloud
// together with the "location has not changed" line.
async function _announceObjectiveAfterStay(stayedLine) {
  let objective = "";
  try {
    const detail = await get(`/api/world/${state.campaign.id}/current-objective`);
    objective = (detail && detail.objective) || "";
  } catch { /* no objective to announce */ }
  const text = [stayedLine, objective ? `Your objective: ${objective}` : ""].filter(Boolean).join("\n\n");
  // Exactly what an ordinary narrated turn does: a Narrator box that, with narration on, is revealed in step with the
  // voice (the cursor follows the words) and then settles into the plain text with Read to me / Stop / Hide under it.
  const log = $("chat-log");
  const div = document.createElement("div");
  div.className = "msg msg-dm cursor-blink";
  div.textContent = "";
  log.appendChild(div);
  const reader = startAutoRead();                  // null unless narration is available and on
  const renderFinal = () => {
    const bar = div.querySelector(".tts-controls");
    div.classList.remove("cursor-blink", "msg-status-pending");
    div.textContent = text;
    if (bar) div.appendChild(bar);
    else attachTtsControls(div, text, reader);
    log.scrollTop = log.scrollHeight;
  };
  if (reader) {
    reader.setTarget(div, log);
    reader.drive(text);
    reader.onRevealDone(renderFinal);
  } else {
    renderFinal();
  }
}

function dismissChapterTransition() {
  if (_chapterTransitionReader) { _chapterTransitionReader.cancel(); _chapterTransitionReader = null; }
  $("chapter-transition-modal").classList.add("hidden");
  if (_unchangedLocationName) {
    const stayed = `Your location has not changed. You are still at ${_unchangedLocationName}.`;
    _unchangedLocationName = null;
    _announceObjectiveAfterStay(stayed);
  }
  if (_lookAfterChapterModal) {
    _lookAfterChapterModal = false;
    // requestLookAgain re-enables the action box itself once the room has
    // actually been shown (setAwaitingLook(false) on success).
    requestLookAgain({ auto: true });
    return;
  }
  // Respect setAwaitingLook's own disable if it independently wants
  // input held right now (e.g. this transition landed right after a
  // move) -- only re-enable if nothing else is claiming that state.
  if (!state.awaitingLook) {
    $("action-input").disabled = false;
    $("send-btn").disabled = false;
  }
}

async function confirmLevelUp() {
  if (!state.character) return;
  $("levelup-modal").classList.add("hidden");
  try {
    const result = await post(`/api/characters/${state.character.id}/levelup`, {});
    addSystem(`You are now level ${result.level}! ${result.hp_gain > 0 ? `+${result.hp_gain} max HP.` : ""}`);
    await Promise.all([refreshCharacter(), loadSpells()]);
  } catch (err) {
    addSystem(`Level up error: ${err.message}`);
  }
}

// ── Right sidebar tabs ────────────────────────────────────────────────────────
let _currentTab = "quests";

// Re-fetch whatever right-sidebar tab is currently open. Several of the
// panels are location- or story-state-scoped (NPCs here, memories here,
// quest checkmarks) and go stale the moment a teleport moves the player or
// completes a beat -- without this the player had to click away to another
// tab and back to see the right contents. Mirrors loadCharacterData's own
// tab-conditional pattern; the closed tabs still refresh lazily when next
// opened, so this only pays for the one panel actually on screen.
function refreshOpenSidebarTab() {
  if (!state.campaign) return;
  if (_currentTab === "quests") refreshQuests();
  else if (_currentTab === "inventory") { _reloadInventory(); loadLocationLoot(); }
  else if (_currentTab === "npcs") loadNPCs();
  else if (_currentTab === "memories") loadMemories();
  else if (_currentTab === "spells" && state.character) loadSpells();
  else if (_currentTab === "suit" && state.campaign) loadSuit();
}

function switchTab(name) {
  document.querySelectorAll(".tab-btn").forEach(b =>
    b.classList.toggle("active", b.getAttribute("onclick").includes(`'${name}'`))
  );
  document.querySelectorAll(".tab-panel").forEach(p =>
    p.classList.toggle("hidden", p.id !== `tab-${name}`)
  );
  _currentTab = name;

  if (name === "npcs" && state.campaign) loadNPCs();
  if (name === "memories" && state.campaign) loadMemories();
  if (name === "spells" && state.character) { loadSpells(); refreshRestButtons(); }
  if (name === "suit" && state.campaign) loadSuit();
}

// ── The suit (powers system: app/world/powers.py) ────────────────────────────────────────────────────────────
// Shown only for a campaign with a `powers:` block. Locked abilities and the hidden Attunement gauge never reach
// this page: the server leaves them out of the response.
async function loadSuit() {
  const btn = $("tab-btn-suit");
  if (!state.campaign || !btn) return;
  const data = await get(`/api/campaigns/${state.campaign.id}/powers`).catch(() => null);
  if (!data || !data.enabled) {
    btn.classList.add("hidden");
    if (_currentTab === "suit") switchTab("quests");
    return;
  }
  btn.classList.remove("hidden");
  btn.textContent = data.tab_name || "Suit";
  state.suit = data;
  renderSuit(data);
  fillCombatSystems();
}

// The Systems row of the YOUR TURN panel: the suit's fighting powers that are seated and online.
function fillCombatSystems() {
  const row = $("combat-systems-row"), sel = $("combat-power-select");
  if (!row || !sel) return;
  const usable = ((state.suit && state.suit.abilities) || []).filter(a => a.combat && a.seated && !a.offline);
  row.classList.toggle("hidden", usable.length === 0);
  const prev = sel.value;
  sel.innerHTML = '<option value="">Select system…</option>' + usable.map(a => {
    const cost = Object.entries(a.cost || {}).map(([k, v]) => `${k} ${v}`).join(", ");
    return `<option value="${esc(a.id)}">${esc(a.name)}${cost ? " (" + esc(cost) + ")" : ""}</option>`;
  }).join("");
  if (usable.some(a => a.id === prev)) sel.value = prev;
}

function _suitBar(label, value, max, extra, fills) {
  const pct = Math.max(0, Math.min(100, max ? (value / max) * 100 : 0));
  const warn = fills ? pct >= 80 : pct <= 25;
  return `<div style="margin:4px 0;font-size:11px">` +
    `<div style="display:flex;justify-content:space-between"><span>${esc(label)}</span>` +
    `<span style="color:var(--text-muted)">${value}/${max}${extra ? " · " + esc(extra) : ""}</span></div>` +
    `<div style="height:6px;border-radius:3px;background:var(--bg-card)">` +
    `<div style="height:6px;border-radius:3px;width:${pct}%;background:${warn ? "var(--red)" : "var(--accent)"}"></div></div></div>`;
}

function renderSuit(data) {
  $("suit-systems").innerHTML = (data.systems || []).map(s =>
    _suitBar(s.name, s.level, s.max, s.status === "healthy" ? "" : s.status + " · " + s.integrity + "%", false)).join("");
  $("suit-pools").innerHTML = (data.pools || []).map(p => _suitBar(p.name, p.value, p.max, "", p.fills)).join("");
  const mods = (data.abilities || []).filter(a => !a.core);
  $("suit-slots").textContent = mods.length ? `Modules seated: ${(data.loadout || []).length} of ${data.slots}` : "";
  $("suit-abilities").innerHTML = (data.abilities || []).map(a => {
    const off = a.offline ? " (offline)" : "";
    const seat = a.core ? "" : `<label style="margin-left:8px;font-size:10px"><input type="checkbox" ${a.seated ? "checked" : ""} ` +
      `onchange="toggleSuitModule('${esc(a.id)}', this.checked)"> seated</label>`;
    const cost = Object.entries(a.cost || {}).map(([k, v]) => `${k} ${v}`).join(", ");
    return `<div style="margin:6px 0;font-size:12px"><button class="btn btn-secondary" style="font-size:11px;padding:3px 10px" ` +
      `${a.offline || !a.seated ? "disabled" : ""} onclick="useSuitAbility('${esc(a.phrase)}')">${esc(a.name)}${off}</button>` +
      `${seat}<div style="color:var(--text-muted);font-size:10px">${esc(a.description || "")}${cost ? " · costs " + esc(cost) : ""}</div></div>`;
  }).join("");
}

function useSuitAbility(phrase) {
  const input = $("action-input");
  if (!input || !phrase) return;
  input.value = phrase;
  sendAction();
}

async function toggleSuitModule(id, on) {
  const cur = await get(`/api/campaigns/${state.campaign.id}/powers`).catch(() => null);
  if (!cur) return;
  let ids = (cur.loadout || []).filter(x => x !== id);
  if (on) ids.push(id);
  try {
    renderSuit(await post(`/api/campaigns/${state.campaign.id}/powers/loadout`, { abilities: ids }));
  } catch (err) {
    addSystem(String(err.message || err));
    loadSuit();
  }
}

// ── NPC browser ───────────────────────────────────────────────────────────────
// Populated by loadNPCs, keyed by id -- lets openNpcInfoModal populate its
// static section instantly from already-fetched data, no second request.
let _npcListCache = {};

async function loadNPCs() {
  if (_holdNpcRefresh("tab")) return;        // see _holdNpcRefresh: not mid-narration
  const el = $("npc-list");
  if (!state.campaign) { el.innerHTML = "<p style='color:var(--text-muted);font-size:12px'>No campaign loaded</p>"; return; }
  if (!el.children.length) el.innerHTML = "<p style='color:var(--text-muted);font-size:12px'>Loading…</p>";   // no flash on a refresh
  try {
    const hereLoc = state.character && state.character.current_location;
    const [npcs, artManifest, , roomNow] = await Promise.all([
      get(`/api/npcs/campaign/${state.campaign.id}?present=true`).catch(() => []),
      _ensureSceneArtManifest(),
      refreshAttitudes(),
      // The same list the "people in the room" panel uses: the single source of truth for who is here now.
      hereLoc ? get(`/api/world/${state.campaign.id}/locations/${hereLoc}/npcs?character_id=${state.character.id}`).catch(() => null) : Promise.resolve(null),
    ]);
    const roomIds = roomNow ? new Set(roomNow.map(n => n.id)) : null;
    el.innerHTML = "";
    if (!npcs.length) { el.innerHTML = "<p style='color:var(--text-muted);font-size:12px'>No NPCs yet</p>"; return; }
    _npcListCache = Object.fromEntries(npcs.map(n => [n.id, n]));
    // Room NPCs first -- reported live: the tab listed the whole campaign
    // roster with no indication of who's actually here right now.
    const here = state.character && state.character.current_location;
    const isHere = n => roomIds ? roomIds.has(n.id) : n.location === here;
    const inRoom = here ? npcs.filter(isHere) : [];
    const rest = here ? npcs.filter(n => !isHere(n)) : npcs;
    [...inRoom, ...rest].forEach(npc => {
      const div = document.createElement("div");
      div.className = "npc-item" + (inRoom.includes(npc) ? " npc-in-room" : "");
      div.style.cursor = "pointer";
      div.onclick = () => openNpcInfoModal(npc.id);
      div.title = "Click for more information";
      const nameClass = npc.is_alive ? "nname" : "nname ndead";
      const npcSubline = [npc.race, npc.npc_class].filter(Boolean).join(" ");
      const hereTag = inRoom.includes(npc) ? ` <span class="quest-badge active">Here</span>` : "";
      const artEntry = _artEntryFor(artManifest, npc.name);
      const avatar = artEntry && artEntry.default
        ? `<img class="npc-item-avatar" src="${_sceneArtUrl(artEntry.default)}" alt="">` : "";
      div.innerHTML = `
        ${avatar}
        <div class="${nameClass}">${npc.is_alive ? attitudeDot(npc.id) : ""}${esc(npc.name)}${hereTag}</div>
        <div class="ninfo">${esc(npcSubline)} · ${esc(npc.faction || "No faction")}</div>
        <div class="ninfo">HP ${npc.hp}/${npc.max_hp} · AC ${npc.armor_class} · ${esc(npc.alignment)}</div>
      `;
      el.appendChild(div);
    });
  } catch (err) {
    el.innerHTML = `<p style='color:var(--red);font-size:12px'>Error: ${esc(err.message)}</p>`;
  }
}

// NPC info popup -- static facts populate instantly from _npcListCache (no
// LLM call); the "Ask a question" box below is a grounded LLM call, same
// pattern as askObjectiveQuestion.
function _isPlaceholder(text) {
  const t = (text || "").trim().toLowerCase();
  return !t || t === "unknown." || t === "unknown";
}

function openNpcInfoModal(npcId) {
  const npc = _npcListCache[npcId];
  if (!npc) return;
  $("npc-info-name").textContent = npc.name;
  $("npc-info-subline").textContent =
    [npc.race, npc.npc_class].filter(Boolean).join(" ") + (npc.faction ? ` · ${npc.faction}` : "");

  // _sceneArtManifest (not re-fetched here -- this modal only opens from
  // an already-populated NPC list/room panel, both of which already
  // ensured it) rather than awaiting, so this can stay a plain sync
  // function like the rest of the modal-population code around it.
  const portrait = $("npc-info-portrait");
  const artEntry = _artEntryFor(_sceneArtManifest, npc.name);
  if (artEntry && artEntry.default) {
    portrait.src = _sceneArtUrl(artEntry.default);
    portrait.classList.remove("hidden");
  } else {
    portrait.classList.add("hidden");
  }

  const facts = [];
  const traits = npc.personality && npc.personality.traits;
  if (!_isPlaceholder(traits)) facts.push(`<p><strong>Personality:</strong> ${esc(traits)}</p>`);
  if (!_isPlaceholder(npc.history)) facts.push(`<p><strong>History:</strong> ${esc(npc.history)}</p>`);
  const realGoals = (npc.goals || []).filter(g => !_isPlaceholder(g));
  if (realGoals.length) facts.push(`<p><strong>Goals:</strong> ${esc(realGoals.join("; "))}</p>`);
  $("npc-info-facts").innerHTML = _npcLocationLine(npc) + (facts.join("")
    || `<p style="color:var(--text-muted)">Nothing more is known about them yet.</p>`);

  $("npc-info-question-input").value = "";
  const answerEl = $("npc-info-answer");
  answerEl.textContent = "";
  answerEl.classList.add("hidden");
  $("npc-info-modal").dataset.npcId = npcId;
  $("npc-info-modal").classList.remove("hidden");
  // Where they are can change while this is open (a scene change moves people): read it fresh now and keep it current.
  _refreshNpcInfoLocation();
  clearInterval(_npcInfoTimer);
  _npcInfoTimer = setInterval(_refreshNpcInfoLocation, 4000);
}

function closeNpcInfoModal() {
  $("npc-info-modal").classList.add("hidden");
  clearInterval(_npcInfoTimer);
  _npcInfoTimer = null;
}

let _npcInfoTimer = null;

// "Currently at: <room>" for the NPC info popup. A dead NPC shows where they were last seen.
function _npcLocationLine(npc) {
  const room = (state.locations || []).find(l => l.location_id === npc.location);
  const name = room ? room.name : (npc.location ? String(npc.location).replace(/^_+/, "").replace(/_/g, " ") : "");
  if (!name) return "";
  const alive = npc.is_alive !== false;
  const here = alive && state.character && npc.location === state.character.current_location;
  return `<p id="npc-info-location"><strong>${alive ? "Currently at" : "Last seen at"}:</strong> ${esc(name)}` +
         `${here ? " (here with you)" : ""}</p>`;
}

async function _refreshNpcInfoLocation() {
  const modal = $("npc-info-modal");
  if (!modal || modal.classList.contains("hidden") || !state.campaign) return;
  const npcId = modal.dataset.npcId;
  if (!npcId) return;
  try {
    const fresh = await get(`/api/npcs/${npcId}`);
    if (modal.classList.contains("hidden") || modal.dataset.npcId !== String(npcId)) return;
    _npcListCache[npcId] = { ..._npcListCache[npcId], ...fresh };
    if (!(state.locations || []).some(l => l.location_id === fresh.location)) await loadLocations();
    const line = _npcLocationLine(_npcListCache[npcId]);
    const cur = $("npc-info-location");
    if (cur) { if (line) cur.outerHTML = line; else cur.remove(); }
    else if (line) $("npc-info-facts").insertAdjacentHTML("afterbegin", line);
  } catch { /* leave what is shown */ }
}

async function askNpcQuestion() {
  if (!state.campaign || !state.character) return;
  const npcId = $("npc-info-modal").dataset.npcId;
  if (!npcId) return;
  const input = $("npc-info-question-input");
  const question = input.value.trim();
  if (!question) return;
  const btn = $("npc-info-question-btn");
  const answerEl = $("npc-info-answer");
  btn.disabled = true;
  btn.textContent = "Asking…";
  answerEl.textContent = "";
  answerEl.classList.add("hidden");
  try {
    const result = await post(`/api/npcs/${npcId}/question`, {
      character_id: state.character.id, question,
    });
    answerEl.textContent = result.answer;
    answerEl.classList.remove("hidden");
    input.value = "";
  } catch (err) {
    answerEl.textContent = `Couldn't get an answer: ${err.message}`;
    answerEl.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Ask";
  }
}

// ── Memory viewer ─────────────────────────────────────────────────────────────
async function loadMemories() {
  const el = $("memory-list");
  if (!state.campaign) { el.innerHTML = "<p style='color:var(--text-muted);font-size:12px'>No campaign loaded</p>"; return; }
  // Memory content is translated through the local model on first load too
  // (see GET /api/campaigns/{id}/memories) -- same reasoning as the
  // Quests panel's loading message in loadCharacterData.
  el.innerHTML = state.campaignLanguage?.translate_output
    ? "<p style='color:var(--text-muted);font-size:12px'>Loading and translating memories… " +
      "(a local model can take a minute or two if it's still loading)</p>"
    : "<p style='color:var(--text-muted);font-size:12px'>Loading…</p>";
  const typeFilter = $("memory-type-filter").value;
  const here = state.character && state.character.current_location;
  const url = `/api/campaigns/${state.campaign.id}/memories?limit=30`
    + (typeFilter ? `&memory_type=${typeFilter}` : "")
    + (here ? `&location_id=${encodeURIComponent(here)}` : "");
  try {
    const memories = await get(url).catch(() => []);
    el.innerHTML = "";
    if (!memories.length) { el.innerHTML = "<p style='color:var(--text-muted);font-size:12px'>No memories yet</p>"; return; }
    memories.forEach(m => {
      const div = document.createElement("div");
      div.className = "memory-item";
      div.innerHTML = `<span class="mtype mtype-${esc(m.memory_type)}">${esc(m.memory_type)}</span><br>${esc(m.content.slice(0,120))}${m.content.length > 120 ? "…" : ""}`;
      el.appendChild(div);
    });
  } catch (err) {
    el.innerHTML = `<p style='color:var(--red);font-size:12px'>Error: ${esc(err.message)}</p>`;
  }
}

// ── Session summarize ─────────────────────────────────────────────────────────
async function summarizeSession() {
  if (!state.session) { addSystem("No active session to summarize."); return; }
  addSystem("Generating session summary…");
  try {
    const result = await post(`/api/play/${state.session.id}/summarize`, {});
    addMessage("system", `Session Summary: ${result.summary_text}`);
  } catch (err) {
    addSystem(`Summarize error: ${err.message}`);
  }
}

// ── Utility ───────────────────────────────────────────────────────────────────
function esc(str) {
  return String(str ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

// ── Speech to text ───────────────────────────────────────────────────────────
// Click, speak, click again: the words are added to the action line. Nothing is sent until the player presses Enter.
// Browsers give the microphone only to localhost or https, so the button stays hidden for other computers on http.
const _STT_MAX_MS = 60000;
const _STT_MIC_KEY = "dnd_mic_id";      // the microphone this browser was told to use ("" = its default)
const _STT_SILENT_PEAK = 0.005;         // loudest sample (0..1) at or below this: the microphone sent nothing
const _STT_QUIET_PEAK = 0.05;
let _sttRecorder = null;
// Hands-free: once a microphone has been chosen, listen all the time and record each thing said, ending at a pause.
const _STT_HF_KEY = "dnd_handsfree";
const _STT_LINE_KEY = "dnd_mic_line";   // the player's silence level, in level-bar percent (0 = work it out)
const _HF = {
  tick: 60,        // ms between looks at the loudness
  minLevel: 0.015, // never treat anything quieter (average loudness, 0..1) as speech
  overNoise: 2.5,  // speech is this many times louder than the room
  pauseNoise: 1.8, // back to within this many times the room: not talking
  pauseSpeech: 0.25, // or down to this share of how loud the talking was
  roomMs: 5000,    // the room's noise is the quiet end of what was heard over this long
  startMs: 180,    // loud this long: someone is talking (not a click)
  pauseMs: 1200,   // quiet this long after talking: they have finished
  maxMs: 30000,    // longest single recording
  idleMs: 10000,   // nothing said: start a fresh recording, so silence does not pile up
  afterVoiceMs: 600,  // wait after the narrator stops before listening again
};
let _hf = null;

async function initStt() {
  const btn = $("mic-btn");
  if (!btn) return;
  let status;
  try { status = await get("/api/stt/status"); } catch { return; }
  if (!status.available) return;
  if (window.isSecureContext && navigator.mediaDevices && window.MediaRecorder) {
    btn.onclick = () => {
      if (_hf) {                     // listening hands-free: the button switches that off
        _hfStop();
        $("mic-handsfree").checked = false;
        localStorage.setItem(_STT_HF_KEY, "0");
      } else if (_sttRecorder) _sttRecorder.stop();
      else _sttStart(btn);
    };
    _sttInitPicker();
  } else if (!window.isSecureContext) {
    // Another computer on plain http: say so, and take them to the address where it works.
    btn.title = "Speak your action (switches to the secure address)";
    btn.onclick = () => _sttGoSecure(status.https_port);
  } else {
    return;                          // this browser cannot record
  }
  btn.classList.remove("hidden");
}

function _sttGoSecure(port) {
  if (!port) {
    addSystem("The microphone needs a secure (https) address, and this game is not offering one. " +
              "Use it on the computer running the game.");
    return;
  }
  if (!confirm("The microphone only works on the game's secure (https) address. Your browser will warn you once " +
               "about the game's own certificate: choose Advanced, then continue to the site.\n\nSwitch now?")) return;
  location.href = `https://${location.hostname}:${port}/#client=${encodeURIComponent(state.clientId)}`;
}

function _sttIdle(btn) {
  btn.disabled = false;
  btn.textContent = "🎤";
  btn.classList.remove("recording");
  btn.setAttribute("aria-pressed", "false");
}

function _sttInitPicker() {
  const pick = $("mic-pick-btn"), panel = $("mic-panel"), select = $("mic-select");
  pick.classList.remove("hidden");
  pick.onclick = async () => {
    const open = panel.classList.contains("hidden");
    panel.classList.toggle("hidden", !open);
    pick.setAttribute("aria-expanded", String(open));
    if (open) await _sttListMics(true);
  };
  select.onchange = () => {
    localStorage.setItem(_STT_MIC_KEY, select.value);
    if (_sttRecorder) addSystem("The new microphone is used from your next recording.");
    _hfAllow();
    if (_hf) { _hfStop(); if (select.value) _hfStart(); }
  };
  $("mic-handsfree").onchange = e => {
    localStorage.setItem(_STT_HF_KEY, e.target.checked ? "1" : "0");
    if (!e.target.checked) _hfStop();
    else if (_sttRecorder) { e.target.checked = false; localStorage.setItem(_STT_HF_KEY, "0"); }
    else _hfStart();
  };
  navigator.mediaDevices.addEventListener?.("devicechange", () => _sttListMics(false));
  // A browser keeps audio analysis asleep until the page is clicked: wake it for hands-free left on from last time.
  ["pointerdown", "keydown"].forEach(ev => document.addEventListener(ev, () => _hf?.ctx?.resume()));
  const line = $("mic-line");
  const note = () => {
    $("mic-line-note").textContent = +line.value
      ? "Silence level: talk so the bar passes the slider; the room should stay below it."
      : "Silence level: automatic. Drag right if hands-free keeps recording when you stop.";
  };
  line.value = localStorage.getItem(_STT_LINE_KEY) || "0";
  line.oninput = () => { localStorage.setItem(_STT_LINE_KEY, line.value); note(); };
  note();
  if (localStorage.getItem(_STT_HF_KEY) === "1" && localStorage.getItem(_STT_MIC_KEY)) {
    _sttListMics(false).then(_hfStart);
  }
}

// Hands-free needs a microphone the player has picked by name.
function _hfAllow() {
  const box = $("mic-handsfree"), ok = !!$("mic-select").value;
  box.disabled = !ok;
  $("mic-handsfree-label").title = ok ? "Record whenever you speak, without clicking"
                                      : "First choose your microphone from the list";
}

// Browsers give device names only once the page has been allowed the microphone: `ask` requests it if needed.
async function _sttListMics(ask) {
  let mics = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "audioinput");
  if (ask && !mics.some(d => d.label)) {
    try {
      (await navigator.mediaDevices.getUserMedia({ audio: true })).getTracks().forEach(t => t.stop());
    } catch {
      addSystem("The microphone is not available. Allow it for this page in your browser.");
      return;
    }
    mics = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "audioinput");
  }
  const select = $("mic-select");
  const chosen = localStorage.getItem(_STT_MIC_KEY) || "";
  select.replaceChildren(new Option("Browser's default", ""));
  mics.filter(d => d.label && d.deviceId && d.deviceId !== "default")
      .forEach(d => select.add(new Option(d.label, d.deviceId)));
  select.value = [...select.options].some(o => o.value === chosen) ? chosen : "";
  _hfAllow();
}

async function _sttOpenMic() {
  const id = localStorage.getItem(_STT_MIC_KEY);
  if (id) {
    try {
      return await navigator.mediaDevices.getUserMedia({ audio: { deviceId: { exact: id } } });
    } catch (err) {
      if (err.name === "NotAllowedError") throw err;   // the chosen one is unplugged: fall back to the default
    }
  }
  return navigator.mediaDevices.getUserMedia({ audio: true });
}

// Moves the level bar while recording. stop() returns the loudest sample heard, or null if it could not listen.
function _sttMeter(stream) {
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) return { stop: () => null };
  const ctx = new Ctx();
  ctx.resume().catch(() => {});
  const analyser = ctx.createAnalyser();
  analyser.fftSize = 2048;
  ctx.createMediaStreamSource(stream).connect(analyser);
  const samples = new Float32Array(analyser.fftSize), fill = $("mic-level-fill");
  let peak = 0, heard = false;
  const tick = setInterval(() => {
    if (ctx.state !== "running") return;
    analyser.getFloatTimeDomainData(samples);
    const now = samples.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    heard = true;
    peak = Math.max(peak, now);
    fill.style.width = Math.round(Math.min(1, Math.sqrt(now)) * 100) + "%";   // square root: speech is small
  }, 60);
  return {
    stop() {
      clearInterval(tick);
      ctx.close().catch(() => {});
      fill.style.width = "0";
      return heard ? peak : null;
    },
  };
}

function _sttNarratorSounding() {
  return !!tts._node || !!(tts._el && !tts._el.paused && !tts._el.ended);
}

// The player is speaking to the game: music.js holds the background music for this.
function _sttHearing() {
  return !!_sttRecorder || !!_hf?.talking;
}

async function _hfStart() {
  const id = localStorage.getItem(_STT_MIC_KEY), btn = $("mic-btn"), box = $("mic-handsfree");
  if (_hf || !id) return;
  const me = _hf = {};                 // claimed now, so a second call cannot open the microphone twice
  let stream;
  try {
    // Only the chosen microphone: listening all the time on whatever else is plugged in would be a surprise.
    stream = await navigator.mediaDevices.getUserMedia({ audio: { deviceId: { exact: id } } });
  } catch {
    if (_hf === me) { _hf = null; box.checked = false; }
    addSystem("Hands-free could not open your microphone. Plug it in or choose another, then switch it on again.");
    return;
  }
  if (_hf !== me) { stream.getTracks().forEach(t => t.stop()); return; }   // switched off while asking
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const ctx = new Ctx();
  ctx.resume().catch(() => {});
  const analyser = ctx.createAnalyser();
  analyser.fftSize = 2048;
  ctx.createMediaStreamSource(stream).connect(analyser);
  const samples = new Float32Array(analyser.fftSize), fill = $("mic-level-fill");
  let loud = 0, quiet = 0, age = 0, talking = false, spoke = 0, voiceAt = 0, sending = Promise.resolve();
  // Measured all the time, talking or not, so a room that turns noisy is learned and a pause is still a pause.
  const recent = [];

  // A recording runs from before the speech, so the first word is not cut off.
  const record = () => {
    const parts = [], rec = new MediaRecorder(stream);
    rec.ondataavailable = e => { if (e.data.size) parts.push(e.data); };
    rec.onstop = () => {
      if (!rec.keep || _hf !== me) return;
      const blob = new Blob(parts, { type: rec.mimeType });
      sending = sending.then(() => _sttSend(blob)).catch(err => addSystem(`Speech to text: ${err.message}`));
    };
    rec.start();
    me.rec = rec;
    loud = quiet = age = 0;
    talking = me.talking = false;
    btn.classList.remove("recording");
  };
  const finish = keep => {
    if (me.rec) { me.rec.keep = keep; me.rec.stop(); me.rec = null; }
    me.talking = false;
    btn.classList.remove("recording");
  };

  const timer = setInterval(() => {
    if (ctx.state !== "running") return;
    if (_sttNarratorSounding()) voiceAt = Date.now();
    // Not while the narrator speaks (it would record itself), answers, or nobody could act on the words.
    if (!state.campaign || state.streaming || document.hidden || $("action-input").disabled ||
        Date.now() - voiceAt < _HF.afterVoiceMs) {
      finish(false);
      fill.style.width = "0";
      return;
    }
    if (!me.rec) record();
    analyser.getFloatTimeDomainData(samples);
    // Average loudness, not the loudest sample: one click or crackle in a pause must not count as talking.
    const now = Math.sqrt(samples.reduce((sum, v) => sum + v * v, 0) / samples.length);
    const pct = Math.round(Math.min(1, Math.sqrt(now * 3)) * 100);     // the slider is on this same scale
    const line = +$("mic-line").value;
    fill.style.width = pct + "%";
    fill.classList.toggle("under", line > 0 && pct <= line);
    recent.push(now);
    if (recent.length > _HF.roomMs / _HF.tick) recent.shift();
    const room = [...recent].sort((a, b) => a - b)[Math.floor(recent.length * 0.1)];
    const set = (line / 100) ** 2 / 3;          // the player's silence level as a loudness
    const threshold = line ? set : Math.max(_HF.minLevel, room * _HF.overNoise);
    age += _HF.tick;
    if (!talking) {
      loud = now > threshold ? loud + _HF.tick : 0;
      if (loud >= _HF.startMs) { talking = me.talking = true; spoke = now; age = loud; btn.classList.add("recording"); }
      else if (age >= _HF.idleMs && !loud) finish(false);
    } else {
      spoke = Math.max(now, spoke * 0.99);     // how loud the talking has been lately
      // A level the player set is the whole rule: at or under it is silence.
      const pause = line ? set : Math.max(_HF.minLevel * 0.7, room * _HF.pauseNoise, spoke * _HF.pauseSpeech);
      quiet = now <= pause ? quiet + _HF.tick : 0;
      if (quiet >= _HF.pauseMs || age >= _HF.maxMs) finish(true);
    }
  }, _HF.tick);

  Object.assign(me, {
    ctx,
    stop() {
      clearInterval(timer);
      finish(false);
      ctx.close().catch(() => {});
      stream.getTracks().forEach(t => t.stop());
      fill.style.width = "0";
    },
  });
  // The chosen microphone was unplugged.
  stream.getAudioTracks()[0]?.addEventListener("ended", () => {
    if (_hf !== me) return;
    _hfStop();
    box.checked = false;
    addSystem("Hands-free stopped: your microphone was disconnected.");
  });
  box.checked = true;
  box.disabled = false;
  btn.classList.add("listening");
  btn.title = "Hands-free is listening. Click to turn it off";
  btn.setAttribute("aria-pressed", "true");
  $("mic-panel").classList.remove("hidden");
}

function _hfStop() {
  if (!_hf) return;
  const me = _hf, btn = $("mic-btn");
  _hf = null;
  me.stop?.();
  btn.classList.remove("listening", "recording");
  btn.title = "Speak your action";
  btn.setAttribute("aria-pressed", "false");
}

function _sttNoWords(peak) {
  if (peak !== null && peak <= _STT_SILENT_PEAK)
    return "Your microphone sent no sound. Pick another one below, and check it is not muted.";
  if (peak !== null && peak < _STT_QUIET_PEAK)
    return "I could barely hear you. Move closer, turn the microphone up in your computer's sound settings, " +
           "or pick another one below.";
  return "I did not hear any words.";
}

async function _sttStart(btn) {
  if (!state.campaign || btn.disabled) return;
  btn.disabled = true;               // until the browser hands over the microphone
  ttsStop();                         // or it records the narrator
  let stream;
  try {
    stream = await _sttOpenMic();
  } catch {
    _sttIdle(btn);
    addSystem("The microphone is not available. Allow it for this page in your browser.");
    return;
  }
  const panel = $("mic-panel");
  const wasOpen = !panel.classList.contains("hidden");
  panel.classList.remove("hidden");
  _sttListMics(false);
  const meter = _sttMeter(stream);
  const parts = [];
  const rec = new MediaRecorder(stream);
  const limit = setTimeout(() => rec.state === "recording" && rec.stop(), _STT_MAX_MS);
  rec.ondataavailable = e => { if (e.data.size) parts.push(e.data); };
  rec.onstop = async () => {
    clearTimeout(limit);
    const peak = meter.stop();
    stream.getTracks().forEach(t => t.stop());
    _sttRecorder = null;
    btn.disabled = true;
    btn.classList.remove("recording");
    btn.textContent = "…";
    try {
      const words = await _sttSend(new Blob(parts, { type: rec.mimeType }));
      if (!words) addSystem(_sttNoWords(peak));
      else if (!wasOpen) panel.classList.add("hidden");   // it worked: put the panel away again
    } catch (err) {
      addSystem(`Speech to text: ${err.message}`);
    } finally {
      _sttIdle(btn);
    }
  };
  _sttRecorder = rec;
  rec.start();
  btn.disabled = false;
  btn.textContent = "⏹";
  btn.classList.add("recording");
  btn.setAttribute("aria-pressed", "true");
}

async function _sttSend(blob) {
  const form = new FormData();
  form.append("audio", blob, "speech");
  const cid = (state.character && state.character.id) || 0;
  const r = await fetch(`/api/stt/transcribe?campaign_id=${state.campaign.id}&character_id=${cid}`,
                        { method: "POST", body: form });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || r.statusText);
  if (!data.text) return "";
  const input = $("action-input");
  input.value = (input.value.trim() + " " + data.text).trim();
  input.dispatchEvent(new Event("input"));
  input.focus();
  return data.text;
}

// ── Keyboard shortcuts ────────────────────────────────────────────────────────
function initKeyboard() {
  const input = $("action-input");

  input.addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendAction();
    }
  });

  input.addEventListener("input", () => {
    input.style.height = "44px";
    input.style.height = Math.min(input.scrollHeight, 120) + "px";
  });
}

// ── Init ──────────────────────────────────────────────────────────────────────

let _campaignPollTimer = null;
let _globalEventSource = null;

function showWaitingSplash() {
  $("chat-log").innerHTML = "";
  const splash = document.createElement("div");
  splash.id = "splash";
  splash.innerHTML = `
    ${$("logo-large").innerHTML}
    <p id="splash-status">Waiting for the host to start a campaign…</p>
    <div style="margin-top:16px;display:flex;gap:10px;justify-content:center;flex-wrap:wrap">
      <button class="btn btn-primary" onclick="becomeHost()">I am the Host</button>
    </div>
  `;
  $("chat-log").appendChild(splash);
}

async function becomeHost() {
  // Stop waiting and open the (PIN-gated) campaign picker.
  stopWaiting();
  await openCampaignPicker();
}

function stopWaiting() {
  if (_campaignPollTimer) { clearInterval(_campaignPollTimer); _campaignPollTimer = null; }
  if (_globalEventSource) { _globalEventSource.close(); _globalEventSource = null; }
}

async function joinActiveCampaign() {
  const campaign = await get("/api/campaigns/active"); // throws if none
  stopWaiting();
  state.campaign = campaign;
  setCurrencyLabels(campaign);
  await _loadCampaignLanguage();
  updateBadge();
  $("chat-log").innerHTML = "";
  addSystem(`Joined campaign: ${campaign.name}`);
  await openCharacterSelectModal();
}

function startWaiting() {
  if (_campaignPollTimer) return;
  _campaignPollTimer = setInterval(async () => {
    try { await joinActiveCampaign(); } catch { /* still waiting */ }
  }, 3000);

  // Also listen via SSE for instant notification when host activates a campaign
  _globalEventSource = new EventSource("/api/campaigns/0/events?character_id=0");
  _globalEventSource.onmessage = async (e) => {
    if (!e.data) return;
    try {
      const ev = JSON.parse(e.data);
      if (ev.type === "campaign_activated") {
        try { await joinActiveCampaign(); } catch { /* ignore */ }
      }
    } catch { /* ignore */ }
  };
}

// Proactively release the character claim on tab close/navigation, rather
// than waiting for the SSE stream's disconnect detection (up to ~20s) or
// the claim's staleness timeout (45s) to free it up for someone else.
// sendBeacon is used because it's the one thing guaranteed to fire during
// page unload -- a normal fetch() can get cancelled mid-flight.
window.addEventListener("pagehide", () => {
  if (state.character && state.clientId) {
    const body = new Blob([JSON.stringify({ client_id: state.clientId })], { type: "application/json" });
    navigator.sendBeacon(`/api/characters/${state.character.id}/release`, body);
  }
});

document.addEventListener("DOMContentLoaded", async () => {
  initKeyboard();
  await checkOllama();
  setInterval(checkOllama, 30_000);
  initTts();
  initStt();

  document.querySelectorAll(".dice-btn[data-dice]").forEach(btn => {
    btn.addEventListener("click", () => rollDice(btn.dataset.dice));
  });
  $("custom-roll-btn").addEventListener("click", () => {
    const notation = $("custom-roll-input").value.trim() || "1d20";
    rollDice(notation);
  });
  $("custom-roll-input").addEventListener("keydown", e => {
    if (e.key === "Enter") { e.preventDefault(); rollDice($("custom-roll-input").value.trim() || "1d20"); }
  });
  $("send-btn").addEventListener("click", sendAction);
  $("hint-btn").addEventListener("click", requestHint);
  $("look-again-btn").addEventListener("click", requestLookAgain);

  // Delegated (not per-element) since suggestion spans are created
  // dynamically every time narration finishes streaming -- one listener
  // here covers all of them, past and future, with nothing to re-bind.
  $("chat-log").addEventListener("click", e => {
    // Checked BEFORE .action-suggestion: the repeat offer performs its
    // action immediately rather than loading the input box, because the
    // player has already said what they want by clicking it.
    const repeat = e.target.closest(".repeat-offer-link");
    if (repeat) {
      if (!state.session || !state.character) return;
      repeat.classList.add("repeat-offer-used");
      streamLookResponse(state.session.id, state.character.id)
        .catch(err => console.warn("Repeat description failed:", err));
      return;
    }
    const debugLink = e.target.closest(".debug-translation-link");
    if (debugLink) {
      showDebugTranslationOverlay(debugLink.dataset.understood, debugLink.dataset.narrated);
      return;
    }
    const suggestion = e.target.closest(".action-suggestion");
    if (!suggestion) return;
    const input = $("action-input");
    input.value = suggestion.dataset.action || "";
    input.focus();
    input.dispatchEvent(new Event("input"));
  });

  // Auto-join if a campaign is already active; otherwise show host/wait screen
  try {
    await joinActiveCampaign();
  } catch {
    // No active campaign — show the splash and start polling
    showWaitingSplash();
    startWaiting();
  }
});

// ── Stale page detector ──────────────────────────────────────────────────────────
// An open tab keeps running the script it loaded, so after the game is updated it can behave like the old version.
// Every 20 s (and when the tab comes back into view) ask the server which version is current; if it differs from the
// one this page loaded, show a bar offering a reload. It never reloads by itself (that would lose the chat).
(function () {
  const loaded = window.__ASSET_V || "";
  if (!loaded) return;
  let shown = false;
  async function check() {
    if (shown) return;
    try {
      const r = await fetch("/api/asset-version", { cache: "no-store" });
      if (!r.ok) return;
      const { version } = await r.json();
      if (!version || version === loaded) return;
      shown = true;
      const bar = document.createElement("div");
      bar.setAttribute("role", "alert");
      bar.style.cssText = "position:fixed;left:0;right:0;top:0;z-index:99999;padding:10px 16px;text-align:center;" +
        "background:#e0b84a;color:#1a1a22;font:600 14px sans-serif;box-shadow:0 2px 8px rgba(0,0,0,.5)";
      bar.textContent = "The game has been updated. ";
      const btn = document.createElement("button");
      btn.textContent = "Reload now";
      btn.style.cssText = "margin-left:10px;padding:4px 12px;font:600 14px sans-serif;cursor:pointer";
      btn.onclick = () => location.reload();
      bar.appendChild(btn);
      document.body.appendChild(bar);
    } catch { /* offline or restarting: try again next time */ }
  }
  setInterval(check, 20000);
  document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") check(); });
})();


// ── Campaign doctor (app/api/template_review.py) ─────────────────────────
// The import model reviews a campaign TEMPLATE and proposes edits; nothing is
// written to campaign.yaml until Confirm. Existing saves keep their old data
// until restarted from the template.
let _reviewPin = null;        // verified once per browser session, never persisted
let _reviewTemplate = null;   // template folder name being reviewed
let _reviewHistory = [];      // [{role, content}] visible conversation
let _reviewPending = [];      // proposed, unconfirmed actions
let _reviewBroken = [];       // problems the pending changes would add (blocks Save)
let _reviewBusy = false;

async function openReviewModal(templateName, displayName) {
  if (!_reviewPin) {
    const pin = prompt("Enter PIN to review a campaign:");
    if (pin === null) return;
    try {
      const result = await post("/api/admin/verify-campaigns-pin", { pin });
      if (!result.valid) { alert("Incorrect PIN."); return; }
    } catch (err) { alert(`Could not verify PIN: ${err.message}`); return; }
    _reviewPin = pin;
  }
  _reviewTemplate = templateName;
  _reviewHistory = [];
  _reviewPending = [];
  _reviewBroken = [];
  $("review-log").innerHTML = "";
  $("review-pending-actions").innerHTML = "";
  $("review-subtitle").textContent = `Reviewing "${displayName}" -- edits the template file, not a running save`;
  $("review-modal").classList.remove("hidden");
  _loadReviewModels();     // fills the model dropdown; not awaited, the checks do not need it
  _reviewLog("doctor", "Describe what is wrong (a character acting oddly, a place with the wrong name, an exit that leads nowhere...). I will look through the campaign data and propose fixes for you to confirm.");
  await runReviewChecks();
}

// The Doctor's model dropdown: the models the import host has, the model used when none is picked first as
// "Default" (the import model, or the narrator model when the import model is not installed). The choice is remembered in this browser.
async function _loadReviewModels() {
  const sel = $("review-model");
  let saved = "";
  try { saved = localStorage.getItem("review.model") || ""; } catch { /* private mode */ }
  let data = { models: [], default: "", default_source: "import" };
  try { data = await get(`/api/campaigns/templates/${_reviewTemplate}/review/models`); } catch { /* keep the bare default */ }
  sel.innerHTML = "";
  const def = document.createElement("option");
  def.value = "";
  def.textContent = data.default ? `Default (${data.default})` : "Default";
  sel.appendChild(def);
  for (const name of data.models || []) {
    if (name === data.default) continue;       // already the Default entry
    const o = document.createElement("option");
    o.value = name; o.textContent = name;
    sel.appendChild(o);
  }
  sel.value = [...sel.options].some(o => o.value === saved) ? saved : "";
  sel.onchange = () => { try { localStorage.setItem("review.model", sel.value); } catch { /* ignore */ } };
  if (data.default_source === "narrator") {
    _reviewLog("doctor", `The import model is not installed on this server, so I am using the narrator model "${data.default}". Pick a different model in the list above if I struggle.`);
  }
  if (data.error) _reviewLog("doctor", `Note: ${data.error}. Using the default model.`);
}

function closeReviewModal() {
  if (_reviewPending.length && !confirm("Discard the unconfirmed changes?")) return;
  $("review-modal").classList.add("hidden");
  _reviewPending = [];
  _reviewBroken = [];
}

function _reviewLog(role, text) {
  const log = $("review-log");
  const div = document.createElement("div");
  div.className = `arch-line arch-line-${role === "you" ? "you" : "arch"}`;
  div.textContent = text;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

async function runReviewChecks() {
  const box = $("review-problems");
  box.textContent = "Running checks…";
  try {
    const r = await post(`/api/campaigns/templates/${_reviewTemplate}/review/checks`, { pin: _reviewPin });
    const src = r.has_source ? "Book source found: fixes are checked against it. " : "No book source saved for this campaign: fixes are NOT checked against the book. ";
    if (!r.problems.length) { box.textContent = src + "Automatic checks: no problems found."; return; }
    const fixBtn = r.repairable ? `<button class="btn btn-primary" style="font-size:11px;padding:2px 8px" onclick="previewStoryRepair()">Preview automatic story-flow repair</button> ` : "";
    const shown = r.problems.slice(0, 8).map(p => `<li>${esc(p)}</li>`).join("");
    const more = r.problems.length > 8 ? `<li>…and ${r.problems.length - 8} more</li>` : "";
    box.innerHTML = `<div>${esc(src)}</div><details><summary>Automatic checks: ${r.problems.length} issue(s)</summary><ul>${shown}${more}</ul>
      ${fixBtn}<button class="btn btn-secondary" style="font-size:11px;padding:2px 8px" onclick="sendReviewMessage('Please review the automatic check findings and propose fixes for the ones you can fix confidently.')">Ask the doctor to fix these</button></details>`;
  } catch (err) {
    box.textContent = `Checks failed: ${err.message}`;
  }
}

async function sendReviewMessage(prefill) {
  if (_reviewBusy) return;
  const input = $("review-input");
  const message = (prefill != null ? prefill : input.value).trim();
  if (!message) return;
  if (prefill == null) input.value = "";
  _reviewLog("you", message);
  _reviewBusy = true;
  const btn = $("review-send-btn");
  btn.disabled = true; btn.textContent = "Thinking…";
  try {
    const r = await post(`/api/campaigns/templates/${_reviewTemplate}/review/chat`, {
      pin: _reviewPin, message, history: _reviewHistory, pending: _reviewPending,
      model: $("review-model").value,
    });
    _reviewHistory.push({ role: "user", content: message }, { role: "assistant", content: r.reply });
    _reviewHistory = _reviewHistory.slice(-16);
    _reviewLog("doctor", r.reply);
    if (r.new_problems && r.new_problems.length) {
      _reviewLog("doctor", "Warning: these changes would add problems: " + r.new_problems.join("; "));
    }
    _reviewPending = r.actions || [];
    _reviewBroken = r.new_problems || [];
    _renderReviewActions();
  } catch (err) {
    _reviewLog("doctor", `Error: ${err.message}`);
  } finally {
    _reviewBusy = false;
    btn.disabled = false; btn.textContent = "Send";
  }
}

function _renderReviewActions() {
  const c = $("review-pending-actions");
  c.innerHTML = "";
  if (!_reviewPending.length) return;
  _reviewPending.forEach(a => {
    const kind = a.tool.startsWith("delete") ? "delete" : a.tool.startsWith("create") ? "create" : "update";
    const card = document.createElement("div");
    card.className = `arch-action-card arch-action-${kind}`;
    card.innerHTML = `<div class="arch-action-summary">${esc(a.summary || a.tool)}</div>`;
    const rm = document.createElement("button");
    rm.className = "campaign-restart-btn";
    rm.title = "Drop this change";
    rm.textContent = "✕";
    rm.style.float = "right";
    rm.onclick = () => { _reviewPending = _reviewPending.filter(x => x.action_id !== a.action_id); _renderReviewActions(); };
    card.prepend(rm);
    c.appendChild(card);
  });
  const n = _reviewPending.length;
  const row = document.createElement("div");
  row.className = "btn-row";
  row.innerHTML = `
    <button class="btn btn-secondary" onclick="cancelReviewActions()">Discard</button>
    <button class="btn btn-primary" onclick="confirmReviewActions()" ${_reviewBroken.length ? 'disabled title="These changes would break the campaign"' : ""}>Save ${n} change${n === 1 ? "" : "s"} to template</button>`;
  if (_reviewBroken.length) {
    const warn = document.createElement("div");
    warn.className = "review-note";
    warn.textContent = "Can't save: these changes would break the campaign (" + _reviewBroken.slice(0, 3).join("; ")
      + "). Ask the doctor to fix them, or Discard.";
    c.appendChild(warn);
  }
  c.appendChild(row);
}

// Deterministic story-flow repair: preview, then confirm (same propose/confirm shape).
async function previewStoryRepair() {
  try {
    const r = await post(`/api/campaigns/templates/${_reviewTemplate}/review/repair`, { pin: _reviewPin, apply: false });
    if (!r.changes.length) { _reviewLog("doctor", "Nothing the automatic repair can safely fix."); return; }
    _reviewLog("doctor", `Automatic repair would make ${r.changes.length} change(s) -- the story would be walkable for ${r.walkable_after[0]} of ${r.walkable_after[1]} beats (now ${r.walkable_before[0]}):\n- ` + r.changes.join("\n- ")
      + (r.errors_after.length ? `\nStill blocked afterwards: ${r.errors_after.join("; ")}` : "")
      + "\nRe-tagging opens rooms early and can flatten the intended pacing -- review them.");
    const c = $("review-pending-actions");
    c.innerHTML = `<div class="btn-row">
      <button class="btn btn-secondary" onclick="cancelReviewActions()">Discard</button>
      <button class="btn btn-primary" onclick="applyStoryRepair()">Apply ${r.changes.length} repair${r.changes.length === 1 ? "" : "s"} to template</button></div>`;
  } catch (err) {
    _reviewLog("doctor", `Repair preview failed: ${err.message}`);
  }
}

async function applyStoryRepair() {
  try {
    const r = await post(`/api/campaigns/templates/${_reviewTemplate}/review/repair`, { pin: _reviewPin, apply: true });
    _reviewLog("doctor", `Saved ${r.changes.length} repair(s) (previous file kept as campaign.yaml.bak). ${r.note || ""}`);
    cancelReviewActions();
    await runReviewChecks();
  } catch (err) {
    _reviewLog("doctor", `Not saved: ${err.message}`);
  }
}

function cancelReviewActions() {
  _reviewPending = [];
  _reviewBroken = [];
  $("review-pending-actions").innerHTML = "";
}

async function confirmReviewActions() {
  try {
    const r = await post(`/api/campaigns/templates/${_reviewTemplate}/review/apply`, {
      pin: _reviewPin, actions: _reviewPending,
    });
    _reviewLog("doctor", `Saved ${r.applied.length} change(s) to the template (previous file kept as campaign.yaml.bak). ${r.note}`);
    cancelReviewActions();
    await runReviewChecks();
  } catch (err) {
    _reviewLog("doctor", `Not saved: ${err.message}`);
  }
}


// The engine's version, shown beside the title (GET /api/version), and the welcome message: shown on first launch and again
// whenever the version changes (what was last seen is kept in this browser's localStorage only).
const WELCOME_KEY = "amelia_welcome_seen";
let _engineVersionLabel = "";
function showWelcome() {
  const m = document.getElementById("welcome-modal");
  if (!m) return;
  const logo = document.getElementById("welcome-logo");
  if (logo && !logo.firstElementChild) logo.innerHTML = $("logo-large").innerHTML;
  const v = document.getElementById("welcome-version");
  if (v) v.textContent = _engineVersionLabel ? "Version " + _engineVersionLabel : "";
  m.classList.remove("hidden");
  const ok = document.getElementById("welcome-ok-btn");
  if (ok) ok.focus({ preventScroll: true });
  const box = m.querySelector(".modal-box");
  if (box) box.scrollTop = 0;
}
function closeWelcome() {
  const m = document.getElementById("welcome-modal");
  if (m) m.classList.add("hidden");
  try { localStorage.setItem(WELCOME_KEY, _engineVersionLabel || "seen"); } catch (e) {}
}
fetch("/api/version").then(r => r.ok ? r.json() : null).then(v => {
  const el = document.getElementById("engine-version");
  if (v && v.label) {
    _engineVersionLabel = v.label;
    if (el) el.textContent = "v" + v.label;
  }
  let seen = null;
  try { seen = localStorage.getItem(WELCOME_KEY); } catch (e) {}
  if (seen !== (_engineVersionLabel || "seen")) showWelcome();
}).catch(() => {});
document.addEventListener("click", (e) => {
  if (e.target && e.target.id === "welcome-ok-btn") closeWelcome();
  if (e.target && e.target.id === "engine-version") showWelcome();
});
document.addEventListener("keydown", (e) => {
  const m = document.getElementById("welcome-modal");
  if (m && !m.classList.contains("hidden") && e.key === "Escape") closeWelcome();
  if (e.target && e.target.id === "engine-version" && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); showWelcome(); }
});

// A newer published version (GET /api/update): a small notice with what changed and where to get it. "Later" hides it
// until the next version.
const UPDATE_KEY = "amelia_update_dismissed";
fetch("/api/update").then(r => r.ok ? r.json() : null).then(u => {
  if (!u || !u.available) return;
  try { if (localStorage.getItem(UPDATE_KEY) === u.latest) return; } catch (e) {}
  const box = document.createElement("div");
  box.id = "update-notice";
  box.setAttribute("role", "status");
  const link = (text, href) => {
    const a = document.createElement("a");
    a.textContent = text; a.href = href; a.target = "_blank"; a.rel = "noopener noreferrer";
    return a;
  };
  const title = document.createElement("b");
  title.textContent = `Version ${u.latest} is available`;
  const have = document.createElement("div");
  have.textContent = `You have ${u.current}.`;
  const links = document.createElement("div");
  links.className = "update-links";
  links.append(link("What changed", u.changelog_url), link("Get it on GitHub", u.repo_url));
  const later = document.createElement("button");
  later.className = "btn btn-secondary";
  later.textContent = "Later";
  later.onclick = () => { try { localStorage.setItem(UPDATE_KEY, u.latest); } catch (e) {} box.remove(); };
  box.append(title, have, links, later);
  document.body.appendChild(box);
}).catch(() => {});

// ── Top-bar menu ─────────────────────────────────────────────────────────────
{
  const button = $("menu-btn"), menu = $("topbar-menu");
  const show = open => {
    menu.classList.toggle("hidden", !open);
    button.setAttribute("aria-expanded", String(open));
  };
  // capture phase, so choosing an item (which opens its own window) or clicking anywhere else closes the menu
  document.addEventListener("click", evt => show(button.contains(evt.target) && menu.classList.contains("hidden")), true);
  document.addEventListener("keydown", evt => { if (evt.key === "Escape") show(false); });
}
