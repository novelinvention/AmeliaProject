// The wrap-up of a finished story: a button in the story log, and the screen it opens (GET /api/campaigns/{id}/ending).
let _endingOfferedFor = null;      // campaign id whose button is already in the log
let _ending = null;

async function offerEnding() {
  const id = state.campaign?.id;
  if (!id || (_endingOfferedFor === id && document.querySelector(".ending-offer"))) return;
  _endingOfferedFor = id;
  let data;
  try { data = await get(`/api/campaigns/${id}/ending`); } catch { _endingOfferedFor = null; return; }
  if (!data.complete || state.campaign?.id !== id) { _endingOfferedFor = null; return; }
  _ending = data;
  const block = addMessage("system", "You have finished the story.");
  block.classList.add("ending-offer");
  const btn = document.createElement("button");
  btn.className = "btn btn-primary";
  btn.textContent = "📖 See how it ends";
  btn.onclick = openEnding;
  block.appendChild(btn);
  $("chat-log").scrollTop = $("chat-log").scrollHeight;
}

async function openEnding() {
  if (!_ending) return;
  stopAllNarration();
  const text = _ending.paragraphs.join("\n\n");
  $("ending-title").textContent = _ending.paragraphs.length ? _ending.title : "Your story is complete";
  $("ending-note").textContent = _ending.note || "";
  $("ending-note").classList.toggle("hidden", !(_ending.note && _ending.paragraphs.length));
  const body = $("ending-text");
  body.textContent = "";
  for (const para of _ending.paragraphs) {
    const p = document.createElement("p");
    p.textContent = para;
    body.appendChild(p);
  }
  $("ending-repo").href = _ending.repo_url || "#";
  $("ending-repo-line").classList.toggle("hidden", !_ending.repo_url);
  const read = $("ending-read");
  $("ending-read-row").classList.toggle("hidden", !(text && tts.available));
  read.classList.remove("playing");
  read.disabled = false;
  read.textContent = read.dataset.idle = "🔊 Read to me";
  read.onclick = () => speakNarration(text, read);
  const cover = $("ending-cover");
  cover.classList.add("hidden");
  $("ending-modal").classList.remove("hidden");
  $("ending-modal").querySelector(".modal-box").scrollTop = 0;
  if (text && tts.available && tts.autoread) speakNarration(text, read);
  try {
    const art = await _ensureSceneArtManifest();
    if (art?.cover) { cover.onload = () => cover.classList.remove("hidden"); cover.src = _sceneArtUrl(art.cover); }
  } catch (_) { /* no cover is fine */ }
}

function closeEnding() {
  ttsStop();
  $("ending-modal").classList.add("hidden");
}
