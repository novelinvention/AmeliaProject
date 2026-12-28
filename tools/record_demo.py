#!/usr/bin/env python3
"""Record a scripted demo of any campaign as an MP4 (see DEMO_VIDEO_PLAN.md).

The storyboard is campaigns/<name>/demo.json. The game runs as a second, throwaway server in a sandbox folder with its
own empty database and only that campaign, so no saved game is touched and no other campaign appears on screen.
The page is filmed headless; the sound is the game's own speech (the very clips the page played), the campaign's music,
and an explanation voice made by the game's speech engine. Long waits for the narrator are cut, with a caption.

Needs Python Playwright with Chromium, and ffmpeg (or the imageio-ffmpeg package), in the interpreter that runs this
tool, which need not be the game's own:

    PLAYWRIGHT_BROWSERS_PATH=... /path/to/demo_venv/bin/python tools/record_demo.py electron_emissary

Storyboard: {"explain_voice": "<voice id>", "explain_speed": 0.9, "steps": [...]}. Each step may have
    say      spoken by the explanation voice (and shown as a caption)
    card     {"title", "lines": [...], "image": "art/x.png"}: a full-screen title or end card
    target   CSS selector (Playwright syntax) the pointer moves to
    do       "click", "type" (with "text") or "select" (with "value", for a drop-down list)
    optional true: skip the step if its target does not appear (a screen that only sometimes comes up)
    until    CSS selector that must appear before going on, for an answer that is not in the story log
    wait     "narrator": wait until the game has answered and finished reading aloud
    hold     seconds to stay afterwards, for text that is not read aloud
"""

from __future__ import annotations

import argparse
import base64
import datetime
import io
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
WIDTH, HEIGHT, SCALE = 1920, 1080, 1            # any narrower and the game's top bar wraps its button text
TYPE_MS = 90
CUT_OVER_S, KEEP_HEAD_S, KEEP_TAIL_S = 6.5, 5.5, 0.6
CAPTION_AFTER_MS = 4000
LEAD_IN_S = 3.0     # music alone under the title card: players and speakers often swallow the first moment of sound
MUSIC_GAIN, MUSIC_DUCKED = 0.20, 0.035

PAGE_SCRIPT = """
(() => {
  localStorage.setItem("tts.autoread", "1");
  localStorage.setItem("music.on", "1");
  window.__demo = { speech: [], music: [] };
  const start = AudioBufferSourceNode.prototype.start;
  AudioBufferSourceNode.prototype.start = function (when, ...rest) {
    const length = this.buffer ? this.buffer.duration : 0;
    if (length > 0.5 && !this.loop) {
      const delay = Math.max(0, (when || 0) - this.context.currentTime);
      const clip = { at: Date.now() + delay * 1000, dur: length, end: null };
      window.__demo.speech.push(clip);
      this.addEventListener("ended", () => { clip.end = Date.now(); });
    }
    return start.call(this, when, ...rest);
  };
  let playing = null;
  setInterval(() => {
    let file = null, title = null;
    try {
      if (music.on && music.started && music.file && state.character) {
        file = music.file;
        const t = music.cfg.tracks[file];
        title = t ? t.title + (t.artist ? " by " + t.artist : "") : file;
      }
    } catch (e) { /* page not ready */ }
    if (file !== playing) { playing = file; window.__demo.music.push({ at: Date.now(), file, title }); }
  }, 200);

  const box = (id, css) => {
    let n = document.getElementById(id);
    if (!n) { n = document.createElement("div"); n.id = id; n.style.cssText = css; document.body.appendChild(n); }
    return n;
  };
  window.__pointer = (x, y) => {
    const p = box("demo-pointer", "position:fixed;left:0;top:0;z-index:100001;pointer-events:none;"
      + "transition:transform .8s ease;transform:translate(760px,430px)");
    if (!p.firstChild) p.innerHTML = '<svg width="40" height="40" viewBox="0 0 24 24"><path d="M3 2l7 19 2.5-7.5L20 11z" '
      + 'fill="#fff" stroke="#000" stroke-width="1.5" stroke-linejoin="round"/></svg>';
    requestAnimationFrame(() => { p.style.transform = `translate(${x}px, ${y}px)`; });
  };
  window.__caption = (text) => {
    const n = box("demo-caption", "position:fixed;left:50%;top:6px;transform:translateX(-50%);z-index:100000;"
      + "max-width:78%;padding:10px 22px;border-radius:10px;background:rgba(0,0,0,.92);border:2px solid #e6b450;"
      + "color:#fff;font:600 21px/1.35 system-ui,sans-serif;text-align:center;pointer-events:none");
    n.textContent = text || "";
    n.style.display = text ? "block" : "none";
  };
  window.__captionBelow = (below) => {
    const n = document.getElementById("demo-caption");
    if (n) n.style.top = below ? "62px" : "6px";
  };
  window.__waiting = (on) => {
    const n = box("demo-waiting", "position:fixed;right:14px;bottom:86px;z-index:100000;padding:6px 14px;border-radius:8px;"
      + "background:rgba(0,0,0,.85);color:#ddd;font:500 16px system-ui,sans-serif;pointer-events:none");
    n.textContent = "Waiting time shortened";
    n.style.display = on ? "block" : "none";
  };
  window.__card = (card) => {
    const old = document.getElementById("demo-card");
    if (old) old.remove();
    if (!card) return;
    const n = box("demo-card", "position:fixed;inset:0;z-index:99999;background:#0b0d12;color:#eee;display:flex;"
      + "flex-direction:column;align-items:center;justify-content:center;gap:16px;font-family:system-ui,sans-serif");
    if (card.image) { const i = document.createElement("img"); i.src = card.image; i.style.maxHeight = "55%"; n.appendChild(i); }
    const add = (text, css) => { const d = document.createElement("div"); d.textContent = text; d.style.cssText = css; n.appendChild(d); };
    add(card.title || "", "font-size:48px;font-weight:800");
    (card.lines || []).forEach((line) => add(line, "font-size:24px;color:#cbd2dc"));
  };
})();
"""

# Buttons, tabs and badges whose label runs onto a second line, which looks broken on film.
WRAPPED_SCRIPT = """() => [...document.querySelectorAll("#topbar h1, #topbar button, #topbar > span, .tab-btn, #input-area button, .exit-btn")]
  .filter((node) => {
    if (!node.getClientRects().length) return false;
    const walker = document.createTreeWalker(node, NodeFilter.SHOW_TEXT), tops = [];
    while (walker.nextNode()) {
      if (!walker.currentNode.textContent.trim()) continue;
      const range = document.createRange();
      range.selectNodeContents(walker.currentNode);
      for (const r of range.getClientRects()) if (!tops.some((t) => Math.abs(t - r.top) < r.height * 0.7)) tops.push(r.top);
    }
    return tops.length > 1;
  }).map((node) => node.textContent.trim().replace(/\\s+/g, " "))"""

BUSY_SCRIPT = """() => {
  const send = document.getElementById("send-btn");
  const reading = (r) => !!r && r.started && !r.cancelled && !(r.audioDone && r.revealDone);
  const loading = !!document.querySelector(".msg-status-pending");
  return !!((send && send.disabled) || loading || state.streaming || reading(state.ttsReader)
            || reading(_chapterTransitionReader) || tts.audio);
}"""


def wav_seconds(data: bytes) -> float:
    with wave.open(io.BytesIO(data)) as w:
        return w.getnframes() / w.getframerate()


def find_ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def make_sandbox(work: Path, campaign: str, port: int) -> Path:
    """A folder the game can run in with nothing of the real one's saves: cwd-relative config, data and campaigns."""
    box = work / "sandbox"
    shutil.rmtree(box, ignore_errors=True)        # removes links, never what they point at
    (box / "data" / "tts").mkdir(parents=True)
    for name in ("main.py", "app", "static", "templates", "prompts", "VERSION"):
        (box / name).symlink_to(REPO / name)
    # everything in data/ is shared (rules tables, voices, embedder) except what a game writes to
    for path in [*(REPO / "data").iterdir(), *(REPO / "data" / "tts").iterdir()]:
        name = path.relative_to(REPO)
        if name.name.startswith(("dnd.db", "chroma", "tts_prefs")) or str(name) in ("data/tts", "data/tts/cache"):
            continue
        if not (box / name).exists():
            (box / name).symlink_to(path)
    shutil.copytree(REPO / "campaigns" / campaign, box / "campaigns" / campaign,
                    ignore=shutil.ignore_patterns("_extracts", "_claude_import", "*.bak*", "*.pre_doctor", "_raw", "_previous"))
    config = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
    config.setdefault("app", {}).update(host="127.0.0.1", port=port, debug=False)
    config["database"] = {"path": "data/dnd.db"}
    config["campaigns_path"] = "campaigns"
    config["campaigns_pin"] = "0000"
    (box / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return box


def start_server(box: Path, port: int, log: Path) -> subprocess.Popen:
    python = REPO / "venv" / "bin" / "python"
    server = subprocess.Popen([str(python if python.exists() else sys.executable), "main.py"], cwd=box,
                              stdout=log.open("w"), stderr=subprocess.STDOUT)
    for _ in range(240):
        if server.poll() is not None:
            raise SystemExit(f"The game did not start; see {log}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/version", timeout=2)
            return server
        except OSError:
            time.sleep(0.5)
    server.terminate()
    raise SystemExit(f"The game did not answer; see {log}")


def explain_clips(base: str, steps: list[dict], voice: str, speed: float, folder: Path) -> dict[int, tuple[Path, float]]:
    clips = {}
    for i, step in enumerate(steps):
        if not step.get("say"):
            continue
        body = json.dumps({"text": step["say"], "voice": voice, "speed": speed, "lead_ms": 100, "tail_ms": 150}).encode()
        request = urllib.request.Request(f"{base}/api/tts/speak", body, {"Content-Type": "application/json"})
        data = urllib.request.urlopen(request, timeout=120).read()
        path = folder / f"explain_{i:02d}.wav"
        path.write_bytes(data)
        clips[i] = (path, wav_seconds(data))
    return clips


class Film:
    """Drives the page and keeps what the video is made from: frames, speech clips and waits."""

    def __init__(self, page, folder: Path):
        self.page, self.folder = page, folder
        self.frames: list[tuple[float, Path]] = []
        self.game_clips: list[dict] = []
        self.explained: list[dict] = []
        self.typed: list[tuple[float, str]] = []
        self.waits: list[tuple[float, float]] = []
        self.say_until = 0.0
        self.wrapped: set[str] = set()
        self.cdp = page.context.new_cdp_session(page)
        self.cdp.on("Page.screencastFrame", self._frame)
        page.on("response", self._response)

    def _frame(self, event):
        path = self.folder / f"f{len(self.frames):06d}.jpg"
        path.write_bytes(base64.b64decode(event["data"]))
        self.frames.append((event["metadata"]["timestamp"], path))
        self.cdp.send("Page.screencastFrameAck", {"sessionId": event["sessionId"]})

    def _response(self, response):
        if not response.url.endswith("/api/tts/speak") or not response.ok:
            return
        try:
            data = response.body()
            path = self.folder / f"game_{len(self.game_clips):03d}.wav"
            path.write_bytes(data)
            self.game_clips.append({"path": path, "dur": wav_seconds(data),
                                    "text": response.request.post_data_json.get("text", "")})
        except Exception as exc:                # a lost clip is reported later as speech without sound
            print(f"  could not keep a speech clip: {exc}")

    def start(self):
        self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92, "maxWidth": 1920, "maxHeight": 1080})

    def pause(self, seconds: float):
        self.page.wait_for_timeout(int(max(0.0, seconds) * 1000))

    def finish_saying(self):
        self.pause(self.say_until - time.time())
        self.page.evaluate("window.__caption('')")

    def narrator(self, hear: float | None = None):
        """Wait for the reply and its reading to end. `hear`: press the message's Stop button after that many seconds."""
        began, shown, quiet = time.time(), False, 0
        spoken = self.page.evaluate("window.__demo.speech.length")
        heard = None
        self.pause(1.0)
        while quiet < 8:
            if time.time() - began > 420:
                raise RuntimeError("The narrator did not finish within 7 minutes")
            if heard is None:
                clips = self.page.evaluate("window.__demo.speech")
                if len(clips) > spoken:
                    heard = clips[spoken]["at"] / 1000
                    self.page.evaluate("window.__waiting(false)")
                elif not shown and (time.time() - began) * 1000 > CAPTION_AFTER_MS:
                    self.page.evaluate("window.__waiting(true)")
                    shown = True
            if hear is not None and heard is not None and time.time() - heard > hear:
                stop = self.page.locator("#chapter-transition-modal button").first    # it covers the chat's Stop
                if not stop.is_visible():
                    stop = self.page.locator("#chat-log button:has-text('Stop')").last
                if stop.is_visible():
                    stop.click()
                    hear = None
            quiet = 0 if self.page.evaluate(BUSY_SCRIPT) else quiet + 1
            self.pause(0.25)
        self.page.evaluate("window.__waiting(false)")
        self.waits.append((began, heard or time.time() - 2.0))

    def step(self, step: dict, clip, box: Path):
        if step.get("optional"):
            self.pause(1.0)
            if not self.page.locator(step["target"]).first.is_visible():
                return
        self.wrapped.update(self.page.evaluate(WRAPPED_SCRIPT))
        if step.get("say") or step.get("card"):
            self.finish_saying()
        card = step.get("card")
        if card:
            shown = dict(card)
            if card.get("image"):
                raw = (box / card["campaign_dir"] / card["image"]).read_bytes()
                shown["image"] = "data:image/png;base64," + base64.b64encode(raw).decode()
            self.page.evaluate("card => window.__card(card)", shown)
            self.pause(0.6)
        else:
            self.page.evaluate("window.__card(null)")
        if step.get("say"):
            path, length = clip
            self.explained.append({"path": path, "at": time.time(), "dur": length, "text": step["say"]})
            if not card:
                self.page.evaluate("text => window.__caption(text)", step["say"])
            self.say_until = time.time() + length + 0.3
        if step.get("target"):
            node = self.page.locator(step["target"]).first
            node.wait_for(state="visible", timeout=60000)
            r = None
            for attempt in range(8):              # the game redraws its panels: a button can be replaced under the pointer
                try:
                    node.scroll_into_view_if_needed(timeout=5000)
                    r = node.bounding_box()
                except Exception:
                    if attempt == 7:
                        raise
                if r:
                    break
                self.pause(0.5)
            self.page.evaluate("y => window.__captionBelow(y < 70)", r["y"])
            self.page.evaluate("([x, y]) => window.__pointer(x, y)", [r["x"] + r["width"] / 2, r["y"] + r["height"] / 2])
            self.pause(1.0)
            if step.get("do") == "type":
                node.click()
                node.press_sequentially(step["text"], delay=TYPE_MS)
                self.typed.append((time.time(), step["text"]))
                self.pause(0.5)
            elif step.get("do") == "click":
                if step.get("wait"):
                    self.finish_saying()          # the two voices never talk over each other
                node.click()
                self.pause(0.6)
            elif step.get("do") == "select":
                node.select_option(step["value"])
                self.pause(1.2)
        if step.get("until"):
            self.finish_saying()
            began = time.time()
            self.page.locator(step["until"]).first.wait_for(state="visible", timeout=420000)
            self.waits.append((began, time.time()))
        if step.get("wait") == "narrator":
            self.finish_saying()
            self.narrator(step.get("hear"))
        if card:
            self.finish_saying()
            self.pause(1.0)
        elif not step.get("do") and not step.get("wait"):
            self.finish_saying()
        if step.get("hold"):
            self.pause(step["hold"])             # time to read what appeared


def kept_spans(start: float, end: float, waits) -> list[tuple[float, float]]:
    spans, at = [], start
    for began, heard in waits:
        if heard - began > CUT_OVER_S:
            spans.append((at, began + KEEP_HEAD_S))
            at = heard - KEEP_TAIL_S
    spans.append((at, end))
    return spans


def on_film(t: float, spans) -> float:
    total = 0.0
    for a, b in spans:
        if t < b:
            return total + max(0.0, t - a)
        total += b - a
    return total


def match_clips(played: list[dict], kept: list[dict]) -> tuple[list[dict], int]:
    """Pair what the page played with the audio it had fetched, by length (the browser decodes to the same length)."""
    found, missing = [], 0
    for clip in played:
        best = min(kept, key=lambda k: abs(k["dur"] - clip["dur"]), default=None)
        if best is None or abs(best["dur"] - clip["dur"]) > 0.08:
            missing += 1
            continue
        cut = (clip["end"] - clip["at"]) / 1000 if clip["end"] else best["dur"]
        found.append({"path": best["path"], "at": clip["at"] / 1000, "dur": min(best["dur"], cut), "text": best["text"]})
    return found, missing


def render(ffmpeg: str, film: Film, demo: dict, box: Path, campaign: str, end: float, out: Path) -> int:
    start = film.frames[0][0]
    spans = kept_spans(start, end, film.waits)
    length = on_film(end, spans)

    lines, stamps = [], [t for t, _ in film.frames] + [end]
    for i, (_, path) in enumerate(film.frames):
        shown = on_film(stamps[i + 1], spans) - on_film(stamps[i], spans)
        if shown > 0.001:
            lines += [f"file '{path}'", f"duration {shown:.4f}"]
    lines.append(lines[-2])
    listing = film.folder / "frames.txt"
    listing.write_text("\n".join(lines) + "\n", encoding="utf-8")

    speech, missing = match_clips(demo["speech"], film.game_clips)
    voices = sorted(speech + film.explained, key=lambda c: c["at"])
    for clip in voices:
        clip["t"] = on_film(clip["at"], spans)
    ducks = "+".join(f"between(t,{c['t']:.2f},{c['t'] + c['dur']:.2f})" for c in voices) or "0"

    inputs, filters, labels = ["-f", "concat", "-safe", "0", "-i", str(listing)], [], []

    def add(source: list[str], chain: str):
        number = sum(1 for part in inputs if part == "-i")
        inputs.extend(source)
        label = f"a{number}"
        filters.append(f"[{number}:a]aresample=48000,aformat=channel_layouts=stereo,{chain}[{label}]")
        labels.append(f"[{label}]")

    for clip in voices:
        add(["-i", str(clip["path"])], f"atrim=0:{clip['dur']:.2f},adelay={int(clip['t'] * 1000)}:all=1")

    changes = demo["music"]
    credits = {}
    settings = yaml.safe_load((box / "campaigns" / campaign / "campaign.yaml").read_text(encoding="utf-8")).get("music") or {}
    opening = settings.get("default")
    opening_file = next((box / "campaigns" / campaign).rglob(opening), None) if opening else None
    heard = next((on_film(c["at"] / 1000, spans) for c in changes if c["file"]), length)
    if opening_file is not None and heard > 0.5:          # the title card, until the game starts its own music
        credits[(settings.get("tracks") or {}).get(opening, {}).get("title") or opening_file.stem] = opening
        add(["-stream_loop", "-1", "-i", str(opening_file)],
            f"atrim=0:{heard:.2f},afade=t=out:st={max(0.0, heard - 1.2):.2f}:d=1.2,"
            f"volume='if(gt({ducks},0),{MUSIC_DUCKED},{MUSIC_GAIN})':eval=frame")
    for i, change in enumerate(changes):
        if not change["file"]:
            continue
        a = on_film(change["at"] / 1000, spans)
        b = on_film(changes[i + 1]["at"] / 1000, spans) if i + 1 < len(changes) else length
        source = next((box / "campaigns" / campaign).rglob(change["file"]), None)
        if b - a < 0.5 or source is None:
            continue
        credits[change["title"]] = change["file"]
        add(["-stream_loop", "-1", "-i", str(source)],
            f"atrim=0:{b - a:.2f},afade=t=in:d=1.2,afade=t=out:st={max(0.0, b - a - 1.2):.2f}:d=1.2,"
            f"adelay={int(a * 1000)}:all=1,volume='if(gt({ducks},0),{MUSIC_DUCKED},{MUSIC_GAIN})':eval=frame")

    filters.append(f"{''.join(labels)}amix=inputs={len(labels)}:normalize=0:dropout_transition=0,"
                   f"apad,alimiter=limit=0.95[mix]")
    graph = film.folder / "filters.txt"
    graph.write_text(";\n".join(filters), encoding="utf-8")
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", *inputs, "-/filter_complex", str(graph),
                    "-map", "0:v", "-map", "[mix]", "-vf",
                    "fps=30,scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,format=yuv420p",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-c:a", "aac", "-b:a", "192k",
                    "-t", f"{length:.2f}", "-movflags", "+faststart", str(out / "demo.mp4")], check=True)

    said = [(c["t"], "EXPLANATION" if c in film.explained else "GAME", c["text"]) for c in voices]
    said += [(on_film(t, spans), "TYPED", text) for t, text in film.typed]
    (out / "transcript.txt").write_text(
        "".join(f"{int(t // 60)}:{t % 60:04.1f}  {who}: {' '.join(text.split())}\n" for t, who, text in sorted(said)),
        encoding="utf-8")
    config = yaml.safe_load((box / "campaigns" / campaign / "campaign.yaml").read_text(encoding="utf-8"))
    known = (config.get("music") or {}).get("credits") or []
    text = ["Tracks heard in this take:", *sorted(credits)]
    if known:
        text += ["", "The campaign's credit lines:", *(k if isinstance(k, str) else json.dumps(k) for k in known)]
    (out / "music_credits.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(f"  {length:.0f}s of video; {len(film.waits)} waits; {len(voices)} voice clips")
    return missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("campaign", help="folder name under campaigns/ that has a demo.json")
    parser.add_argument("--work", type=Path, default=REPO / "logs" / "demo" / "_work", help="sandbox and frames")
    parser.add_argument("--out", type=Path, default=REPO / "logs" / "demo", help="takes go in <out>/<date>/")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--keep-frames", action="store_true")
    args = parser.parse_args()

    from playwright.sync_api import sync_playwright

    board = json.loads((REPO / "campaigns" / args.campaign / "demo.json").read_text(encoding="utf-8"))
    steps = board["steps"]
    for step in steps:
        if step.get("card"):
            step["card"]["campaign_dir"] = f"campaigns/{args.campaign}"
    out = args.out / datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    work = args.work.resolve()
    frames = work / "frames"
    shutil.rmtree(frames, ignore_errors=True)
    frames.mkdir(parents=True)
    out.mkdir(parents=True)
    ffmpeg = find_ffmpeg()
    box = make_sandbox(work, args.campaign, args.port)
    base = f"http://127.0.0.1:{args.port}"
    server = start_server(box, args.port, out / "server.log")
    try:
        clips = explain_clips(base, steps, board.get("explain_voice", ""), board.get("explain_speed", 1.0), frames)
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
            page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=SCALE)
            page.add_init_script(PAGE_SCRIPT)
            # the welcome message is skipped only when the stored value is this version
            label = json.load(urllib.request.urlopen(f"{base}/api/version", timeout=10)).get("label") or "seen"
            page.add_init_script(f"localStorage.setItem('amelia_welcome_seen', {json.dumps(label)})")
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            # the PIN and any confirm box are native dialogs, which are never filmed
            page.on("dialog", lambda d: d.accept("0000") if d.type == "prompt" else d.accept())
            page.goto(base)
            page.wait_for_load_state("networkidle")
            film = Film(page, frames)
            first = steps[0].get("card")
            if first:
                shown = dict(first)
                if first.get("image"):
                    raw = (box / first["campaign_dir"] / first["image"]).read_bytes()
                    shown["image"] = "data:image/png;base64," + base64.b64encode(raw).decode()
                page.evaluate("card => window.__card(card)", shown)
            film.start()
            film.pause(LEAD_IN_S)
            try:
                for i, step in enumerate(steps):
                    print(f"step {i + 1}/{len(steps)}: {step.get('say') or step.get('target') or 'card'}", flush=True)
                    film.step(step, clips.get(i), box)
            except Exception:
                page.screenshot(path=str(out / "failed.png"))
                raise
            film.finish_saying()
            film.wrapped.update(page.evaluate(WRAPPED_SCRIPT))
            film.pause(2.0)
            end = time.time()
            demo = page.evaluate("window.__demo")
            film.cdp.send("Page.stopScreencast")
            browser.close()
        missing = render(ffmpeg, film, demo, box, args.campaign, end, out)
        if film.wrapped:
            print(f"  WARNING: text wrapped onto a second line: {sorted(film.wrapped)}")
        for problem in errors:
            print(f"  page error: {problem}")
        if missing:
            print(f"  WARNING: {missing} spoken clip(s) have no sound in the video")
        print(f"Take: {out / 'demo.mp4'}")
    finally:
        server.terminate()
        server.wait(timeout=30)
        if not args.keep_frames and (out / "demo.mp4").exists():
            shutil.rmtree(frames, ignore_errors=True)


if __name__ == "__main__":
    main()
