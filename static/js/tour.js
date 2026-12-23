// Guided demonstration ("Show me how"): highlights a part of the screen, moves a large pointer to it, types and clicks
// for the player, or waits for the player to do it. It plays in a practice copy of the campaign that ships the steps
// (campaigns/<name>/tour.json), so a new tour needs no code and nobody's own game is touched:
//   {say, target?: "#id", do?: "type" (with text) | "click" | "try"}      no "do" = just point at it
(() => {
  const TYPE_MS = 130, MOVE_MS = 900, AUTO_MS = 3500;
  let tour = null;                     // {steps, at, run, auto, speak, ui, before, typed}

  const el = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text) node.textContent = text;
    return node;
  };
  const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
  const target = (step) => (step.target ? document.querySelector(step.target) : null);
  const visible = (node) => !!node && node.getClientRects().length > 0;

  function build() {
    const ui = { block: el("div", "tour-block"), ring: el("div", "tour-ring hidden"), pointer: el("div", "tour-pointer hidden"),
                 card: el("div", "tour-card") };
    ui.pointer.innerHTML = '<svg width="52" height="52" viewBox="0 0 24 24" aria-hidden="true">'
      + '<path d="M3 2l7 19 2.5-7.5L20 11z" fill="#fff" stroke="#000" stroke-width="1.5" stroke-linejoin="round"/></svg>';
    ui.card.setAttribute("role", "dialog");
    ui.card.setAttribute("aria-label", "Guided tour");
    ui.count = el("div", "tour-count");
    ui.say = el("div", "tour-say");
    ui.say.setAttribute("aria-live", "polite");
    const row = el("div", "tour-buttons");
    const button = (label, action) => {
      const b = el("button", "tour-btn", label);
      b.type = "button";
      b.addEventListener("click", action);
      row.appendChild(b);
      return b;
    };
    ui.back = button("◀ Back", () => go(tour.at - 1));
    ui.next = button("Next ▶", () => go(tour.at + 1));
    ui.auto = button("Play by itself", () => { tour.auto = !tour.auto; labels(); if (tour.auto) go(tour.at); });
    ui.speak = button("🔊 Read aloud", () => { tour.speak = !tour.speak; labels(); speak(); });
    button("✕ Skip", end);
    ui.card.append(ui.count, ui.say, row);
    document.body.append(ui.block, ui.ring, ui.pointer, ui.card);
    return ui;
  }

  function labels() {
    tour.ui.auto.textContent = tour.auto ? "⏸ Pause" : "Play by itself";
    tour.ui.speak.textContent = tour.speak ? "🔇 Stop reading" : "🔊 Read aloud";
  }

  function speak() {
    if (!window.speechSynthesis) return;
    speechSynthesis.cancel();
    if (tour && tour.speak) speechSynthesis.speak(new SpeechSynthesisUtterance(tour.steps[tour.at].say));
  }

  // Keeps the ring on its target through scrolling, resizing and layout changes, and the card out of its way.
  function follow() {
    if (!tour) return;
    const node = target(tour.steps[tour.at] || {});
    const { ring, card } = tour.ui;
    if (visible(node)) {
      const r = node.getBoundingClientRect(), pad = 6;
      Object.assign(ring.style, { left: `${r.left - pad}px`, top: `${r.top - pad}px`,
                                  width: `${r.width + pad * 2}px`, height: `${r.height + pad * 2}px` });
      ring.classList.remove("hidden");
      card.classList.toggle("tour-card-top", r.top + r.height / 2 > window.innerHeight / 2);
    } else {
      ring.classList.add("hidden");
      card.classList.remove("tour-card-top");
    }
    tour.ui.block.classList.toggle("tour-dim", !visible(node));
    requestAnimationFrame(follow);
  }

  async function moveTo(node) {
    const p = tour.ui.pointer, r = node.getBoundingClientRect();
    p.classList.remove("hidden");
    p.style.transform = `translate(${r.left + r.width / 2}px, ${r.top + r.height / 2}px)`;
    await sleep(MOVE_MS);
  }

  function ripple(node) {
    const r = node.getBoundingClientRect(), dot = el("div", "tour-ripple");
    Object.assign(dot.style, { left: `${r.left + r.width / 2}px`, top: `${r.top + r.height / 2}px` });
    document.body.appendChild(dot);
    setTimeout(() => dot.remove(), 700);
  }

  // Wait for a narrated reply to finish: Send stays disabled while one is coming.
  async function idle(run) {
    const send = document.getElementById("send-btn");
    await sleep(300);
    for (let i = 0; i < 600 && tour && tour.run === run && send && send.disabled; i++) await sleep(300);
  }

  async function go(index) {
    if (!tour) return;
    if (index >= tour.steps.length) return end();
    tour.at = Math.max(0, index);
    const run = ++tour.run;                      // a later step cancels whatever this one was still doing
    const stale = () => !tour || tour.run !== run;
    const step = tour.steps[tour.at];
    const { ui } = tour;
    ui.count.textContent = `Step ${tour.at + 1} of ${tour.steps.length}`;
    ui.say.textContent = step.say;
    ui.back.disabled = tour.at === 0;
    ui.next.textContent = tour.at === tour.steps.length - 1 ? "Finish" : "Next ▶";
    ui.block.classList.toggle("tour-open", step.do === "try");
    ui.pointer.classList.add("hidden");
    speak();
    ui.next.disabled = true;                      // until this step's own action is done
    await idle(run);
    if (stale()) return;
    if (step.do === "try" || !step.do) ui.next.disabled = false;

    const node = target(step);
    if (!visible(node)) ui.next.disabled = false;      // nothing to do here: never leave the player stuck
    if (visible(node)) {
      node.scrollIntoView({ block: "nearest" });
      await moveTo(node);
      if (stale()) return;
      if (step.do === "type") {
        node.value = "";
        for (const letter of step.text) {
          node.value += letter;
          tour.typed = node.value;
          node.dispatchEvent(new Event("input", { bubbles: true }));
          await sleep(TYPE_MS);
          if (stale()) return;
        }
        ui.next.disabled = false;
      } else if (step.do === "click") {
        // never send words the player wrote themselves: Send is only pressed while the box holds what the tour typed
        const input = document.getElementById("action-input");
        if (node.id !== "send-btn" || (input && input.value === tour.typed && tour.typed)) {
          ripple(node);
          node.click();
          await idle(run);
          if (stale()) return;
        }
        ui.next.disabled = false;
      } else if (step.do === "try") {
        // after the page's own handler has run, so what the player wrote is sent before the tour moves on
        node.addEventListener("click", () => setTimeout(() => { if (!stale()) go(tour.at + 1); }, 0), { once: true });
        return;                                  // never advances by itself: it is the player's turn
      }
    }
    if (tour.auto) {
      await sleep(AUTO_MS);
      if (!stale() && tour.auto) go(tour.at + 1);
    }
  }

  function onKey(event) {
    if (event.key === "Escape") { event.stopPropagation(); end(); }
  }

  async function end() {
    if (!tour) return;
    const { ui, copy } = tour;
    tour = null;
    if (window.speechSynthesis) speechSynthesis.cancel();
    document.removeEventListener("keydown", onKey, true);
    [ui.block, ui.ring, ui.pointer, ui.card].forEach((node) => node.remove());
    // Remove the practice copy and reload, which brings the player's own game back exactly as it was.
    try { await fetch(`/api/campaigns/${copy}`, { method: "DELETE" }); } catch (e) { /* removed at the next tour */ }
    location.reload();
  }

  // Join the practice copy as its main character, using the game's own steps.
  async function joinCopy(campaign) {
    stopWaiting();
    state.campaign = campaign;
    setCurrencyLabels(campaign);
    await _loadCampaignLanguage();
    document.querySelectorAll(".modal-overlay").forEach((m) => m.classList.add("hidden"));
    document.getElementById("chat-log").innerHTML = "";
    const who = await get(`/api/campaigns/${campaign.id}/protagonist-suggestion`);
    const attributes = {};
    for (const a of ["str", "dex", "con", "int", "wis", "cha"]) {
      attributes[a.toUpperCase()] = (who.suggested_attributes && who.suggested_attributes[`${a}_score`]) || 12;
    }
    const character = await post("/api/characters/", {
      campaign_id: campaign.id, name: who.name, race: "Human", character_class: who.character_class || "Fighter",
      personality_traits: who.personality_traits || "", ideals: who.ideals || "", bonds: who.bonds || "",
      flaws: who.flaws || "", protagonist_source_name: who.name, attributes, level: who.suggested_level || 1,
    });
    if (who.npc_id) await post(`/api/npcs/${who.npc_id}/absorb-into-character`, { character_id: character.id }).catch(() => {});
    await selectCharacter(character);
  }

  let starting = false;
  window.startTour = async () => {
    if (tour || starting) return;
    starting = true;
    const button = document.getElementById("tour-btn");
    button.disabled = true;
    button.textContent = "Setting up…";
    let made;
    try {
      made = await post("/api/campaigns/tour", {});
      await joinCopy(made.campaign);
    } catch (err) {
      alert(`The tour could not start: ${err.message}`);
      if (made) await fetch(`/api/campaigns/${made.campaign.id}`, { method: "DELETE" }).catch(() => {});
      location.reload();
      return;
    }
    button.disabled = false;
    button.textContent = "▶ Show me how";
    starting = false;
    tour = { steps: made.steps, at: 0, run: 0, auto: false, speak: false, typed: "", copy: made.campaign.id };
    tour.ui = build();
    document.addEventListener("keydown", onKey, true);
    go(0);
    follow();
    tour.ui.next.focus();
  };

  fetch("/api/campaigns/tour").then((r) => r.json()).then((found) => {
    if (found.available) document.getElementById("tour-btn").classList.remove("hidden");
  }).catch(() => {});
})();
