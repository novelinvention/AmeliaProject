// The campaign builder: the story workshop inside the Campaigns window (app/api/campaign_builder.py).
// Uses $, get and post from app.js. Everything from the user or the model is set as text, never as HTML.
(() => {
  const LABELS = {
    title: "Title", premise: "Premise", protagonist: "Protagonist", protagonist_goal: "What the protagonist wants",
    antagonist: "Antagonist", antagonist_motive: "Why the antagonist does it", stakes: "What is at stake",
    setting: "Setting", tone: "Tone", length: "Length", balance: "Action, talk and investigation",
    fights: "Fights", content_limits: "Content limits", learning_theme: "Learning theme",
    character: "Characters", place: "Places", act: "Acts", ending: "Endings", detail: "Other details",
  };
  const STORY = ["title", "premise", "protagonist", "protagonist_goal", "antagonist", "antagonist_motive", "stakes",
    "setting", "tone", "length", "balance", "fights", "content_limits", "learning_theme"];

  let state = null;        // the draft as the server last sent it
  let questions = null;    // waiting questions, or null
  let editing = "";        // id of the item being edited
  let busy = false;
  let timer = null;

  // ---- small helpers -------------------------------------------------------
  function el(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "onclick") node.onclick = v;
      else if (k === "class") node.className = v;
      else node.setAttribute(k, v);
    }
    node.append(...children.filter(c => c !== null && c !== undefined));
    return node;
  }
  const button = (text, onclick, cls = "btn-secondary", title = "") =>
    el("button", { class: `btn ${cls}`, onclick, title }, text);
  const body = () => $("builder-body");
  const pin = () => _campaignsPin;
  const url = (path) => `/api/builder/${encodeURIComponent(state.name)}/${path}`;

  function status(text, isError = false) {
    const box = $("builder-status");
    clearInterval(timer);
    box.textContent = text;
    box.classList.toggle("hidden", !text);
    box.classList.toggle("error", isError);
  }

  // Run one request, waiting for its job when it needs the model. Returns the result, or null on failure.
  async function call(path, payload, label) {
    if (busy) return null;
    busy = true;
    body().classList.add("busy");
    const started = Date.now();
    try {
      let result = await post(path, { pin: pin(), ...payload });
      if (result && result.job) {
        const tick = () => { $("builder-status").textContent = `${label} ${Math.round((Date.now() - started) / 1000)}s`; };
        status(label);
        timer = setInterval(tick, 1000);
        const id = result.job;
        for (;;) {
          await new Promise(r => setTimeout(r, 1200));
          const job = await get(`/api/builder/jobs/${id}`);
          if (job.status === "failed") throw new Error(job.error);
          if (job.status === "done") { result = job.result; break; }
        }
      }
      status("");
      return result;
    } catch (err) {
      status(err.message, true);
      return null;
    } finally {
      busy = false;
      body().classList.remove("busy");
    }
  }

  function textBox(placeholder, rows = 3) {
    return el("textarea", { class: "builder-text", rows: String(rows), placeholder });
  }

  function filePicker(into) {
    const input = el("input", { type: "file", accept: ".txt,.md,text/plain", class: "builder-file" });
    input.onchange = async () => { if (input.files[0]) into.value = await input.files[0].text(); };
    return el("label", { class: "builder-note" }, "or load a text file: ", input);
  }

  // ---- start ---------------------------------------------------------------
  async function showStart() {
    state = questions = null;
    editing = "";
    const idea = textBox("A sentence, a setting, a character, or your whole story. As much or as little as you like.", 9);
    const drafts = el("div", { class: "builder-drafts" });
    body().replaceChildren(
      el("p", {}, "Tell me what you have in mind. I will fill in the rest, and nothing is built until you say so."),
      idea, filePicker(idea),
      el("div", { class: "btn-row" }, button("Start", () => begin(idea.value), "btn-primary")),
      drafts);
    const result = await call("/api/builder/projects", {}, "Loading…");
    if (!result || !result.projects.length || state) return;
    drafts.append(el("h3", {}, "Your drafts"), ...result.projects.map(p =>
      button(p.approved ? `${p.title} ✓ approved` : p.title, () => openDraft(p.name), "btn-import")));
  }

  async function openDraft(name) {
    const result = await call(`/api/builder/${encodeURIComponent(name)}/state`, {}, "Opening…");
    if (!result) return;
    state = result;
    if (state.building) watchBuild(state.building);
    else showWorkshop();
  }

  async function begin(text) {
    if (!text.trim()) { status("Write an idea first.", true); return; }
    const result = await call("/api/builder/pitches", { text }, "Thinking up some directions…");
    if (!result) return;
    if (result.pitches && result.pitches.length) showPitches(text, result.pitches);
    else await draftFrom(text, "");
  }

  function showPitches(text, pitches) {
    const mix = textBox("…or describe a mix of them, or something else.", 3);
    body().replaceChildren(
      el("p", {}, "Some directions this could go. Pick one, mix them, or leave it to me."),
      ...pitches.map(p => el("div", { class: "builder-card" },
        el("h3", {}, p.title || ""), el("p", {}, p.summary),
        button("Use this one", () => draftFrom(text, `${p.title || ""}: ${p.summary}`), "btn-primary"))),
      mix,
      el("div", { class: "btn-row" },
        button("Back", showStart),
        button("Surprise me", () => draftFrom(text, pitches[0].summary)),
        button("Use my mix", () => mix.value.trim()
          ? draftFrom(`${text}\n\n${mix.value.trim()}`, pitches.map(p => p.summary).join("\n"))
          : status("Describe the mix first.", true), "btn-primary")));
  }

  async function draftFrom(text, chosen) {
    const result = await call("/api/builder/start", { text, chosen }, "Writing the draft…");
    if (!result) return;
    state = result;
    showWorkshop();
    await askQuestions();
  }

  // ---- workshop ------------------------------------------------------------
  // Take a new state from the server and redraw. Old questions may no longer fit, so they are dropped.
  function update(result) {
    if (!result) return false;
    state = result;
    questions = null;
    editing = "";
    showWorkshop();
    return true;
  }

  async function act(path, payload, label = "Working on it…") {
    return update(await call(url(path), payload, label));
  }

  async function askQuestions() {
    const result = await call(url("questions"), {}, "Thinking of what to ask…");
    if (!result) return;
    questions = result.questions;
    showWorkshop();
  }

  function itemCard(item) {
    const label = item.name || (STORY.includes(item.id) ? LABELS[item.id] : "");
    const waiting = state.held[0]?.id === item.id;
    const card = el("div", { class: `builder-item ${item.source}${state.changed.includes(item.id) ? " changed" : ""}${waiting ? " waiting" : ""}` },
      el("div", { class: "builder-item-head" },
        el("strong", {}, label),
        el("span", { class: `builder-badge ${item.source}` }, item.source !== "yours" ? "suggested" : item.expanded ? "yours + added" : "yours"),
        item.locked ? el("span", { class: "builder-badge" }, "locked") : null));
    if (editing === item.id) {
      const name = el("input", { class: "builder-name", value: item.name, placeholder: "Name (optional)" });
      const text = textBox("", 4);
      text.value = item.text;
      card.append(name, text, el("div", { class: "btn-row" },
        button("Cancel", () => { editing = ""; showWorkshop(); }),
        button("Save", () => act("item", { action: "edit", id: item.id, name: name.value, text: text.value }), "btn-primary")));
      return card;
    }
    const tool = (icon, title, action) => button(icon, action, "builder-tool", title);
    const required = STORY.includes(item.id) && item.id !== "learning_theme";
    card.append(el("p", {}, item.text), el("div", { class: "builder-tools" },
      tool("✎", "Write this yourself", () => { editing = item.id; showWorkshop(); }),
      tool(item.locked ? "🔒" : "🔓", item.locked ? "Unlock" : "Keep this as it is",
        () => act("item", { action: item.locked ? "unlock" : "lock", id: item.id })),
      item.source === "yours" || item.locked ? null
        : tool("🎲", "Suggest something else", () => act("item", { action: "reroll", id: item.id }, "Rethinking that…")),
      required ? null : tool("🗑", "Remove", () => { if (confirm(`Remove "${label || item.id}"?`)) act("item", { action: "remove", id: item.id }); })));
    return card;
  }

  function draftColumn() {
    const column = el("div", { class: "builder-draft" });
    let last = "";
    for (const item of state.items) {
      const section = STORY.includes(item.id) ? "story" : item.section;
      if (section !== last) {
        column.append(el("h3", {}, section === "story" ? "The story" : LABELS[section] || section));
        last = section;
      }
      column.append(itemCard(item));
    }
    return column;
  }

  // What to call an item in a sentence: "Stakes", "Character: Old Tom", "Act 1", "Place: cave".
  function itemLabel(id, name) {
    const [section, key] = id.split(":");
    if (!key) return LABELS[id] || id;
    const kind = { character: "Character", place: "Place", act: "Act", ending: "Ending", detail: "Detail" }[section];
    if (section === "act" && /^\d+$/.test(key)) return name ? `Act ${key}: ${name}` : `Act ${key}`;
    return `${kind || section}: ${name || key.replace(/_/g, " ")}`;
  }

  function heldPanel() {
    const op = state.held[0];
    const item = state.items.find(i => i.id === op.id);
    const label = itemLabel(op.id, item?.name);
    const removing = op.op === "remove";
    const renamed = !removing && op.name && op.name !== item?.name;
    const why = item?.locked ? "You locked this" : "This came from what you wrote";
    const version = (heading, text) => el("div", { class: "builder-version" }, el("strong", {}, heading), el("p", {}, text));
    return el("div", { class: "builder-card builder-held" },
      el("h3", {}, `${removing ? "Remove" : "Change"} “${label}”?`),
      el("p", { class: "builder-note" }, `${why}, so I have not ${removing ? "removed" : "changed"} it without asking. It is outlined in the draft.`
        + (state.held.length > 1 ? ` ${state.held.length} changes are waiting; this is the first.` : "")),
      version("It says now", op.old),
      removing ? null : version("Proposed wording", op.text),
      renamed ? el("p", {}, `It would also be renamed to “${op.name}”.`) : null,
      el("div", { class: "btn-row" },
        button("Keep mine", () => act("held", { allow: false })),
        button(removing ? "Remove it" : "Use the new wording", () => act("held", { allow: true }), "btn-primary")));
  }

  function questionPanel() {
    if (!questions) {
      return el("div", { class: "builder-card" },
        button("Ask me questions", askQuestions, "btn-primary"));
    }
    if (!questions.length) {
      return el("div", { class: "builder-card" },
        el("p", {}, "I have nothing more to ask. Review it when you are ready."));
    }
    const rows = questions.map((q, i) => {
      const own = el("input", { class: "builder-name",
        placeholder: q.confirm ? "Your own version (blank = keep this)" : "Your answer (blank = you decide)" });
      const picks = q.options.map(option => {
        const radio = el("input", { type: "radio", name: `builder-q${i}` });
        radio.onchange = () => { own.value = option; };
        return el("label", { class: "builder-option" }, radio, ` ${option}`);
      });
      return { q, own, node: el("div", { class: "builder-question" }, el("p", {}, q.question), ...picks, own) };
    });
    const send = () => act("answers", { answers: rows.map(r => ({ ...r.q, reply: r.own.value })) })
      .then(ok => { if (ok && !state.held.length) askQuestions(); });
    return el("div", { class: "builder-card" },
      el("h3", {}, "A few questions"), ...rows.map(r => r.node),
      el("div", { class: "btn-row" }, button("Send answers", send, "btn-primary")));
  }

  function changePanel() {
    const change = textBox('Change something in plain words, e.g. "make the baron a woman".', 3);
    const own = textBox("Paste your own version of the story. It replaces the draft (undo brings it back).", 6);
    return el("div", { class: "builder-card" },
      change,
      el("div", { class: "btn-row" },
        button("Undo", () => act("undo", {}, "Going back…")),
        button("Make the change", () => change.value.trim()
          ? act("change", { text: change.value }) : status("Say what to change.", true), "btn-primary")),
      el("details", {}, el("summary", {}, "Replace it with my own story"), own, filePicker(own),
        el("div", { class: "btn-row" }, button("Replace the draft", () => own.value.trim()
          ? act("rewrite", { text: own.value }, "Reading your story…") : status("Write your version first.", true)))));
  }

  function showWorkshop() {
    const scrolled = body().querySelector(".builder-draft")?.scrollTop || 0;
    const title = state.items.find(i => i.id === "title")?.text || state.name;
    const side = el("div", { class: "builder-side" },
      state.held.length ? heldPanel() : questionPanel(),
      changePanel());
    body().replaceChildren(
      el("p", { class: "builder-note" }, `${title} — saved as you go.${state.approved ? " Approved ✓" : ""}`),
      el("div", { class: "builder-columns" }, draftColumn(), side),
      el("div", { class: "btn-row" },
        button("Other drafts", showStart),
        button("Review and build →", review, state.approved ? "btn-secondary" : "btn-primary"),
        state.approved ? button(state.built ? "Build again" : "Build campaign", build, "btn-primary") : null));
    const column = body().querySelector(".builder-draft");
    column.scrollTop = scrolled;
    const waiting = column.querySelector(".builder-item.waiting");
    if (waiting && !editing) column.scrollTop += waiting.getBoundingClientRect().top - column.getBoundingClientRect().top;
  }

  // ---- review and permission -----------------------------------------------
  async function review() {
    if (state.held.length) { status("First answer the change waiting on the right.", true); return; }
    const result = await call(url("review"), {}, "Checking the whole story…");
    if (!result) return;
    state = result;
    showReview();
  }

  function showReview() {
    const count = (s) => state.items.filter(i => i.section === s).length;
    const fights = state.items.find(i => i.id === "fights")?.text || "not set";
    const problems = state.contradictions.map(c => el("div", { class: "builder-card builder-held" },
      el("p", {}, c.problem), c.fix ? el("p", {}, `Suggested fix: ${c.fix}`) : null,
      c.fix ? button("Use this fix", () => act("change", { text: `Settle this: ${c.problem} ${c.fix}` }), "btn-primary") : null));
    const yes = button("Yes, proceed", approve, "btn-primary");
    yes.disabled = state.missing.length > 0;
    body().replaceChildren(
      el("p", {}, "This is what I will build from."),
      el("div", { class: "builder-columns" }, draftColumn(),
        el("div", { class: "builder-side" },
          el("div", { class: "builder-card" },
            el("p", {}, `${count("act")} act(s), ${count("character")} characters, ${count("place")} places, ${count("ending")} endings.`),
            el("p", {}, `Fights: ${fights}`),
            state.missing.length ? el("p", {}, `Still missing: ${state.missing.join(", ")}`) : null),
          ...problems,
          el("div", { class: "builder-card" },
            el("h3", {}, "Proceed with building this?"),
            el("div", { class: "btn-row" }, button("Not yet, keep editing", () => update(state)), yes)))));
  }

  async function approve() {
    const result = await call(url("approve"), { version: state.version }, "Saving…");
    if (!result) return;
    state = result;
    body().replaceChildren(
      el("div", { class: "builder-card" },
        el("h3", {}, "Approved and saved ✓"),
        el("p", {}, "Building the playable campaign (first act) takes 10 to 15 minutes."),
        el("div", { class: "btn-row" },
          button("Back to the draft", () => update(state)), button("Build the campaign", build, "btn-primary"))));
  }

  // ---- build ---------------------------------------------------------------
  async function build() {
    if (busy) return;
    try {
      const result = await post(url("build"), { pin: pin() });
      await watchBuild(result.job);
    } catch (err) {
      status(err.message, true);
    }
  }

  // Follow a build to its end, showing what it is doing. The page can be closed; the build carries on.
  async function watchBuild(id) {
    busy = true;
    const title = state.items.find(i => i.id === "title")?.text || state.name;
    const lines = el("pre", { class: "builder-log" });
    const heading = el("h3", {}, `Building ${title}…`);
    const note = el("p", {}, "This takes 10 to 15 minutes. You can close this window and come back.");
    const buttons = el("div", { class: "btn-row" }, button("Close", closeCampaignBuilder));
    body().replaceChildren(el("div", { class: "builder-card" }, heading, note, lines, buttons));
    const started = Date.now();
    status("Building…");
    timer = setInterval(() => {
      $("builder-status").textContent = `Building… ${Math.round((Date.now() - started) / 1000)}s`;
    }, 1000);
    let job = { status: "running" };
    try {
      while (job.status === "running") {
        await new Promise(r => setTimeout(r, 1500));
        job = await get(`/api/builder/jobs/${id}`);
        const text = (job.log || []).join("\n");
        if (text !== lines.textContent) { lines.textContent = text; lines.scrollTop = lines.scrollHeight; }
      }
    } catch (err) {
      job = { status: "failed", error: err.message };
    }
    busy = false;
    status("");
    const done = job.status === "done";
    state.building = null;
    state.built = state.built || done;
    heading.textContent = done ? `${title} is built ✓` : "The build stopped";
    note.textContent = done ? "Pick it in Campaigns to play it."
      : `${job.error}\n\nFinished stages are saved; building again continues from there.`;
    note.classList.add("builder-result");
    buttons.replaceChildren(
      button("Back to the draft", () => update(state)),
      done ? button("Close", closeCampaignBuilder, "btn-primary") : button("Try again", build, "btn-primary"));
    if (done && typeof loadTemplateList === "function") loadTemplateList();
  }

  // ---- open and close ------------------------------------------------------
  window.openCampaignBuilder = () => {
    $("builder-modal").classList.remove("hidden");
    if (busy) return;              // a job or a build is on screen; leave it and its clock alone
    status("");
    if (state) showWorkshop(); else showStart();
  };
  window.closeCampaignBuilder = () => $("builder-modal").classList.add("hidden");

  get("/api/builder/available")
    .then(r => $("builder-entry").classList.toggle("hidden", !r.available))
    .catch(() => {});
})();
