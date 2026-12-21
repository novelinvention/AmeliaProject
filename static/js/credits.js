// Music credits (campaign.yaml `music.credits`), shown in BOTH the About window and the Music window.
//
// Free music is usually Creative Commons "by": no payment or permission needed, but the player has to be able to see
// who made it. Built from DOM nodes with textContent only (no innerHTML), and a link is only ever made for a plain
// http(s) URL -- the server already drops anything else, this is the second check.
//
//   renderMusicCredits(box, credits, fallbackText)
//     credits       [{artist, url, license, license_url, tracks: [title, ...]}, ...]
//     fallbackText  the older single-line `music.credit`, shown when there is no list
//   returns true if anything was drawn (the caller hides the box otherwise).

function _creditLink(text, url) {
  let ok = false;
  try {
    const u = new URL(url, window.location.href);
    ok = u.protocol === "http:" || u.protocol === "https:";
  } catch (e) { ok = false; }
  if (!ok) return document.createTextNode(text);
  const a = document.createElement("a");
  a.href = url;
  a.target = "_blank";
  a.rel = "noopener noreferrer";
  a.textContent = text;
  return a;
}

function renderMusicCredits(box, credits, fallbackText) {
  if (!box) return false;
  box.textContent = "";
  const list = Array.isArray(credits) ? credits.filter(c => c && typeof c.artist === "string" && c.artist) : [];
  if (!list.length) {
    const line = typeof fallbackText === "string" ? fallbackText.trim() : "";
    box.textContent = line;
    return line !== "";
  }
  const head = document.createElement("div");
  head.textContent = "Music credits";
  head.style.fontWeight = "600";
  head.style.marginBottom = "3px";
  box.appendChild(head);
  for (const c of list) {
    const row = document.createElement("div");
    row.style.marginBottom = "3px";
    const titles = Array.isArray(c.tracks) ? c.tracks.filter(t => typeof t === "string" && t) : [];
    row.appendChild(document.createTextNode(
      titles.length ? titles.map(t => "“" + t + "”").join(", ") + " by " : "Music by "));
    row.appendChild(c.url ? _creditLink(c.artist, c.url) : document.createTextNode(c.artist));
    if (c.license) {
      row.appendChild(document.createTextNode(" — "));
      row.appendChild(c.license_url ? _creditLink(c.license, c.license_url) : document.createTextNode(c.license));
    }
    box.appendChild(row);
  }
  return true;
}
