# Change log

## 0.0.13 technology preview (2027-01-01)

- Speak your action: a 🎤 button beside the action line turns what you say into text, on your computer. You read it and
  press Enter. It needs a one-time model download. While you record, a bar shows how loud you are, and ▾ beside the
  button lets you choose the microphone.
- Hands-free: once you have chosen a microphone, you can have the game record whenever you speak, without clicking.
  The words still wait on the action line for you to press Enter.
- Background music pauses while you speak.
- A slider under the level bar sets what counts as silence, if the automatic level does not suit your microphone.
- A game open to your network also serves `https` on port 8443, and other computers are moved there from port 8000,
  so the microphone works for them. The game makes its own certificate, which each browser asks you to accept once.
  Allow port 8443 in the host's firewall.

## 0.0.12 technology preview (2027-01-01)

- **New, and still in testing: play together.** Others on your local network can join your game (up to 4 players, 6 at
  most). See "Playing together" in the [user guide](USER_GUIDE.md). Expect rough edges.
  - In a story the first player is the main character, and later players make characters of their own.
  - Players in the same room hear the same conversation, and can ask about what they heard.
  - Players can fight side by side: join a fight, Help an ally, give them a potion, or leave while the others fight on.
  - Players cannot attack each other.
- Fixed: a potion drunk during a fight could lose its healing on the next turn.
- Dodge now makes you harder to hit, and a potion can be drunk as your turn. The Dash button, which did nothing, is
  gone.
- Something loud or violent that the people present were not expecting now gets a reaction from everyone there, not
  just one or two of them.
- Firing a gun into a wall, ceiling or the air when nobody expects it sours the mood of everyone who saw it.
- Minimap pictures suit the setting: science fiction stories get their own set (bridge, airlock, engine room,
  lunar surface and more), and other stories gain cells, ruins, rooftops, streets, offices and shops.

## 0.0.11 technology preview (2026-12-31)

- The language menus now list only English and the languages you have installed.
- New: [how to add other languages](docs/LANGUAGES.md), with one command for Windows and Linux.
- Fixed: the Spanish, French and Japanese voice downloads had stopped working because the voices moved. Chinese is
  fetched in the version the game can speak, and Japanese now installs the library it needs.
- Characters now keep their own voices in translated games. Before, their lines were usually read by the narrator.
- Only voices made for the chosen language are used. Where there are too few (Chinese and Korean have one), characters
  share them rather than borrowing an English voice.
- Fixed: lines in Russian, Japanese, Chinese and Korean could be passed over by the code that splits speech into voices.
- A game in another language now starts with a note on its limits: translation, speed and voices.
- A note for educators and teachers in the README.

## 0.0.10 technology preview (2026-12-29)

- Web searches are now off unless you turn on **Allow web searches** in the Campaigns menu.
- With them on, you are shown what the narrator or Arch wants to look up, and it is sent only if you say yes to that
  search. No PIN is needed. Before, Arch could search without asking.
- The privacy notice now says so.

## 0.0.9 technology preview (2026-12-29)

- The narrator's voice now matches the sex of the story character you play: Alba for a woman, Northern English Male for
  a man. A voice you pick from the menu is remembered for that character. A character you create yourself keeps your
  usual voice.
- Moving the speed slider no longer changes your usual voice.
- The small voice download now includes Northern English Male.

## 0.0.8 technology preview (2026-12-29)

- More things call for a skill check: listening at a door, following tracks, spotting a lie, bluffing, calming an
  animal, deciphering, remembering, holding your breath and staying awake.
- How far the story may leave the book now decides how much you roll. *Match the book* rolls only for physical risk,
  *Faithful* adds searching and dealing with people, and the higher settings roll for anything with a check.
- Trying the same thing again in the same place keeps the first result. Looking through your own pack, ordering a drink
  and climbing the stairs no longer roll.
- When you speak to nobody in particular, not everyone present answers.
- Asking "What happens now?" gets you the story's real next step.
- Someone calling from far away is no longer described as being in the room. In Lasso, a game already being played
  keeps the old behaviour: start a new one.
- A question with "Mr." in it no longer leaves half of itself on screen.
- An empty room no longer says a search turned something up.

## 0.0.7 technology preview (2026-12-29)

- A suit scan shows its skill check again. The scan still tells you what it found, whatever the roll.

## 0.0.6 technology preview (2026-12-28)

- Importing is closer to one command: `./setup.sh --art` (`Setup.bat art`) sets up picture generation, and
  `tools/finish_campaign.py` checks an imported story, draws its pictures and adds credited music.
- A new illustrated guide to importing a book with Claude Code (`docs/import_guide`).
- Drawing pictures no longer fails on the low-memory setting.
- A new story: The Speckled Band, a Sherlock Holmes mystery from Arthur Conan Doyle's book. It has a murder and some
  frightening moments.
- Two new story genres, historical adventure and children's story, neither with magic. The Hunt for Black-beard is now
  historical; The Road of Yellow Brick, The Wind in the Willows and The Princess and the Goblin are children's stories.
- The Goblins Under the Mountain is now named for its book: The Princess and the Goblin.
- A new picture for the path goblin.
- Using a suit function no longer rolls a skill check as well, and a scan always tells you what it found.
- A line of speech is no longer told twice, and clicking a portrait works while the narrator is reading aloud.
- New sample videos for the stories.
- The trading post checkbox is greyed for stories that begin in their own first scene.
- When a story step is completed by walking into a room, or by Continue to the next scene, its narration is now shown.
- Hint: when the item a step asks for is in another room, it sends you there. A story step can give its own tip in
  place of the room's, and The Speckled Band now has one for each step.
- The Speckled Band: each step now tells you what you have learned and what it means, and the story ends with the
  full explanation from the book. A story already being played keeps the old scenes: start a new one.
- What a story step tells you when you walk in or pick something up is shown as narration, and read aloud if
  auto-read is on.
- A repeated line that is removed now takes its whole speaker tag with it (no more bare "Dr. Watson says.").
- The Speckled Band: events at Baker Street happen in the right order, the shutters are barred once, and the opening
  scenes are clearer.
- A new typeface choice for story themes: Baskerville (Libre Baskerville, SIL Open Font License).
- A story can carry a dedication, shown at the foot of its About page.
- The narrator can no longer move your belongings to someone else unless you offer them or the story says they were taken.
- "Sidearm", "handgun" and "firearm" now count as a pistol you are carrying.
- Fewer repeated lines: your own words are not said back to you, and narration no longer restates what someone just said.
- A new story: Lasso, a science fiction adventure by Mike Coville, published with the author's permission. It was the
  first book ever tested with the engine.
- Every story now has an ending: finish it and "See how it ends" tells the book's finale, read aloud if you like, then
  points to new campaigns and to creating your own.
- The book cover shows again in the About window.
- A weapon that fires bullets is narrated as one, and Start Combat is hidden in rooms where no fight is possible.
- A story character can be called by a nickname or a title, and the hero's own lines from the book are kept.

## 0.0.5 technology preview (2026-12-27)

- The game now checks GitHub for a newer version and shows a notice with links to this change log and the project page.
  Nothing leaves your computer except this check, which sends nothing about you or your story. Turn it off with
  `check_for_updates: false` under `app:` in `config.yaml`.
- The welcome screen now shows the large logo with the version under it, followed by that privacy note.

## 0.0.4 technology preview (2026-12-27)

### Stories

Five stories adapted from public-domain books are now included beside The Electron Emissary, for **six campaigns
available for testing**. Each has its own pictures, music, colors and About page.

| Campaign | Adapted from |
|---|---|
| The Road of Yellow Brick | L. Frank Baum, *The Wonderful Wizard of Oz* (1900) |
| The Wind in the Willows | Kenneth Grahame, *The Wind in the Willows* (1908) |
| The Princess and the Goblin | George MacDonald (1872) |
| Castle Dracula | Bram Stoker, *Dracula* (1897), first four chapters |
| The Hunt for Black-beard | Captain Charles Johnson, *A General History of the Pyrates* (1724) |

**These five have not been independently screened.** Please report problems: see the README.

### Look and feel

- New Amelia Project logo in the header and on the start screen, in each story's colors.
- Each story has its own colors and heading lettering; a **Theme** button changes them (saving needs the PIN).
- Character portraits are separate cards: up to five at once, arrows to see more, and a click shows their details.
- The area map keeps true compass directions and shows an icon for each place; click a place to walk there.
- The story name at the top opens the book's About page.
- The Conditions heading appears only when your character has a condition.
- Less used buttons moved into a menu.
- Second portraits that change with the story chapter or during a fight.

### Characters and story

- A story's race list comes from its own characters, and starts on the protagonist's race.
- Speaking to someone who is not in the room is answered plainly.
- Characters who leave a room are shown and narrated leaving.
- A story can have things its rooms refuse to let you do.
- A fight settled another way can no longer be started afterwards.
- A defeated foe the story keeps alive leaves no body behind.
- After a defeat you wake somewhere you can get back from.
- Taking something that is not there says so; higher improvisation settings still allow invented objects.
- Story steps complete at once when you arrive, pick something up or say the right thing.

### Narration and voices

- Fewer lines given to the wrong speaker, and fewer stray labels or repeated text in replies.
- Ladies, women and girls get female voices; beasts growl instead of talking.
- The narrator is kept to the time of day and to speaking in the first person for characters.
- The chapter pop-up waits until you have read the reply.

### Fonts

- UnifrakturMaguntia, Orbitron, Courgette and IM Fell English (SIL Open Font License 1.1).

### Known limits

- The narrator is a small AI model: it can repeat a line or invent small details.
- Some places on the map show a plain doorway icon.

### After updating

Restart the game, then reload the page. Story fixes apply to new or restarted campaigns; restarting erases that
campaign's progress.
