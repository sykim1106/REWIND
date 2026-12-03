# Human evaluation

This directory documents the human evaluation of REWIND: the six rating tasks, the interface the raters used and an offline demo of the interface.

Contents

| Path | What it is |
|---|---|
| `tasks.md` | Tasks A–F: question, answer options, item counts, time limit, what each task measures |
| `guide.pdf` | Study guide (one page per task with a screenshot of the English interface) |
| `figures/task{A..F}.gif`, `figures/task{A..F}.png` | Animation and screenshot of each task |
| `demo/` | Offline demo of the six tasks (one item each) — `python serve.py`, then open http://127.0.0.1:8765/ |

## Task screens

**Part 1 · A · Real or AI** — Is this from a real match, or AI-generated?

![Task A](figures/taskA.gif)


**Part 2 · B · Blind comparison** — From the BLUE *role*'s (*champion*) point of view, which play is better?

![Task B](figures/taskB.gif)


**Part 3 · C · Labeled comparison** — Same question as Part 2; the sides are labelled ACTUAL / AI PICK.

![Task C](figures/taskC.gif)

**Part 4 · D · Executability** — In the comparison window, whose movement could not be executed in a real game? Select every such player, or "None".

![Task D](figures/taskD.gif)


**Part 5 · E · Teamfight or not** — Is this a teamfight?

![Task E](figures/taskE.gif)

**Part 6 · F · Who dies?** — Who will die in the fight right after this clip? Select every player you expect to die, or "None".

![Task F](figures/taskF.gif)

## Procedure

Raters first choose their main role (Top, Jungle, Mid, ADC, Support); the champion playing that role on the coached (blue) team is highlighted in every clip and the Part 2–3 question is asked from that champion's point of view. Each part starts with an instruction screen, followed by one practice item with numbered on-screen steps, then the study items. Every item has a 20-second limit; a timed-out item may be retried once. Answers are saved when pressed and cannot be changed. See `tasks.md` for the six tasks and the clip structure.

## Rendering of the clips

The study interface draws each situation from the same per-frame data that the models use: positions of the ten players, health, level, cooldowns and death flags. Two renderers exist.

**3D view (used in the study).** The default view is a 3D rendering of Summoner's Rift with animated champion models, drawn with [three.js](https://threejs.org/) r170 (MIT; bundled locally, no CDN) and its `meshopt_decoder` (MIT). The terrain mesh was converted from the game client's map geometry (`base_srx.mapgeo`, patch 16.8) with an in-house converter written from the format references of [LeagueToolkit](https://github.com/LeagueToolkit/LeagueToolkit), [CDTB](https://github.com/CommunityDragon/CDTB) and [FrankTheBoxMonster's MAPGEO/NGRID converters](https://github.com/FrankTheBoxMonster); the walkable-height map comes from the client's navigation grid (`.aimesh_ngrid`) through the same converter. Champion models (skin 0 mesh, skeleton, idle/run/death animations, 512 px textures) were converted from the client's champion archives with the same in-house tooling and compressed with [gltfpack](https://github.com/zeux/meshoptimizer) (MIT). Above each champion a fixed-size sprite shows the portrait and a health bar; a team-coloured ring marks the feet; the last 18 frames of movement (60 for the highlighted champion) are drawn as a trail; off-screen champions are pinned to the screen edge. Paired clips share one camera; a toggle switches between an overhead whole-map view and a fight-centred view.

**2D view (fallback in the study; used by the offline demo).** The same data drawn on a 2D canvas over the in-game minimap: the minimap image is Riot Data Dragon `map11.png` (version 16.18.1), champion portraits are Data Dragon champion icons, role icons come from CommunityDragon's static assets. World coordinates map linearly onto the 512 px minimap (world range 60–14,860 units, y flipped); the default camera shows the whole map and a "fight zoom" centres on the median position of the last 20 frames with a half-width of at least 3,200 units. Recorded positions update every few frames, so before drawing, each player's cumulative path distance is smoothed in time (Gaussian, σ = 2.5 frames, path points unchanged) and recall/teleport jumps (steps over 400 units summing to more than 1,500 units) are shown as a single jump; trails break at jumps over 600 units. Dead champions keep their last position and are greyed out with a cross.

Fonts in the interface: Inter Tight and Pretendard (both SIL OFL).

Game-derived assets (map geometry, champion models, minimap image, portraits, spell and role icons) are Riot Games' property and are **not redistributed** here. The offline demo therefore uses the 2D renderer and loads the minimap and portraits from Data Dragon at run time; without network access it draws a plain grid and champion initials instead.

## Figures

`figures/` was captured from the English version of the study's tutorial pages with headless Chrome (viewport 1920 × 1080, device scale 1, role "Mid"). Before each capture the service name, navigation logo, contact links and tutorial markers were hidden by injected CSS, and the image was cropped to the task area (question, side panels, clip, controls and answer row). The screenshots show the 3D view; the offline demo shows the same items in the 2D view. The animations (`task{A..F}.gif`) step through the same clips every half frame from the start of the lead-up to the end of the comparison window with the interface's interpolation between recorded frames, cropped to the same task area and scaled to 720 px wide (560 px for Task E), with the clock hidden.

## Offline demo

```
cd demo
python serve.py            # http://127.0.0.1:8765/  (any port: python serve.py 8080)
```

The demo serves static files only and records nothing. It contains one item per task (`demo/data/items.json`, `context.json`), the fixed item order and side assignment of the tutorial session (`session.json`) and the answer key used to reveal the truth after an answer (`answers.json`). There is no clock in the demo.

The items of Parts 1–4 and 6 were chosen from the 944 recommendation fights by a fixed rule rather than at random: the match is not used by any main-study stimulus set; no player moves more than 400 units in one frame; the fight has at least six members; and both the recorded and the recommended movement have a corner rate (turns of more than 45° on the path simplified with a 40-unit tolerance, per alive player and second) at or below the pool median (0.353 observed, 0.426 recommended). Of the 13 eligible fights the five smoothest were taken, one per task. The Part 5 item is recorded play and was not re-selected. The demo renderer applies the same light display smoothing to both versions of every clip (a Gaussian over position with σ = 1.5 frames, after the teleport handling and the time re-sampling described above); the data files are unchanged by it.
