# Human evaluation — tasks A–F

Every rater completes the six parts in order. Each item shows a clip of one recorded teamfight situation: a **lead-up** of 32 frames of the recorded play, followed by a **comparison window** of 32–68 frames that ends at the first death of the fight (Part 5 clips are 32 + 75 frames). In the comparison window the clip shows either the recorded play or the movement recommended by REWIND for the same situation; the lead-up is identical in both versions. Frames are shown at the recording interval (0.092–0.128 s per frame; the interval is stored per situation).

Side panels show, for every player, health, level, kills/deaths/assists and the Q/W/E/R and summoner-spell cooldowns. Cooldowns freeze at the start of the comparison window; the panels' health follows the clip. The coached team is always blue, and within it the champion playing the rater's own role is highlighted in orange.

Rules shared by all parts: 20 seconds per item (the clock starts with the clip; an item that times out can be retried once); answers are final once pressed; items can be re-watched but not re-answered.

| Part | Task | Question | Answer options | Items in the main study | What it measures |
|---|---|---|---|---|---|
| 1 | **A · Real or AI** | Is this from a real match, or AI-generated? | REAL MATCH · AI-GENERATED | 50 (25 situations × {recorded, recommended}) | Whether recommended movement is distinguishable from recorded play (realism) |
| 2 | **B · Blind comparison** | From the BLUE *role*'s (*champion*) point of view, which play is better? | ◀ LEFT IS BETTER · ABOUT THE SAME · RIGHT IS BETTER ▶ | 25 pairs | Preference for the recommended movement without labels |
| 3 | **C · Labeled comparison** | Same as Part 2; sides are labelled ACTUAL / AI PICK | same as Part 2 | 25 pairs (different situations from Part 2) | Preference with labels shown |
| 4 | **D · Executability** | In the comparison window, whose movement could not be executed in a real game? Select every such player, or "None". | click player rows, then SUBMIT · NONE | 50 clips (one version per situation per rater, alternating recorded/recommended) | Executability of the movement: walls, impossible speed, passing through bodies |
| 5 | **E · Teamfight or not** | Is this a teamfight? | YES — A TEAMFIGHT · NO — NOT A TEAMFIGHT | 50 (25 teamfights + 25 non-teamfight scenes, recorded play only) | Agreement with the paper's teamfight definition |
| 6 | **F · Who dies?** | Who will die in the fight right after this clip? Select every player you expect to die, or "None". | click player rows, then SUBMIT · NONE | 25 clips (one version per situation per rater) | Agreement between raters and the death predictor (TFGN) |

Scoring used in the paper's expert study (Section 5.2.7): Part 1 is reported as accuracy and as the share of recommended clips judged real; Parts 2–3 as the mean of −1/0/+1 preference for the recommended clip (the side order is randomised per rater) and as the number of situations with a positive mean. The per-item aggregates are in `results/` and `analysis.py` recomputes these numbers together with inter-rater agreement (Fleiss' kappa, Krippendorff's alpha).
