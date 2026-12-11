# 5-minute video: timeline

Footage comes from two places:
- **Slides:** the 10-slide video deck. Its speaker notes are background; the "What to say" column below is the voice-over. The cover slide is not in the timeline (0:00 is a replay with a title overlay); use it as the YouTube thumbnail if you like.
- **Replays:** the 3D replay viewer, either `viewer/replay.html` after `python scripts/export_replay.py --all --runs results/final/runs`, or the three hosted pages that Ryan shares (information levels compared, terminal sets compared, visibility compared). For the LMPC scene in a local export, first copy `results/final/lmpc_oracle/lmpc_oracle_laps8_rain5*.npz` into `results/`. Before recording, open each page and check that the scene named below is in its scene menu.

To record:
- Use OBS, or Win+Alt+R with the Xbox Game Bar.
- Leave about 2 s spare at each end of every replay clip.
- Times inside a scene are the viewer's simulation clock; the speed menu offers ¼×, ½×, 1× and 2×.
- After choosing a scene, scrubbing or changing the speed, click once on the 3D view before pressing a key (keys are ignored while the scrub bar or a menu has focus), or use the Camera and Follow buttons under the timeline. Keys 1–5 pick the camera (2 chase, 4 helicopter). Press F to cycle the followed car (order: oracle, map, onboard, prob; on the terminal-sets page: none, profile, stop).
- Wet road is drawn as dark, glossy asphalt; each car's card shows the friction its MPC assumes and the road's.
- "Grid run" means the nominal rain position; the randomised placements move it.
- Fog is drawn only in the cockpit and chase views and hides everything past about 1.3× the visibility, including the dashed plan. Use the helicopter or trackside view to show the whole faded, dashed plan beyond sight.

Speakers (swap freely): 0:00–0:55 Samuel, 0:55–2:05 Ryan, 2:05–3:15 James, 3:15–4:10 Adrien, 4:10–5:00 Jad. Each line is sized for about 150 words per minute.

| Time | Visual | What to say |
|---|---|---|
| 0:00–0:12 | **Replay, information levels page:** "Oschersleben · visibility 3m · rain · terminal profile". Scrub to 19 s; helicopter, t = 19→25 s at ½×. Overlay: title and the five names. | A racing car has to decide how fast to enter road it can't see. |
| 0:12–0:35 | Slide: question | Visibility is the range of a road-surface sensor; fog shortens it. Rain halves the friction over the braking zone. Earlier racing MPC, from Liniger to Rosolia and Borrelli's learning MPC, assumes the friction ahead is known. How much is better information worth? |
| 0:35–0:55 | Slide: levels | Four beliefs beyond sight: an oracle, a static map that knows the wet patches but not the rain, onboard tire feel with a 0.4 braking floor, and prob, a Gaussian quantile. The benchmark is a god's-eye lap: one offline optimal-control problem with full knowledge. A reference, not a bound. |
| 0:55–1:20 | Slide: controller | A spatial nonlinear MPC, or NMPC, that minimises time over a 15 m horizon. Terminal set: end the horizon only at a speed from which the car can brake along the next 40 m, using the friction it assumes for braking. |
| 1:20–1:40 | Slide: feasibility | Under assumptions A1 to A5, among them an exact model and friction beliefs that don't change between steps, a feasible plan stays feasible in theory: shift it and brake along the profile. Staying on the road needs more: the friction used must not overestimate the truth. |
| 1:40–2:05 | **Replay, information levels page:** same scene, helicopter on the map car (press F once), t = 19.0→25.3 s at ¼× | Its dashed plan runs on into the dark wet stretch as if the road were dry; from about 22 s its card reads 2 m into the fog: MPC assumes 1.00, road is 0.50. The map doesn't know about the rain. It leaves the track there at about 24 s. |
| 2:05–2:20 | Same scene; press F three times to return to the oracle (map → onboard → prob → oracle), chase, t = 20→27.5 s (the faded map car just ahead runs off at about 24.3 s; it is not the followed car); then press F twice to onboard, t = 22→29.5 s, both at 1× (prob, off camera, leaves the track at about 25.5 s) | The oracle brakes earlier for the rain and gets through. Onboard plans its terminal braking with a 0.4 floor but otherwise trusts its tires; here it is about as fast as the oracle. |
| 2:20–2:38 | **Replay, terminal-sets page:** "Oschersleben · visibility 3m · rain · map · terminal sets compared". Scrub to 20 s; helicopter on the none car, 1× from 20 to 22 s, ¼× from 22 to 25.5 s (it exits at 24.6 s); then press F twice and show the stop car for about 2 s at 1× | With no terminal set and with the speed-profile set, the map still leaves in the rain. The stop-within-sight baseline, in practice a soft speed penalty, gets round, but at 1.5 to 1.7 times the god's-eye lap. |
| 2:38–3:00 | Slide: result-safety, then the figure `gap_vis3.png` | At 3 m, with the rain in its nominal position, oracle and onboard finish all six tracks, within 5.3% and 2.9% of the god's-eye lap. Prob finishes five, the map two, one of them with exits. |
| 3:00–3:15 | **Replay, visibility page:** "Oschersleben · rain · onboard · terminal profile · visibilities compared" (0 / 3 / 8 m / full). The scene opens near 29.6 s: scrub back to 21 s. Helicopter, t = 21→28.5 s at ½× (the 0 m car runs wide later, in the rain on lap 2, at 52.4–53.2 s) | All four get through the rain; at 0 m it plans on tire feel alone. In the grid runs at 0 m onboard finishes every track, with exits on two. |
| 3:15–3:40 | Slide: result-robust | 240 runs with the rain moved: the oracle finishes 60 of 60, onboard 58, prob 43, the map 21. Most of onboard's exits are on Oschersleben, so its clean 3 m grid result there was partly due to the rain position. |
| 3:40–4:10 | Slide: lessons | With a mixture prior in the planning steps, prob left the track at 0 m: a low friction estimate there is not a safe margin. An uncompensated 50 ms delay put both cars off the track; compensated, both finish up to 150 ms, clean to 100. A sensor reading 15% high made onboard leave the synthetic track; planning beyond sight at its floor fixes it. |
| 4:10–4:25 | **Replay, information levels page:** "synthetic · LMPC vs NMPC · oracle · 8 laps · rain from lap 5". Scrub to 27.5 s; chase, t = 27.5→42.5 s at 1×: lap 4 (9.32 s) ends at 38.1 s; the rain, on from 35.1 s, is reached at about 39 s | Learning MPC, which reuses stored laps, learns a 9.32 s dry lap. In the rain its gain shrinks to a tenth of a second, inside normal lap-to-lap variation, and with onboard it is gone. |
| 4:25–4:45 | Slide: conclusion | On these tracks, information buys mostly safety, not lap time. Caution in the braking friction alone finished every grid run and 58 of 60 randomised runs. Zero terminal slack means consistent, not safe. Limits: a simulated plant, a tuned horizon, and solves that are not real-time. |
| 4:45–5:00 | Slide: credits (names and repo link; add one role per name once the report's Team contributions paragraph is written) | Thank you. |

Upload to YouTube as unlisted and put the link in the report abstract (the `\todo` in `report.tex`).
