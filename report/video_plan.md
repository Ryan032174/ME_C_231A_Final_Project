# 5-minute video: timeline

Footage comes from two places:
- **Slides:** the 9-slide video deck. Its speaker notes are the voice-over.
- **Replays:** the 3D replay viewer, either `viewer/replay.html` after `python scripts/export_replay.py --all --runs results/final/runs`, or the three hosted pages that Ryan shares (information levels compared, terminal sets compared, visibility compared).

To record:
- Use OBS, or Win+Alt+R with the Xbox Game Bar.
- Leave about 2 s spare at each end of every replay clip.
- Times inside a scene are the viewer's simulation clock.
- The cockpit view shows the faded, dashed plan beyond sight most clearly.

The "What to say" column is the script: read it as written or in your own words. Speakers (swap freely): 0:00–0:55 Samuel, 0:55–2:05 Ryan, 2:05–3:15 James, 3:15–4:10 Adrien, 4:10–5:00 Jad.

Fog is drawn only in the cockpit and chase views; the helicopter view shows the rain shading but not the fog.

| Time | Visual | What to say (in your own words) |
|---|---|---|
| 0:00–0:12 | **Replay, information levels page:** Oschersleben, 3 m, speed-profile set. Helicopter camera, t = 19→25 s at ½×. Overlay: title and the five names. | A racing car has to decide how fast to enter road it can't see. |
| 0:12–0:35 | Slide: question | Visibility is the range of a road-surface sensor that fog shortens. Rain halves the friction over the braking zone. How much is better information worth? Earlier racing MPC (Liniger's contouring control, Rosolia and Borrelli's learning MPC) assumes the friction ahead is known; Liniger 2020 and Taş 2018 treat safe sets and limited sight, but not an unknown friction beyond it. |
| 0:35–0:55 | Slide: levels | Four beliefs beyond sight: oracle, dry map, tire feel with a 0.4 braking floor, and a Gaussian quantile. The benchmark is a god's-eye lap: one offline optimal-control problem over the whole lap with full knowledge. It is a reference, not a bound. |
| 0:55–1:20 | Slide: controller | Spatial NMPC that minimises time over a 15 m horizon. Terminal set: end the horizon only at a speed from which the car can brake over the next 40 m. |
| 1:20–1:40 | Slide: feasibility | With consistent beliefs, a feasible plan stays feasible: shift it and brake along the profile. Staying on the road is separate: the friction used must never overestimate the truth. Onboard meets that for braking, not for its stages. Zero terminal slack means consistent, not safe. |
| 1:40–2:05 | **Replay, information levels page:** same scene, cockpit on the map car (press F to pick it), t = 20→25.3 s, slowed to ¼× from 22 s | Its dashed plan beyond 3 m stays fast into the blue rain shading. It leaves the track in the rain at about 24 s. |
| 2:05–2:20 | Same scene, chase camera on the oracle, then onboard, t = 20→28 s; prob leaves the track at about 25.5 s | The oracle brakes earlier for the rain and gets through. Onboard trusts only its tires and brakes at its floor; it is about as fast as the oracle, within the spread when the rain moves. |
| 2:20–2:38 | **Replay, terminal-sets page:** Oschersleben, 3 m, map. Helicopter, t = 20→26 s, ⅓× from 22 s | With no set and with the speed-profile set, the map still leaves in the rain. The stop-within-sight car is still far behind: it crawls round at 1.5–1.7× the lap. The terminal set can't fix a wrong belief. |
| 2:38–3:00 | Slide: result-safety, then the figure `gap_vis3.png` | At 3 m: oracle and onboard finish 6/6, within 5.3% and 3%. Prob finishes 5/6. The map finishes 2/6, synthetic with exits. |
| 3:00–3:15 | **Replay, visibility page:** Oschersleben, onboard, speed-profile set (0 / 3 / 8 m / full). Helicopter, t = 21→28 s; end the clip before 52.6 s, where the 0 m car briefly leaves the track | All four get through the rain; at 0 m it plans on tire feel alone. In the grid runs at 0 m onboard finishes every track, with exits on two. |
| 3:15–3:40 | Slide: result-robust | 240 runs with the rain moved: oracle 60, onboard 58, prob 43, map 21 out of 60. Most of onboard's exits are on Oschersleben, so its clean grid result there was partly luck. |
| 3:40–4:10 | Slide: lessons | A low friction estimate inside the tire model is a model error, not a margin. An uncompensated 50 ms delay crashes the controller; with compensation it runs clean up to 150 ms. A sensor reading 15% high made onboard leave the synthetic track; planning beyond sight at its floor fixes this for 0.6–1.6 s a lap. |
| 4:10–4:25 | **Replay, information levels page:** synthetic, LMPC vs NMPC, oracle, 8 laps. Chase on lap 4 (t = 28.7→38.1 s), then the rain from 35.1 s, which the car reaches at about 39 s | LMPC learns a 9.32 s dry lap. Rain wipes out most of that gain: it breaks the same-every-lap assumption. |
| 4:25–4:45 | Slide: conclusion | Information buys safety, not lap time; put conservatism in the terminal set's braking friction. Limits: the plant is checked only against its own equations, the horizon was tuned, and solves are not real-time. |
| 4:45–5:00 | Credits card: five names, one-line role each, repo link | Thank you. (Said once, here only.) |

Upload to YouTube as unlisted and put the link in the report abstract (the `\todo` in `report.tex`).
