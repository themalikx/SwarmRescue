# SwarmRescue

![SwarmRescue: AI agents plan the search, drones find people with YOLO11n, Gemma 4 checks each photo and a human approves](docs/img/swarmrescue_3d.jpg)

AI agents plan a search and direct a small swarm of simulated drones over a forest.
Each drone detects people on board, a vision-language model checks the image crops on
the ground, and a human approves before any message goes to the lost person or the
rescue team.

Built with the **Microsoft Agent Framework** (Python). The agents and the photo check use models on
**Lehmus AI** (University of Oulu), and the drones use a YOLO11n detector **trained on HERIDAL**
photos. There is no offline or demo mode: the program needs both.

![One mission in eight steps: who does what](docs/img/mission_steps.png)

What you can do in the program, and what happens when something goes wrong, is shown in the
[scenario map](docs/img/scenarios_map.png).

## The agents

Four agents work together with the **supervisor pattern**: the Commander is the supervisor, and the
other three are given to it as tools (`Agent.as_tool`), so it decides whom to call and when. The
Commander is only called when something happens (mission start, new sightings, an idle or
low-battery drone, a human decision, a finished pass over the area).

| Agent | Job | Tools |
|---|---|---|
| **Commander** (supervisor) | Reads each event, calls the right worker, asks the human to approve strong sightings. Never sends rescuers itself. | `get_mission_status`, `request_human_approval`, and the three workers |
| **Dispatcher** | Plans the search (probability map, one sector per drone), assigns and re-plans drones, plans a second pass. | `plan_search`, `assign_sector`, `reassign_drone`, `plan_second_pass`, `get_drone_status` |
| **Vision Analyst** | Verifies each new sighting with the vision model, merges repeats and ranks them. Never hides a sighting. | `list_new_sightings`, `verify_with_vlm`, `rank_sightings` |
| **Comms** | After human approval, writes the loudspeaker message and a note for the ground team. | `broadcast_message`, `notify_ground_team` |

The safety rules are plain code, not prompts, so a language model cannot argue around them: every
flight command passes a safety gate (geofence, altitude 10-120 m, 20% battery reserve, 30 m between
drones, five allowed actions), only a human can approve a sighting, and the message tools refuse to
work for a sighting that is not approved. Invented details about the person or the place are removed
from messages. The Vision Analyst checks each new sighting itself; plain code only checks any that
it skipped, so none is left unchecked.

## What you need

1. Python 3.12 recommended (works on 3.10+)
2. The university network or VPN, and a Lehmus API key

The trained detector (`models/heridal_yolo11n.onnx`) and 12 sample photos (`data/sample_images/`) come
with the project, so nothing else has to be downloaded. With the full HERIDAL test set in
`data/heridal/testImages/` (see `data/README.md`), the program uses those 101 photos instead.

If something is missing, the dashboard and `main.py` say what it is and do not start a mission.

## Quick start

```bash
git clone https://github.com/themalikx/SwarmRescue.git
cd SwarmRescue
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                     # Windows: copy .env.example .env
# open .env and put your key in LLM_API_KEY
python scripts/smoke_test_lehmus.py      # checks the key, the agents' model and the vision model
streamlit run dashboard.py               # the control room
```

The code talks to Lehmus in the chat-completions style (`LLM_API_STYLE=chat` in `.env`), not the
`/v1/responses` style, because the responses API of Lehmus has no `previous_response_id`, which the
agents need for tool calls. The responses style can be switched on in `.env`.

The unit tests (`python -m pytest`, 96 tests) make no calls to Lehmus. They use small stand-ins for the
models, which live in `tests/standins/` and are not part of the program.

## Run a mission without a human

```bash
python main.py
python main.py --seed 12 --drones 3 --description "red jacket"
```

Humans approve sightings only in the dashboard. `main.py` is for evaluation: a stand-in that knows
the right answer approves instead. Each run writes `runs/<time>/` with the SQLite mission log, the
final map, the Commander transcript and every AI call (`ai_calls.jsonl`).

## Dashboard features

* **Search area: a real place.** Search for a place by name (Nominatim), then click the map
  to set the last-seen point and the base camp. The 1.5 km search square is centred on the
  last-seen point. Forests, paths, streams and lakes come from OpenStreetMap (Overpass API),
  and ground height from Open-Meteo. The live map is drawn on OpenStreetMap tiles, and the
  ground team gets latitude and longitude. Downloads are cached in `data/map_cache/`, and the
  first visit to a place needs internet. The free Overpass server is often overloaded, so after
  about 20 s the terrain is read from the colours of the map picture instead (`geo/picture.py`:
  forest and lakes agree with the map data in 94-100% of squares, trails F1 0.77-0.94). With no
  picture either, the area is treated as uniform medium forest. The dashboard says which source
  was used. The camera shows HERIDAL photos, not imagery of that
  place. (`main.py` and experiment B use a generated forest instead of a real map, so that
  runs can be compared.)
* **Person description** (optional, free text). The vision model is also asked whether a
  person *matches* it (from 60 m only clothing colour, posture and large objects are visible).
  A match adds 0.10 to the rank score. A mismatch never lowers or hides a sighting. The
  description is cleaned, limited to 300 characters and given to the models as quoted data.
* **Approval queue.** Any number of sightings can wait at once, best first, each numbered
  (#N, the same number as on the map) with the drone photo, a small map of where it is, the
  vision model's verdict and how long it has waited. A pop-up appears for each new one, and
  the top card has keyboard shortcuts: **A** approve, **D** dismiss, **L** look again.
* **Drones keep searching while you decide.** The drone has already sent its photo, so no
  drone waits. When you approve, the nearest drone flies to the spot and circles there as a
  marker and loudspeaker (at most 2 at a time; another takes over if its battery runs low).
  The sidebar option "Circle over sightings while I decide" brings back the old behaviour.
* **Look again.** A drone flies to a waiting sighting, takes a new photo (each visit gives a
  different picture), shows it on the card, and goes back to searching.
* **End the search when I approve** (sidebar, on by default). Approving a sighting (one per
  lost person) sends the rescuers and ends the search once the messages are sent; the result
  then says whether it really was the person or a false alarm. Off: the search goes on until
  the real person is approved, the time runs out or the area is searched twice.
* **End mission.** Ends the search at any time: all drones fly home, also if the
  mission was paused. A banner then says why
  the mission ended (person found, time limit, area searched twice, or ended by you) with
  the results. While it runs, the banner shows what is going on and how many sightings wait.
* **If the AI cannot be reached** (for example the VPN drops), a yellow warning appears. The drones
  keep searching and taking photos, and the program tries again every 10 s. After 5 min without
  the AI the drones fly home and the mission ends. Unchecked photos are saved in the run folder.
* **AI calls tab.** A live list of every agent, tool and photo call: who made it, how long it took and
  whether it worked. Click a row to read the full prompt and answer. The newest 100 are shown, and all
  of them are saved in `runs/<mission>/ai_calls.jsonl`. The API key is never shown or saved.
* **Refreshing the page** does not stop the mission: the page connects to it again.
* **Map layers.** Probability lines, drone routes and dismissed sightings can be turned on
  or off.
* **Batteries at the base.** A limited stock of charged spares (default 8), 4 chargers, and
  40 min to charge a battery fully. A landing drone swaps in 2 min, or waits on the pad if
  no charged battery is ready. All of this can be set in the sidebar.

## Trace every AI and tool call

Set `TRACING=on` in `.env`, then in VS Code open Foundry Toolkit > Tracing > Start Collector and run
a mission. Every agent, model and tool call is listed with its prompt, reply and duration.

## The detector

YOLO11 nano, trained on HERIDAL and run with `onnxruntime` (no PyTorch). Each photo is cut into
tiles at full resolution, because people are tiny in it.

* Train it (about 40 min on an RTX 3060 laptop GPU, needs `requirements-yolo.txt`):
  `python scripts/make_heridal_tiles.py` then `python scripts/train_yolo.py`
* Evaluate it: `python scripts/yolo_baseline.py --images data/heridal/testImages --limit 1000`

On all 101 HERIDAL test photos (tiled, threshold 0.25):

| model | recall | precision | false alarms per photo |
|---|---|---|---|
| before training (standard YOLO11n, not used by the program) | 0.276 | 0.628 | 0.54 |
| **trained on HERIDAL** | **0.896** | 0.662 | 1.52 |

Shrinking the whole photo to 640 px instead of tiling finds almost no one (under 2%) with either model.

## Experiments

Both use the trained detector. B also calls Lehmus, so it is slow.

```bash
python eval/run_eval.py --only a              # A: no AI calls
python eval/run_eval.py --only b --seeds 5    # B: can be stopped and continued
```

* **A. Edge vs stream:** the detector on full photos on the drone, versus the same detector on
  compressed video at three quality levels. Bytes are measured by really compressing the photos.
  On the 101 test photos the drone finds 90% of people, compressed video 5% to 26%. False alarms are
  1.00 per photo here and 1.52 in the table above because the table counts more strictly: a second
  box on the same person, or a box that only slightly overlaps a person, is a false alarm there.
  ![Experiment A](eval/results/experiment_a.png)
* **B. Agents vs fixed plan:** the same scenarios flown with agent re-planning and with a fixed
  grid plan that uses the same vision check and approval rule. Results on 5 seeds:

  | | agents | fixed plan |
  |---|---|---|
  | person found and approved | 5 of 5 | 5 of 5 |
  | median time to find | 8.5 min | 23.0 min |
  | mean time to find | 16.1 min | 18.5 min |
  | mean area covered | 0.31 | 0.57 |
  | false approvals | 0 | 0 |
  | mean agent-model calls per mission | 85 | 0 |

  The agents were faster in 3 of the 5 seeds. With so few seeds, and large differences between
  seeds, this is an indication and not proof; the agents also cost many model calls.

  ![Experiment B](eval/results/experiment_b.png)

Results are written to `eval/results/`. Experiment A was measured on all 101 test photos.
The 12 sample photos are an easy demo set, so do not use them for measurements.

## Project layout

```
swarm_rescue/
  config.py        settings from .env
  sim/             grid world, drones, batteries at the base, radio link, flight API, safety gate
  vision/          HERIDAL photos, tiling, the trained detector, crops
  geo/             real places: map frame, place search, map tiles, OpenStreetMap terrain
  llm/             Lehmus model clients
  agents/          Commander, Dispatcher, Vision Analyst, Comms
  mission/         shared mission state, orchestration, human approval, watch drones, description
  ui/              live map and the dashboard's mission runner
eval/              experiments A and B
scripts/           Lehmus check, detector training and evaluation
tests/             pytest suite, with stand-ins for the models
```

## Authors

Muhammad Abdur Rehman, Malik Muhammad Qasim and Sundus Haq. Final project for AI Engineering (IC00BD87-3002),
University of Oulu. The report and the agents table are part of the course submission.
