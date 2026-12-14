# SwarmRescue

AI agents plan a search and direct a small swarm of simulated drones over a forest.
Each drone detects people on board, a vision-language model checks the image crops on
the ground, and a human approves before any message goes to the lost person or the
rescue team.

Built with the **Microsoft Agent Framework** (Python). Runs fully offline with a mock
model backend; switch to Lehmus AI (or any OpenAI-compatible endpoint) by editing `.env`.

## Quick start

```bash
# Python 3.12 recommended (see .python-version; works on 3.10+)
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env
python -m pytest
```

## Run a mission

```bash
streamlit run dashboard.py             # the control room: live map, approvals, settings
python main.py                         # no human: automatic approval (evaluation stand-in), for tests
python main.py --seed 12 --drones 3 --description "red jacket"
```

Humans approve sightings only in the dashboard. `main.py` is for unattended runs and
experiments. Each run writes `runs/<time>/` with the SQLite mission log, the final map
and the Commander transcript.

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
  was used. The camera still shows HERIDAL photos or drawn images, not
  imagery of that place. (`main.py` and the experiments still use a generated forest, so they
  run offline and stay reproducible.)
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
* **End mission.** Ends the search at any time: all drones fly home. A banner then says why
  the mission ended (person found, time limit, area searched twice, or ended by you) with
  the results. While it runs, the banner shows what is going on and how many sightings wait.
* **Map layers.** Probability lines, drone routes and dismissed sightings can be turned on
  or off.
* **Batteries at the base.** A limited stock of charged spares (default 8), 4 chargers, and
  40 min to charge a battery fully. A landing drone swaps in 2 min, or waits on the pad if
  no charged battery is ready. All of this can be set in the sidebar.

## Use Lehmus AI instead of the mock

1. Connect to the university network or VPN.
2. In `.env` set `LLM_BACKEND=openai`, `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`,
   `VLM_MODEL` and `LLM_API_STYLE` (`responses` or `chat`).
3. Check everything works: `python scripts/smoke_test_lehmus.py`
4. Run `python main.py` or the dashboard as above.

## Real detector (YOLO) and the dataset

The real detector is YOLO11 nano exported to ONNX and run with `onnxruntime` (no PyTorch), with
tiled inference at full resolution. The default real model is **YOLO11n fine-tuned on HERIDAL**
(`models/heridal_yolo11n.onnx`); if it has not been trained yet, the stock COCO model is used.

* Detectors: `--detector onnx` (fine-tuned), `--detector onnx-stock` (stock COCO weights),
  `--detector simulated` (sensor model; the command-line default, so experiments run without
  images). The dashboard starts with the fine-tuned model on real photos when both are on disk.
* Models: see `models/README.md` (not in git).
* Dataset: see `data/README.md` (HERIDAL goes in `data/heridal/`, not in git).
* Fine-tune (about 40 min on an RTX 3060 laptop GPU, needs `requirements-yolo.txt`):
  `python scripts/make_heridal_tiles.py` then `python scripts/train_yolo.py`
* Evaluate: `python scripts/yolo_baseline.py --images data/heridal/testImages --limit 1000 --model models/heridal_yolo11n.onnx`

On all 101 HERIDAL test photos (tiled, threshold 0.25):

| model | recall | precision | false alarms per photo |
|---|---|---|---|
| stock YOLO11n | 0.276 | 0.628 | 0.54 |
| fine-tuned on HERIDAL | **0.896** | 0.662 | 1.52 |

Shrinking the whole photo to 640 px instead of tiling finds almost no one (under 2%) with either model.

```bash
python main.py --detector onnx --images data/heridal/testImages    # real detector on real photos
```

## Experiments

```bash
python eval/run_eval.py                # experiment A + experiment B with 30 scenarios
python eval/run_eval.py --only a       # edge vs stream only (fast, no models)
python eval/run_eval.py --only b --seeds 10
```

Results (tables, charts and `summary.md`) are written to `eval/results/`.

* **A. Edge vs stream:** a small tiled detector on full-quality frames versus a larger
  detector on compressed video at three quality levels. Bandwidth is measured by really
  compressing frames. Recall comes from the simulated detector's assumed sensor curve until
  real images are added (then use `--detector yolo`).
* **B. Agents vs fixed plan:** the same scenarios (same seeds) flown with agent re-planning
  and with a fixed grid plan that uses the same vision check and approval rule.

## Project layout

```
swarm_rescue/
  config.py        settings from .env
  sim/             grid world, drones, batteries at the base, radio link, flight API, safety gate
  vision/          synthetic images, tiling, onboard detector, crops
  geo/             real places: map frame, place search, map tiles, OpenStreetMap terrain
  llm/             model clients (mock and OpenAI-compatible)
  agents/          Commander, Dispatcher, Vision Analyst, Comms
  mission/         shared mission state, orchestration, human approval, watch drones, description
  ui/              live map and the dashboard's mission runner
eval/              experiments A (edge vs stream) and B (agents vs fixed plan)
scripts/           Lehmus smoke test
tests/             pytest suite
```
