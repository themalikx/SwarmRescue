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
python main.py                         # offline, mock models, automatic approval (evaluation stand-in)
python main.py --approve terminal      # you approve each sighting with y/n
python main.py --seed 12 --drones 3    # another scenario
streamlit run dashboard.py             # live map with Approve / Dismiss buttons
```

Each run writes `runs/<time>/` with the SQLite mission log, the final map and the
Commander transcript.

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
  sim/             grid world, drones, radio link, flight API, safety gate
  vision/          synthetic images, tiling, onboard detector, crops
  llm/             model clients (mock and OpenAI-compatible)
  agents/          Commander, Dispatcher, Vision Analyst, Comms
  mission/         shared mission state, orchestration, human approval
  ui/              live map
eval/              experiments A (edge vs stream) and B (agents vs fixed plan)
scripts/           Lehmus smoke test
tests/             pytest suite
```
