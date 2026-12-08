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

More commands are added as features land (see the sections below).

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
