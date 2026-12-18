# SwarmRescue

AI agents plan a search and direct a small swarm of simulated drones over a forest.
Each drone detects people on board, a vision-language model checks the image crops on
the ground, and a human approves before any message goes to the lost person or the
rescue team.

Built with the **Microsoft Agent Framework** (Python). The agents and the photo check use models on
**Lehmus AI** (University of Oulu), and the drones use a YOLO11n detector **trained on HERIDAL**
photos. There is no offline or demo mode: the program needs both.

## What you need

1. Python 3.12 recommended (works on 3.10+)
2. The university network or VPN, and a Lehmus API key

The trained detector (`models/heridal_yolo11n.onnx`) and 12 sample photos (`data/sample_images/`) come
with the project, so nothing else has to be downloaded. With the full HERIDAL test set in
`data/heridal/testImages/` (see `data/README.md`), the program uses those 101 photos instead.

If something is missing, the dashboard says what it is and does not start a mission.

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

## How a mission works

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

## Dashboard features

![The dashboard during a mission: live map, approval card and drone table](docs/img/dashboard.png)

* **Real search area.** Search a place by name and click the map to set the last-seen point
  and the base camp. Forests, trails, streams and lakes come from OpenStreetMap; if that server is
  busy, they are read from the map picture. The camera shows HERIDAL photos, not that place.
* **Person description** (optional). The vision model also says whether a person matches it.
  A match raises the rank; a mismatch never hides a sighting.
* **Approval queue.** Sightings wait best first, each with the drone photo, a small map and the
  vision model's verdict. Keys for the top card: **A** approve, **D** dismiss, **L** look again.
* **Drones keep searching while you decide.** After approval, the nearest drone circles over
  the spot as a marker and loudspeaker.
* **Look again.** A drone flies back to a waiting sighting for a new photo.
* **End the search when I approve** (on by default) and **End mission** at any time; the drones
  then fly back to base and a banner shows the result.
* **If the AI cannot be reached**, a warning appears, the drones keep searching and the program
  retries. After 5 minutes without the AI the drones fly home.
* **AI calls tab.** Every agent, tool and photo call with its full prompt, answer and time, also
  saved in `runs/<mission>/ai_calls.jsonl`. The API key is never shown or saved.
* **Batteries at the base.** Limited spare batteries and chargers, set in the sidebar.

## Trace every AI and tool call

Set `TRACING=on` in `.env`, then in VS Code open Foundry Toolkit > Tracing > Start Collector and run
a mission. Every agent, model and tool call is listed with its prompt, reply and duration.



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
