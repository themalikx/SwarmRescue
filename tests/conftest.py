"""The tests use stand-ins for the AI models, the detector and the photos (see standins/), so they
are repeatable, need no VPN and cost no AI calls. The program itself always uses the real ones."""

import os

os.environ["TRACING"] = "off"       # no trace export from tests

import standins  # noqa: E402

standins.install()
