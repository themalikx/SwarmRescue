"""Tests always use the offline mock models, whatever .env says.

Environment variables take precedence over .env (load_dotenv(override=False)), so a
developer's .env pointing at Lehmus does not make the suite call a remote server.
"""

import os

os.environ["LLM_BACKEND"] = "mock"
