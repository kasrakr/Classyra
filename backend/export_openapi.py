"""Write the API schema that the frontend types are generated from."""

import json
from pathlib import Path

from classyra.config import Settings
from classyra.main import create_app

target = Path(__file__).resolve().parents[1] / "frontend" / "openapi.json"
target.write_text(json.dumps(create_app(Settings(_env_file=None)).openapi(), indent=2) + "\n", encoding="utf-8")
