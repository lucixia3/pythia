import os
from pathlib import Path

REPO = Path(__file__).resolve().parent
DATOS = Path(os.environ.get("PYTHIA_DATOS", REPO / "datos"))
MODELOS = Path(os.environ.get("PYTHIA_MODELOS", REPO / "modelos"))
