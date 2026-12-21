"""Resolve local modules. The controller supplies the actual job directory."""
from pathlib import Path
WORKSPACE=Path(__file__).resolve().parent
