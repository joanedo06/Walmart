"""Experiment 1: calendari i variables construïdes amb vendes passades."""

import sys
from pathlib import Path

# Permet executar el fitxer directament amb python scripts/experiment_1.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ca2_forecast.experiment_1.run import main


if __name__ == "__main__":
    main()
