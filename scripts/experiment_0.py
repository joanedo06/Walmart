"""Experiment 0: variables originals del calendari."""

import sys
from pathlib import Path

# Permet executar el fitxer directament amb python scripts/experiment_0.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ca2_forecast.experiment_0.run import main


if __name__ == "__main__":
    main()
