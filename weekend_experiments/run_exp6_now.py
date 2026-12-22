#!/usr/bin/env python3
"""Run Exp 6 (Lloyd-Max INT3 end-to-end) immediately — GPU has enough VRAM."""

from pathlib import Path as _Path

_REPO = str(_Path(__file__).resolve().parents[1])  # root of this repository

import sys
sys.path.insert(0, _REPO)
from weekend_experiments.decisive_phase2 import exp6_lloydmax_int3, log

log("Running Exp 6 directly (10.8 GB free, sufficient for Pythia-410M)")
exp6_lloydmax_int3()
log("DONE")
