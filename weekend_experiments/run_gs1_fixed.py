#!/usr/bin/env python3
"""Run just GS1 (Visual MAE from scratch) with the seed fix."""

from pathlib import Path as _Path

_REPO = str(_Path(__file__).resolve().parents[1])  # root of this repository

import sys
sys.path.insert(0, _REPO)
from weekend_experiments.grandslam import gs1_visual_mae, log, gpu_log

log("="*70)
log("GS1 RELAUNCH — Visual MAE from scratch (seed fix applied)")
log("="*70)
gpu_log()
gs1_visual_mae()
log("GS1 RELAUNCH COMPLETE")
