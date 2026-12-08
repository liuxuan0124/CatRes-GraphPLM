#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ablation_common import train_main


if __name__ == "__main__":
    train_main("without_gated_fusion", "Without gated fusion")
