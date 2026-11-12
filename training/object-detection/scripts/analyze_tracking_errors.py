#!/usr/bin/env python3
"""Repository entry point; works without installing the src package."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from object_detection.tracking_eval.error_analysis import main
if __name__ == "__main__":
    main()
