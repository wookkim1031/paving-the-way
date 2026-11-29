"""Teach the camera where the plan slots are from the taught slots: python3 scripts/learn_place.py fit --predict 147,156"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paving.learn_place import main

if __name__ == "__main__":
    raise SystemExit(main())
