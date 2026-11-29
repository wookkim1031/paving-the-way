"""Read the stone stack with the wrist camera (see src/paving/stack.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paving.stack import main

if __name__ == "__main__":
    raise SystemExit(main())
