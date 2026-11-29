"""Collect manual grab data on the stone stack (see src/paving/collect.py). Run it on the robot laptop:

    python3 scripts/collect.py            interactive; type `help`
"""
import os
import sys
from pathlib import Path

home_env = Path.home() / "paving" / ".env"       # the robot laptop keeps the login in ~/paving/.env
if "ROBOT_ENV_FILE" not in os.environ and not (Path(__file__).resolve().parent / ".env").is_file() and home_env.is_file():
    os.environ["ROBOT_ENV_FILE"] = str(home_env)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paving.collect import main

if __name__ == "__main__":
    raise SystemExit(main())
