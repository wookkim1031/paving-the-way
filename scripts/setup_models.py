"""Fetch the two models the camera pick needs, into the places the code expects.

    python3 scripts/setup_models.py

- Grounding DINO (tiny) from the Hugging Face hub into the local hub cache: the runtime loads it offline.
- SAM 2.1 (base) weights to data/vlad-blocks-dataset/weights/sam2.1_b.pt.
Needs the packages in requirements-robot.txt and about 0.5 GB of disk.
"""
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SAM_FILE = REPO / "data" / "vlad-blocks-dataset" / "weights" / "sam2.1_b.pt"


def main() -> int:
    from huggingface_hub import snapshot_download
    print("Grounding DINO tiny ->", snapshot_download("IDEA-Research/grounding-dino-tiny"))
    if not SAM_FILE.is_file():
        from ultralytics.utils.downloads import attempt_download_asset
        SAM_FILE.parent.mkdir(parents=True, exist_ok=True)
        got = Path(attempt_download_asset("sam2.1_b.pt"))          # ultralytics fetches its release asset
        if not got.is_file():
            raise SystemExit("could not fetch sam2.1_b.pt: download it from the ultralytics assets release and put "
                             f"it at {SAM_FILE}")
        shutil.move(str(got), SAM_FILE)
    print("SAM 2.1 base ->", SAM_FILE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
