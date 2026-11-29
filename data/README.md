# Local data

Files under `data/` stay on the machine that records or uses them and are not in Git, except the two site files below, which are our hackathon site's values so that the commands run from a clone.

| Path | Contents |
|---|---|
| `site/positions.json` | Taught robot poses: pile overview, reference grab, plan slots |
| `site/handeye.json` | Wrist camera calibration in use (falls back to `calibration/handeye.json`) |
| `site/stack.json` | Site settings such as the learned gripper offset |
| `runs/` | Photos, depth scans and logs written by the commands |

Recorded sessions are public on Hugging Face: [ctrl-team-ssh/paving](https://huggingface.co/datasets/ctrl-team-ssh/paving).
