# Paving the Way

A robot that lays paving stones from a digital plan. Built by team **ctrl team ssh** at the CTRL Construction Robotics Hackathon in Aachen (27–29 November 2026) for Schlun Bau's challenge "Paving the Way".

An ABB GoFa on a parked Clearpath Husky picks concrete pavers (195 × 95 × 78 mm) from a pile with a two-cup vacuum gripper and sets them into the slots of a herringbone plan. A wrist camera (ifm O3R, 2D + depth) chooses each stone. The operator's hand corrections are saved and reused.

**[Watch the demo video](https://huggingface.co/datasets/ctrl-team-ssh/paving/blob/main/demo.mp4)** of the robot laying stones on 29 November.

## How it works

1. **Look.** The arm takes an overview photo of the pile with depth, then up to four close looks.
2. **Choose a stone.** Grounding DINO and SAM 2 outline the stones. A stone is refused if the suction cups do not fit, its top is not flat, or the camera housing or the robot's wrist would land on a higher stone. If every stone in view is blocked, the camera looks again at the higher stones and takes those first.
3. **Pick.** Press down slowly, suction on, lift, check that the stone is held.
4. **Carry.** Straight up, then turn about the base, so a held stone never passes low over laid ones.
5. **Place.** Slots with free sides go in with a guarded slide toward the laid neighbours. Slots closed in between stones go straight down. The suction switches off only when the stone is seated. A stone that touches on the way down is pressed again up to three times, each time shifted 2 mm away from the contact; if it still does not go in, the robot carries it back to the pile and goes on with the next slot, so the open slot stays visible for fitting by hand.
6. **Learn from the operator.** If a set-down touches something, the stone stays on the gripper, the operator seats it by hand, and that pose is saved as the slot. The same idea corrects the grip: `learn-grip` turns a hand correction into the gripper offset.

Python talks to the controller over ABB Robot Web Services. The controller runs one small RAPID program, [PavingServer.mod](src/rapid/PavingServer.mod), that executes one move at a time and reports back.

## Run it

Without a robot:

```sh
pip install -r requirements.txt
python3 scripts/paving.py --help
ROBOT_SIM_SPEED=0 python3 scripts/paving.py sim-demo     # simulated GoFa lays a few stones
python3 scripts/paving.py status --fake
python3 -m pytest tests                                    # offline tests

# the pick-and-place loop on the fake robot, with our taught slots: 143 and 145 slide in, 144 goes straight down
python3 scripts/paving.py row row_pick plan_143 -n 3 --place-list plan_143,plan_145,plan_144 \
    --placer mixed --open-sides "143:1,-1;145:1,-1" --pick-dir-xy 0 1 --confirm none
```

On the robot, from the computer connected to the controller. Copy [scripts/.env.example](scripts/.env.example) to `scripts/.env` and fill in the controller address and login first.

```sh
python3 scripts/paving.py status              # reads the controller state, moves nothing
python3 scripts/paving.py setup start         # load and start PavingServer (never press Play)
python3 scripts/handeye.py collect && python3 scripts/handeye.py solve    # wrist camera calibration with a ChArUco board

# grab test: the camera picks, the operator corrects the grip by hand if it is off, the offset is learned
python3 scripts/paving.py learn-grip -n 2

# lay plan slots: stones from the camera, slots with open sides slide in, the others go straight down
python3 scripts/paving.py row row_pick plan_x -n 3 --place-list plan_143,plan_145,plan_147 \
    --placer mixed --open-sides "143:1,-1;145:1,-1;147:1,-1" \
    --pick-from-camera --picker depth-first --real --confirm none --held-check ask
```

The camera pick needs the packages in [requirements-robot.txt](requirements-robot.txt) and the two models: `python3 scripts/setup_models.py` fetches Grounding DINO and the SAM 2 weights to where the code expects them. The taught poses of our site (pile overview, reference grab, plan slots) and the learned gripper offset are in [data/site/](data/site/); on another site they have to be taught again. [scripts/robot/](scripts/robot/) has the checks and the run script used at the robot: `preflight.sh`, `row.sh demo`, `teach_slot.sh`.

## What it did on the robot

On the last morning the robot laid plan slots 145 and 147 by itself, with a camera-chosen stone each and the slide-in placement, in about 85 s per stone. Slot 143 needed one hand correction of 12 and 15 mm, which was saved. The lying slots closed in between two upright stones (144, 148) still needed the operator.

What we learned on the way is in the code as checks: the wrist camera's depth is noisy at stone joints and gets filtered; the robot's wrist, not the gripper, is what hits higher stones; and the spacer ribs on the stones stop them sliding along laid neighbours.

## Files

| Path | Contents |
|---|---|
| [src/paving/](src/paving/) | Runtime: `pick3.py` camera pick, `stack.py` scans and grip checks, `run.py` pick-carry-place loop, `place_teach.py` and `learn_grip.py` learning from the operator, `run5_demo.py` guarded slide, `learn_place.py` seat fit, `robot/` controller client, fake robot and simulator |
| [src/rapid/](src/rapid/) | The RAPID program on the controller |
| [scripts/](scripts/) | Command-line entry point, calibration, robot run scripts |
| [plan/](plan/) | The paving plan (herringbone with border and manhole), stones in laying order |
| [calibration/](calibration/) | ChArUco boards, lens data and the last hand-eye calibration |
| [tests/](tests/) | Offline tests with recorded scans |

## Data

Recordings from the robot sessions (wrist-camera photos with depth, pick decisions, run logs, calibration images, videos) are in the public dataset [ctrl-team-ssh/paving](https://huggingface.co/datasets/ctrl-team-ssh/paving). It mirrors this repository's `data/` paths:

```sh
pip install -U huggingface_hub
hf download ctrl-team-ssh/paving --repo-type dataset --local-dir . --include "data/*"
```
