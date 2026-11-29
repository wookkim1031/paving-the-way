# Shared paving program

Start with [the root README](../README.md) for the commands. The shared program runs independently of the camera experiments and teammate folders.

| Path | Responsibility |
|---|---|
| `paving/__main__.py` and `paving/cli.py` | Dispatch commands and handle status, controller setup and taught poses |
| `paving/run.py` | Execute the taught-row sequence and provide the shared set-down routine |
| `paving/plan.py` | Convert plan millimetres into robot targets using a site calibration and reuse the same laying sequence |
| `paving/robot/` | Shared robot types and fake, simulated and real ABB implementations |
| `paving/sim_demo.py` and `paving/assets/` | Offline rehearsal and the GoFa model used for kinematics |
| [rapid/PavingServer.mod](rapid/PavingServer.mod) | Single source of the RAPID module that runs on the ABB controller |

The shared entry point is `python3 scripts/paving.py` from the root. Use `row ... --dry-run` to check a taught row and `sim-demo` to rehearse with the Python digital twin. `plan` takes a plan JSON and requires a bed calibration before it can build real targets. [Site data](../data/README.md)

### Select one local placement from a bed photo

Analyze a bed photo registered to the same plan, then pass its result JSON to the planner:

```sh
python3 scripts/paving.py plan --plan plan/paving_plan.json lay row_pick \
  --bed-observation path/to/bed-result.json --dry-run
```

The planner chooses the first observed empty slot that shares an edge with an observed laid stone and passes the workspace and carry-height checks. The bed-to-robot transform and taught pickup and release heights come from the site files. The runner also accepts this input for the fake robot or with `--sim`. A photo result that disagrees with the current plan must be regenerated. [Site calibration and inputs](../data/README.md)

## First milestone

With the Husky parked, verify a repeatable pickup, placement and release on the real bed with taught poses. The on-site operator confirms whether the stone is held and starts physical tests. Use the package’s offline tests for controller protocol and planning checks. [Test record](../johan/paving/calibration/grasp.json)

## Controller setup

Use a full repo checkout in WSL or on the computer connected to the controller. The `status` subcommand reads the controller state without moving it. The existing controller setup actions are available as `setup install`, `setup start`, and `setup leave`. The installer loads the RAPID file from this directory. Follow the on-site handover procedure for the workspace settings and program pointer. [Hardware checklist](../johan/paving/docs/2026-11-28-robot-slot-checklist.md)

