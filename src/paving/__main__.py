"""Entry point for the shared paving program."""
import argparse
import sys

from . import capture, cli, plan, run, sim_demo

def camera_plan(argv=None):
    from .plan2 import main
    return main(argv)


def camera_run(argv=None):
    from .run2 import main
    return main(argv)


def learn_slide(argv=None):
    import argparse as ap_
    p = ap_.ArgumentParser(prog="learn-slide", description="slide-in offset from a recorded hand-guided insertion")
    p.add_argument("demo_dir"); p.add_argument("--before-mm", type=float, default=40.0)
    a = p.parse_args(argv)
    dx, dy, dz = run.learn_slide(a.demo_dir, a.before_mm)
    print(f"--slide {dx} {dy} {dz}")
    return 0


def grip_learning(argv=None):
    from .learn_grip import main
    return main(argv)


def camera_run3(argv=None):
    from .run3 import main
    return main(argv)


def camera_run4(argv=None):
    from .run4 import main
    return main(argv)


def camera_run5(argv=None):
    from .run5 import main
    return main(argv)


COMMANDS = {
    "plan2": (camera_plan, "Plan one camera-guided stone from recorded views."),
    "run2": (camera_run, "Replay camera discovery or run a supervised live cycle."),
    "run3": (camera_run3, "run2 as run live on 29 Nov night (depth-first, frozen reference)."),
    "run4": (camera_run4, "run3 with Johan's stack picker + Grounding DINO for the pile (no SAM)."),
    "run5": (camera_run5, "Pick with the field camera picker and slide into slot 147 or 157."),
    "learn-grip": (grip_learning, "Learn the grab offset from the operator's hand corrections."),
    "learn-slide": (learn_slide, "Learn the diagonal set-down from a recorded hand-guided insertion."),
    "status": (cli.status, "Read the controller state and tool position."),
    "setup": (cli.setup, "Install, start, or unload the RAPID module."),
    "positions": (cli.positions, "List, save, or revisit taught poses."),
    "row": (run.main, "Plan or lay a straight row using taught poses."),
    "plan": (plan.main, "Use a digital laying plan and a calibrated bed."),
    "sim-demo": (sim_demo.main, "Rehearse a pick, carry and place offline."),
    "capture": (capture.main, "Save camera frames with the robot pose at that moment."),
}


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command")
    for name, (_, help_text) in COMMANDS.items():
        subcommands.add_parser(name, help=help_text, add_help=False)

    # Each command owns its existing argument parser and help.
    args = parser.parse_args(arguments[:1])
    if args.command is None:
        parser.print_help()
        return 0
    command, _ = COMMANDS[args.command]
    return command(arguments[1:])


if __name__ == "__main__":
    raise SystemExit(main())
