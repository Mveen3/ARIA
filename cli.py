"""ARIA — the Adaptive Resource-aware Inference Assistant.

An assistant for this machine.

Two commands, in the order you use them:

    python cli.py setup     prepare the machine (once): profile, measure,
                            download, index, tune
    python cli.py run       start ARIA and open the chat in your browser

Everything else is a detail of those two. There are no flags to learn: setup
asks its few real questions as numbered menus, and run reads what setup decided.

Also available, for when something looks wrong:

    python cli.py status    what setup chose, and why each feature is on or off
    python cli.py chat      the same assistant in the terminal instead of a browser
"""

from __future__ import annotations

import argparse
import sys

from runtime.console import Console


def cmd_setup(args: argparse.Namespace) -> int:
    from bootstrap import run_setup

    console = Console(verbose=args.verbose)
    try:
        return run_setup(console)
    except KeyboardInterrupt:
        console.say("")
        console.warn("Setup interrupted. Run it again to pick up where it stopped "
                     "— finished downloads and indexing are reused.")
        return 130


def cmd_run(args: argparse.Namespace) -> int:
    """Start the assistant and open the chat interface."""
    from interface.api import LoopbackOnlyError, serve

    console = Console(verbose=args.verbose)
    session = _build_session(console, offline=args.offline)
    if session is None:
        return 2

    def announce(url: str) -> None:
        status = session.status()
        console.say("")
        console.say(f"  ARIA is running at  {url}")
        console.say(f"  {status['model']['name']} on {status['device']['generation']} · "
                    f"{status['index']['files']:,} file{'s' if status['index']['files'] != 1 else ''} indexed")
        console.say("  Press Ctrl-C to stop.")
        console.say("")

    try:
        serve(session, port=args.port, open_browser=not args.no_browser,
              verbose=args.verbose, announce=announce)
    except LoopbackOnlyError as exc:
        console.error(str(exc))
        return 2
    except OSError as exc:
        console.error(f"Could not start the server on port {args.port}: {exc}")
        return 2
    console.say("  Stopped.")
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    from interface.repl import run_repl

    console = Console(verbose=args.verbose)
    session = _build_session(console, offline=args.offline)
    if session is None:
        return 2
    return run_repl(session, verbose=args.verbose)


def cmd_status(args: argparse.Namespace) -> int:
    """What setup decided, without loading the model."""
    from runtime.state import load_state, state_path

    console = Console(verbose=args.verbose)
    state = load_state()
    if state is None or not state.complete:
        console.say("  ARIA is not set up yet.  Run:  python cli.py setup")
        return 1

    device = state.device
    speed = (f"{device.measured_decode_tok_s:.0f} tok/s"
             if device.measured_decode_tok_s else "not measured")
    console.say("")
    console.say(f"  Capability class   {state.capability_class}")
    console.say(f"  Model              tier {state.model_tier} · "
                f"{state.context_length} token context · {state.threads} threads")
    console.say(f"  Running on         {device.name} "
                f"({'all layers' if device.gpu_layers >= 999 else f'{device.gpu_layers} layers'}"
                f" · {speed})")
    console.say(f"  Index              {state.index.files:,} file{'s' if state.index.files != 1 else ''} · "
                f"{state.index.chunks:,} chunks")
    console.say(f"                     {', '.join(state.index.roots)}")
    console.say("  Features")
    for name, enabled in sorted(state.features.items()):
        reason = state.feature_reasons.get(name, "")
        console.say(f"    {'on ' if enabled else 'off'}  {name:22s} {reason}")
    console.say("")
    console.say(f"  Configured {state.updated_at} · {state_path()}")
    console.say("")
    return 0


# --------------------------------------------------------------------------- #
# shared                                                                      #
# --------------------------------------------------------------------------- #
def _build_session(console: Console, *, offline: bool = False):
    """Load the session, reporting the two failures a user can actually fix."""
    from inference.registry import IntegrityError, NotProvisionedError
    from resource_manager.degradation import CannotFitError
    from interface.session import AriaSession, SetupRequiredError

    console.say("")
    with console.step("Starting ARIA") as step:
        step.progress("loading the model and index…")
        try:
            session = AriaSession(refresh_progress=step.progress, offline=offline)
        except CannotFitError as exc:
            step.fail("insufficient memory")
            console.error(str(exc))
            return None
        except SetupRequiredError as exc:
            step.fail("not set up yet")
            console.say("")
            console.error(str(exc))
            return None
        except NotProvisionedError as exc:
            step.fail("a model file is missing")
            console.say("")
            console.error(f"{exc}\nRun:  python cli.py setup")
            return None
        except IntegrityError as exc:
            step.fail("a model file failed its integrity check")
            console.say("")
            console.error(f"{exc}\nRun:  python cli.py setup")
            return None
        status = session.status()
        step.result(f"{status['model']['name']} on {status['device']['generation']}")
    _report_refresh(console, session.index_refresh)
    return session


def _report_refresh(console: Console, refresh: dict) -> None:
    """Say something only when the index actually moved. Silence means current."""
    if not refresh:
        return
    if refresh.get("error"):
        console.warn(f"Could not refresh the index ({refresh['error']}). "
                     "Answers may be based on files as they were at setup.")
        return
    changed, removed = refresh.get("changed", 0), refresh.get("removed", 0)
    if changed or removed:
        parts = []
        if changed:
            parts.append(f"{changed:,} file{'s' if changed != 1 else ''} re-indexed")
        if removed:
            parts.append(f"{removed:,} gone")
        console.say(f"  Index updated — {', '.join(parts)}.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aria",
        description="ARIA — the Adaptive Resource-aware Inference Assistant. "
                    "A local assistant that knows this machine.")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Show the detail behind each step.")
    sub = parser.add_subparsers(dest="command")

    setup = sub.add_parser("setup", help="Prepare this machine (run once).")
    setup.add_argument("-v", "--verbose", action="store_true", help=argparse.SUPPRESS)
    setup.set_defaults(func=cmd_setup)

    run = sub.add_parser("run", help="Start ARIA and open the chat in a browser.")
    run.add_argument("--port", type=int, default=8765, help=argparse.SUPPRESS)
    run.add_argument("--no-browser", action="store_true", help=argparse.SUPPRESS)
    run.add_argument("-v", "--verbose", action="store_true", help=argparse.SUPPRESS)
    run.set_defaults(func=cmd_run)

    chat = sub.add_parser("chat", help="Talk to ARIA in the terminal instead.")
    chat.add_argument("-v", "--verbose", action="store_true", help=argparse.SUPPRESS)
    for frontend in (run, chat):
        frontend.add_argument("--offline", action="store_true", help="Disable web search and page fetch.")
    chat.set_defaults(func=cmd_chat)

    status = sub.add_parser("status", help="Show what setup decided.")
    status.add_argument("-v", "--verbose", action="store_true", help=argparse.SUPPRESS)
    status.set_defaults(func=cmd_status)
    return parser


def _default_command(argv: list[str]) -> list[str]:
    """No command given? Set up if needed, otherwise run.

    The right thing to do is never ambiguous: a machine that has not been
    prepared needs setup, and one that has needs the assistant.
    """
    if argv and (argv[0] in ("setup", "run", "chat", "status", "-h", "--help")
                 or argv[0].startswith("-")):
        return argv
    if argv:
        return argv
    from runtime.state import load_state

    state = load_state()
    return ["run"] if (state and state.complete) else ["setup"]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(_default_command(argv))
    if not hasattr(args, "func"):
        parser.print_help()
        return 1
    return args.func(args)


def setup_main(argv: list[str] | None = None) -> int:
    return main(["setup", *(sys.argv[1:] if argv is None else argv)])


def run_main(argv: list[str] | None = None) -> int:
    return main(["run", *(sys.argv[1:] if argv is None else argv)])


def chat_main(argv: list[str] | None = None) -> int:
    return main(["chat", *(sys.argv[1:] if argv is None else argv)])


def status_main(argv: list[str] | None = None) -> int:
    return main(["status", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(main())
