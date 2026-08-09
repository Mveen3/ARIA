"""Interactive terminal front-end (Architecture §27, "CLI — for scripted and
terminal use").

A multi-turn chat REPL over the shared AriaSession: conversation state persists
across turns, Ctrl-C cancels the in-flight turn rather than killing the process,
and slash-commands expose the session plan, tools, and re-provisioning.
"""

from __future__ import annotations

import sys
import threading

from .session import AriaSession

_BANNER = """\
ARIA — assistant for this machine. Ask about files, configuration or problems.
  /status   model, device, index and enabled features
  /tools    list available tools
  /reset    clear the conversation
  /verbose  toggle raw reasoning tokens
  /help     this help      /exit  quit      Ctrl-C  cancel the current answer
Actions that change the machine will ask you before they run.
"""

DIM, CYAN, MAG, RESET = "\033[90m", "\033[36m", "\033[35m", "\033[0m"
YELLOW = "\033[33m"


def run_repl(session: AriaSession, *, verbose: bool = False) -> int:
    print(_BANNER)
    _print_status_line(session)
    while True:
        try:
            line = input("\n\033[1myou ›\033[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.startswith("/"):
            cmd = line.split()[0].lower()
            if cmd in ("/exit", "/quit", "/q"):
                break
            if cmd == "/help":
                print(_BANNER)
            elif cmd in ("/status", "/plan"):
                _print_plan(session)
            elif cmd == "/tools":
                print("  " + ", ".join(t.name for t in session.tools.specs()))
            elif cmd == "/reset":
                session.reset()
                print(f"{DIM}  conversation cleared{RESET}")
            elif cmd == "/verbose":
                verbose = not verbose
                print(f"{DIM}  verbose {'on' if verbose else 'off'}{RESET}")
            else:
                print(f"{DIM}  unknown command {cmd}; try /help{RESET}")
            continue

        _one_turn(session, line, verbose=verbose)
    session.close()
    print("bye.")
    return 0


def _one_turn(session: AriaSession, query: str, *, verbose: bool) -> None:
    """Run a turn, streaming the answer; Ctrl-C cancels just this turn."""
    cancelled = threading.Event()

    def _on_sigint(signum, frame):
        cancelled.set()
        session.cancel()

    import signal
    old = signal.signal(signal.SIGINT, _on_sigint)
    printed_answer = False
    try:
        print(f"{DIM}aria ›{RESET} ", end="", flush=True)
        for ev in session.ask_stream(query):
            t = ev["type"]
            if t == "grounding":
                srcs = ", ".join(ev["sources"][:2])
                print(f"\n{MAG}  ⁂ grounded on {ev['count']} chunk(s): {srcs}…{RESET}\n  ",
                      end="", flush=True)
            elif t == "watchdog":
                print(f"\n{MAG}  ⚠ watchdog: {ev['action']} — {ev['reason']}{RESET}\n  ",
                      end="", flush=True)
            elif t == "token" and verbose:
                print(f"{DIM}{ev['text']}{RESET}", end="", flush=True)
            elif t == "tool_call":
                print(f"\n{CYAN}  → {ev['name']}({_short(ev['args'])}){RESET}", flush=True)
            elif t == "observation":
                head = " ".join(ev["text"].strip().splitlines()[:3])[:160]
                print(f"{DIM}  ← {head}{RESET}", flush=True)
            elif t == "approval_request":
                _ask_approval(session, ev)
            elif t == "approval_resolved":
                if ev.get("timed_out"):
                    print(f"{DIM}  (no answer — treated as declined){RESET}", flush=True)
            elif t == "final":
                print(ev["answer"], flush=True)
                printed_answer = True
            elif t == "error":
                print(f"\n\033[31m  {ev['message']}{RESET}", flush=True)
                printed_answer = True
            elif t == "cancelled":
                print(f"\n{DIM}  (cancelled){RESET}", flush=True)
                printed_answer = True
            elif t == "limit":
                print(f"\n{DIM}  (step limit reached){RESET}", flush=True)
        if not printed_answer:
            try:
                print(session.orchestrator.last_result.answer, flush=True)
            except RuntimeError:
                pass          # turn ended without a result; already reported
    except Exception as exc:  # keep the REPL alive
        print(f"\n\033[31m  error: {type(exc).__name__}: {exc}{RESET}", file=sys.stderr)
    finally:
        import signal as _s
        _s.signal(_s.SIGINT, old)


def _ask_approval(session: AriaSession, ev: dict) -> None:
    """Show the proposed action and read a yes/no from the terminal.

    The turn is blocked on another thread while this runs, so the answer has to
    come from here; anything other than an explicit yes is a refusal.
    """
    print(f"\n{YELLOW}  ⚠ approval needed — {ev['reason']}{RESET}")
    for line in (ev.get("preview") or ev.get("command", "")).splitlines()[:12]:
        print(f"    {line}")
    try:
        answer = input("  run it? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        answer = ""
    approved = answer in ("y", "yes")
    session.resolve_approval(ev["id"], approved)
    print(f"{DIM}  {'approved' if approved else 'declined'}{RESET}", flush=True)


def _short(args: dict) -> str:
    return ", ".join(f"{k}={str(v)[:32]!r}" for k, v in args.items())


def _print_status_line(session: AriaSession) -> None:
    s = session.status()
    model, host, device = s["model"], s["host"], s["device"]
    index = s["index"]["name"] or "none"
    print(f"{DIM}class {s['capability_class']} · {model['name']} (tier {model['tier']}) · "
          f"ctx {model['context_length']} · on {device['generation']} · "
          f"index: {index} ({s['index']['files']:,} files){RESET}")


def _print_plan(session: AriaSession) -> None:
    import json
    print(json.dumps(session.status(), indent=2))
