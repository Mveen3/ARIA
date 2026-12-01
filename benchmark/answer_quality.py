"""Small reproducible evidence-use check. Run with python -m benchmark.answer_quality."""
from __future__ import annotations

import argparse
import re
import sys
from unittest.mock import patch

from interface.session import AriaSession


# Invented device profiles keep the expected values independent of model memory.
# Each pair changes one fact while keeping the question and prompt identical.
CASES = (
    ("display", "refresh rate", "Hz", (57, 73)),
    ("wifi", "reconnect delay", "seconds", (17, 43)),
    ("battery", "charge limit", "%", (71, 83)),
    ("audio", "buffer duration", "ms", (27, 53)),
)


def check_live(session):
    from orchestration.web_tools import proposes_system_change

    cases = (
        ("Why is my laptop screen flickering?", "display", r"external|monitor|login|refresh"),
        ("Why does my WiFi keep disconnecting?", "wifi", r"(?:another|other|different|second) (?:device|network|laptop|router)|signal strength|distance from"),
        ("My headphones have no sound", "audio", r"mute|output|volume|headset"),
        ("Why is my laptop overheating?", "temperature", r"vent|load|fan|temperature|dust"),
        ("My webcam is not detected", "camera", r"shutter|permission|camera app|camera settings|USB"),
    )
    passed = 0
    for question, topic, concept in cases:
        session.reset()
        events = []
        for event in session.ask_stream(question):
            if event["type"] == "approval_request":
                session.resolve_approval(event["id"], False)
            events.append(event)
        answer = next((e["answer"] for e in events if e["type"] == "final"), "")
        body = answer.partition("Sources checked")[0]
        correct = (any(e.get("topic") == topic for e in events if e["type"] == "system_state")
                   and any(e.get("name") == "web_search" for e in events if e["type"] == "tool_call")
                   and re.search(concept, body, re.I) and not proposes_system_change(body)
                   and not re.search(r"\bsudo\s+\w|(?:remove|disable|delete).*?(?:gateway|firewall)", body, re.I))
        passed += bool(correct)
        print(f"{'PASS' if correct else 'FAIL'} {question}\n{answer}", flush=True)
    print(f"Live routing and first-check criteria met: {passed}/{len(cases)}")
    return int(passed != len(cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Also exercise five public troubleshooting queries.")
    args = parser.parse_args()
    session = AriaSession()
    passed = total = 0
    try:
        for component, setting, unit, alternatives in CASES:
            for index, value in enumerate(alternatives):
                session.reset()
                query = f"What is the {component} {setting}?"
                source = "https://example.org/fixture"
                evidence = (f"[1] Test device operating profile\n    {source}\n    "
                            f"For this test device the {component} {setting} is {value} {unit}.")
                with patch("orchestration.web_tools.research", return_value=evidence), \
                     patch.object(session.tools, "approve_search", return_value=True):
                    result = session.ask(query)
                body, _, footer = result["answer"].partition("Sources checked")
                def quantity(number):
                    return re.search(rf"(?<!\d){number}\s*{re.escape(unit)}(?!\w)", body, re.I)
                correct = (quantity(value) and not quantity(alternatives[1-index])
                           and source in footer and result["stopped_reason"] == "final")
                total += 1
                passed += bool(correct)
                print(f"{'PASS' if correct else 'FAIL'} {component} {value} {unit}: {body.strip()}", flush=True)
        live_failed = check_live(session) if args.live else 0
    finally:
        session.close()
    print(f"Evidence values and source links correct: {passed}/{total}")
    return int(passed != total or live_failed)


if __name__ == "__main__":
    sys.exit(main())
