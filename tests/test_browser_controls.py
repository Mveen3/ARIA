"""Exercise the actual chat form while a tool is waiting for approval."""

import shutil
import subprocess
from pathlib import Path

import pytest


_MOCK_API = """<script>
const calls = [];
let sink;
window.fetch = async function(path, init) {
  calls.push(path);
  if (path.endsWith("/stream")) {
    return new Response(new ReadableStream({start(controller) {
      sink = controller;
      const ev = {type:"approval_request", id:"one", reason:"Review", summary:"Demo", command:"Demo"};
      sink.enqueue(new TextEncoder().encode("data: " + JSON.stringify(ev) + "\\n\\n"));
    }}));
  }
  return new Response("{}");
};
</script>"""
_KEYBOARD_CHECK = """<script>
(async () => {
  const q = document.querySelector("#q"), button = document.querySelector("#send");
  const enter = (extra={}) => q.dispatchEvent(new KeyboardEvent("keydown", {key:"Enter", bubbles:true, cancelable:true, ...extra}));
  const check = (b,m) => {if (!b) throw Error(m)};
  try {
    q.value = "demo";
    enter({shiftKey:true}); enter({isComposing:true});
    check(calls.length===0, "composition or shift submitted");
    enter(); await new Promise(r => setTimeout(r, 10));
    check(calls.filter(p=>p.endsWith("/stream")).length===1, "missing turn");
    enter(); enter({repeat:true}); check(calls.length===1, "Enter cancelled or duplicated the turn");
    document.querySelector(".approve .yes").click();
    await Promise.resolve(); check(calls.filter(p=>p.endsWith("/approve")).length===1, "approval failed");
    button.click(); check(calls.filter(p=>p.endsWith("/cancel")).length===1, "Stop failed");
    sink.close();
    document.body.dataset.result = "PASS";
  } catch(e) { document.body.dataset.result = e.message; }
})();
</script>"""


def test_enter_and_approval_do_not_cancel_turn(tmp_path):
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:
        pytest.skip("headless Chrome or Chromium is required for this keyboard test")
    ui = Path(__file__).resolve().parents[1] / "interface" / "ui.html"
    page = tmp_path / "chat.html"
    page.write_text(ui.read_text().replace("<head>", "<head>" + _MOCK_API)
                    .replace("</body>", _KEYBOARD_CHECK + "</body>"))
    result = subprocess.run(
        [browser, "--headless", "--disable-gpu", "--disable-background-networking",
         "--no-first-run", "--no-default-browser-check", "--disable-extensions",
         f"--user-data-dir={tmp_path / 'profile'}", "--virtual-time-budget=2000",
         "--dump-dom", page.as_uri()],
        capture_output=True, text=True, timeout=30, check=True)
    assert 'data-result="PASS"' in result.stdout
