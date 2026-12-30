"""The LLM assistant (phase 1), against fake providers on this computer: no internet, nothing billed. The key is
kept in Windows Credential Manager and removed again; the documentation goes with each question (all of it
to a provider on the internet, only the matching parts to one on this computer); answers show as they arrive,
over both kinds of connection (Claude's own and the OpenAI-style one); the conversation goes with each new
question; a refused key, Stop and a missing setup say so. argv: project root."""
import base64
import json
import os
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, sys.argv[1])
os.environ["DIVA_DATA"] = str(Path(tempfile.mkdtemp(prefix="diva_assistant_")))
from PySide6.QtCore import QEventLoop, QTimer  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import shapely  # noqa: E402

from workbench import assistant, assistant_db, exports, slides as wsi, theme  # noqa: E402
from workbench.viewer import DATABASE, folder_slides  # noqa: E402
from workbench.app import MainWindow  # noqa: E402

res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info))


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(max(0, int(ms)), loop.quit); loop.exec()


# ---------------------------------------------------------------- the fake providers

SEEN = []                                   # (path, headers, body) of every request


def _sse(handler, events):
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.end_headers()
    for ev, delay in events:
        handler.wfile.write(ev.encode())
        handler.wfile.flush()
        time.sleep(delay)


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append((self.path, dict(self.headers), body))
        try:
            if self.path.startswith("/v1/chat/completions"):
                if self.headers.get("Authorization") == "Bearer bad":
                    data = json.dumps({"error": {"message": "Incorrect API key"}}).encode()
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                words = ["word "] * 60 if body["model"] == "slow" else ["Hello", " from", " the fake"]
                delay = 0.1 if body["model"] == "slow" else 0.02
                evs = [("data: " + json.dumps({"choices": [{"delta": {"content": w}, "finish_reason": None}]})
                        + "\n\n", delay) for w in words]
                evs.append(("data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}) + "\n\n", 0))
                evs.append(("data: [DONE]\n\n", 0))
                _sse(self, evs)
            elif self.path.startswith("/v1/messages"):
                def e(kind, data):
                    return (f"event: {kind}\ndata: {json.dumps(dict(type=kind, **data))}\n\n", 0.02)
                _sse(self, [
                    e("message_start", {"message": {"id": "msg_1", "type": "message", "role": "assistant",
                                                    "model": body["model"], "content": [], "stop_reason": None,
                                                    "stop_sequence": None,
                                                    "usage": {"input_tokens": 10, "output_tokens": 1}}}),
                    e("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
                    e("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "Hi from"}}),
                    e("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": " Claude"}}),
                    e("content_block_stop", {"index": 0}),
                    e("message_delta", {"delta": {"stop_reason": "end_turn", "stop_sequence": None},
                                        "usage": {"output_tokens": 5}}),
                    e("message_stop", {})])
            else:
                self.send_response(404)
                self.end_headers()
        except (ConnectionError, OSError):
            pass                                     # Stop closed the connection


def serve(host):
    s = ThreadingHTTPServer((host, 0), Fake)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return f"http://{host}:{s.server_address[1]}"


LOCAL = serve("127.0.0.1")                           # "on this computer" (Ollama, LM Studio)
try:
    REMOTE = serve("127.0.0.2")                      # stands in for a provider on the internet
except OSError:
    # macOS normally has only one loopback address. Give the remote stand-in a
    # separate port and classify only this server as remote.
    REMOTE = serve("127.0.0.1")
    real_local = assistant.is_local
    assistant.is_local = lambda address: not address.startswith(REMOTE + "/") and real_local(address)

CONFIG = {}


def use(**c):
    CONFIG.clear()
    CONFIG.update(dict(provider="Custom", kind="openai", needs_key=False, address="", model="m", key=None), **c)


assistant.load_config = lambda provider=None: dict(CONFIG)
use()

# ---------------------------------------------------------------- the key in Credential Manager

name = f"Test key {os.getpid()}"
assistant.forget_key(name)
assistant.save_key(name, "sk-test-123")
check("a key is kept in the system credential store and read back", assistant.read_key(name) == "sk-test-123")
assistant.forget_key(name)
check("Forget key removes it", assistant.read_key(name) is None)

# ---------------------------------------------------------------- what goes with a question

full = assistant.full_context()
readme = (Path(sys.argv[1]) / "README.md").read_text(encoding="utf-8")
check("all the documentation goes to a provider on the internet",
      readme[:200] in full and all(f'path="{d}"' in full for d in ("docs/user-guide.md", "docs/how-it-works.md", "README.md")), len(full))
short = assistant.short_context("How do I export aligned images?")
check("only the matching parts go to an LLM on this computer",
      "Export aligned images" in short and len(short) < len(assistant.PROMPT) + assistant.OFFLINE_DOC_CHARS + 2500,
      len(short))
check("localhost counts as this computer", assistant.is_local("http://localhost:11434/v1")
      and not assistant.is_local("https://api.anthropic.com"))

# ---------------------------------------------------------------- the chat in the Explore tab

app = QApplication.instance() or QApplication([]); theme.apply(app)
win = MainWindow(); win.resize(1400, 900); win.show(); QTest.qWaitForWindowExposed(win); wait(300)
chat = win.tools.explore.chat
win.tools.tabs.setCurrentWidget(win.tools.explore)
win.tools.explore.llm_fold.set_open(True)
check("the Explore tab's LLM assistant section holds the chat", isinstance(chat, assistant.ChatBox)
      and win.tools.explore.llm_fold.isAncestorOf(chat))


def ask(text, timeout=10000):
    SEEN.clear()
    chat.send(text)
    t = time.time()
    while chat.busy() and time.time() - t < timeout / 1000:
        wait(20)
    wait(100)
    return SEEN[-1] if SEEN else (None, {}, {})


use(provider="Claude", needs_key=True, key=None, model="claude-opus-5-5")
chat.update_status()
check("without a key the status line says where to add one", "Edit > Preferences" in chat.status.text(),
      chat.status.text())
ask("Hello?")
check("sending without a key asks for setup, nothing sent", not SEEN and "Set up the assistant" in chat.text()
      and chat.messages == [], chat.text())

if REMOTE:
    use(address=REMOTE + "/v1", key="sk-good", needs_key=True)
    path, headers, body = ask("How do I export aligned images?")
    check("an answer arrives over the OpenAI-style request and shows",
          "Hello from the fake" in chat.text() and chat.send_btn.text() == "Send", chat.text()[-200:])
    check("the key and all the documentation go with it",
          headers.get("Authorization") == "Bearer sk-good" and body["messages"][0]["role"] == "system"
          and readme[:200] in body["messages"][0]["content"] and body["stream"] is True
          and "reasoning_effort" not in body)
    path, headers, body = ask("And the pyramid levels?")
    check("the conversation goes with the next question",
          [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "user"]
          and body["messages"][2]["content"] == "Hello from the fake", [m["role"] for m in body["messages"]])
    chat.new_chat()
    check("New chat empties it", chat.messages == [] and chat.text() == "")

use(address=LOCAL + "/v1", model="local-model")
path, headers, body = ask("How do I export aligned images?")
system = body["messages"][0]["content"] if body else ""
check("an LLM on this computer gets the matching parts only, no key, no thinking first",
      "Hello from the fake" in chat.text() and "Authorization" not in headers and "Export aligned images" in system
      and len(system) < len(full) / 4 and body.get("reasoning_effort") == "none", len(system))
chat.new_chat()

use(address=LOCAL + "/v1", key="bad", needs_key=True)
ask("Hello?")
check("a refused key says so, and the question can be asked again", "key was refused" in chat.text()
      and chat.messages == [], chat.text())
chat.new_chat()

use(address=LOCAL + "/v1", model="slow")
SEEN.clear()
chat.send("Tell me everything")
wait(700)
mid = chat.partial or ""
chat.send_btn.click()
t = time.time()
while chat.busy() and time.time() - t < 5:
    wait(20)
check("Send turns into Stop; Stop ends the answer, keeping what came", mid.startswith("word") and not chat.busy()
      and "Stopped" in chat.text() and chat.messages[-1]["role"] == "assistant"
      and chat.send_btn.text() == "Send", (mid[:30], chat.text()[-80:]))
chat.new_chat()

use(provider="Claude", kind="claude", address=LOCAL, key="sk-ant-test", needs_key=True, model="claude-opus-5-5")
chat.update_status()
gaps, last = [], time.time()
while assistant._WARM and assistant._WARM[0].is_alive() and time.time() - last < 300:
    wait(20)
    now = time.time(); gaps.append(now - last); last = now
check("Claude: Anthropic's library loads on a thread when the chat shows, the window keeps responding",
      assistant._WARM and not assistant._WARM[0].is_alive() and max(gaps or [0]) < 0.5,
      f"{len(gaps)} waits, longest {max(gaps or [0]):.2f} s")
path, headers, body = ask("What does the wand do?", timeout=60000)
check("Claude: the answer arrives through Anthropic's library and shows", "Hi from Claude" in chat.text(),
      chat.text()[-200:])
sysb = body.get("system") or [{}]
check("Claude: the documentation is cached, the key sent, a safety fallback asked for",
      sysb[0].get("cache_control") == {"type": "ephemeral"} and readme[:200] in sysb[0].get("text", "")
      and "sk-ant-test" in (headers.get("x-api-key") or headers.get("Authorization") or "") and body.get("fallbacks") == "default"
      and "server-side-fallback-2026-07-01" in headers.get("anthropic-beta", "")
      and body.get("output_config") == {"effort": "medium"}, {k: body.get(k) for k in ("fallbacks", "output_config")})

# ---------------------------------------------------------------- the database summary

chat.new_chat()
store = win._store
slides = {s.name: s for n in DATABASE for s in folder_slides(n)}
one = slides["CMU-1-Small-Region.svs"]
gone = slides["CMU-3.svs"]
win.open_slide(one); wait(800)
win.slide_labels.set([one.anno_key], "Diagnosis", "LUAD-check")
win._shape_drawn(shapely.box(100, 100, 300, 300), "rectangle")
exports.record("Quantify CSV", "quantify-check", [r"C:\out\counts-check.csv"], [one.name])
store.submit([("UPDATE library_slides SET trashed=1 WHERE id=?", (gone.lib_id,))], versioned=False)
win.save_annotations()
store.flush()

s = assistant_db.summary("Which slides are LUAD-check?", 100000)
check("the summary has the slides, their labels, layers and exports",
      all(w in s for w in ("CMU-1-Small-Region.svs", "LUAD-check", '"layer":', "counts-check.csv",
                           "All summary rows.")), s[:400])
check("the summary leaves out trashed slides and source file paths",
      '"name":"CMU-3.svs"' not in s and "sample-slides" not in s, s[:200])
short_s = assistant_db.summary("LUAD-check", 400)
check("a summary that doesn't fit says it is partial and keeps the matching rows",
      "Partial" in short_s and "LUAD-check" in short_s and len(short_s) < 600, short_s)

check("Include database starts off", not chat.db_box.isChecked())
if REMOTE:
    use(address=REMOTE + "/v1", key="sk-good", needs_key=True)
    path, headers, body = ask("What did I export?")
    check("off: nothing from the database goes with a question", "counts-check" not in json.dumps(body))
    chat.db_box.setChecked(True)
    path, headers, body = ask("Which slides are LUAD-check?")
    check("on: the database summary goes with the question",
          "LUAD-check" in body["messages"][0]["content"] and "counts-check.csv" in body["messages"][0]["content"])
    chat.db_box.setChecked(False)
    path, headers, body = ask("And how do I export?")
    sent = json.dumps(body)
    check("off again: earlier turns made with the database are left out, and no marks are sent",
          "LUAD-check" not in sent and [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "user"]
          and body["messages"][1]["content"] == "What did I export?"
          and all(set(m) == {"role", "content"} for m in body["messages"]), [m["role"] for m in body["messages"]])
    chat.new_chat()

use(address=LOCAL + "/v1", model="local-model")
chat.db_box.setChecked(True)
path, headers, body = ask("Which slides are LUAD-check?")
system = body["messages"][0]["content"] if body else ""
check("offline: the summary goes too, within a short context",
      "LUAD-check" in system and len(system) < assistant.OFFLINE_DOC_CHARS_WITH_DB + assistant.OFFLINE_DB_CHARS
      + len(assistant.PROMPT) + 3000, len(system))
chat.new_chat()

use(provider="Claude", kind="claude", address=LOCAL, key="sk-ant-test", needs_key=True, model="claude-opus-5-5")
path, headers, body = ask("Which slides are LUAD-check?", timeout=60000)
sysb = body.get("system") or []
check("Claude: the summary follows the cached documentation, not cached itself",
      len(sysb) == 2 and "LUAD-check" in sysb[1]["text"] and "cache_control" not in sysb[1]
      and sysb[0].get("cache_control") == {"type": "ephemeral"}, len(sysb))
chat.db_box.setChecked(False)
chat.new_chat()

# ---------------------------------------------------------------- the view as a picture


def picture(url_or_data):
    data = url_or_data.split(",", 1)[-1]
    img = QImage()
    img.loadFromData(base64.b64decode(data), "JPEG")
    return img


def pictures(body):
    """The pictures in an OpenAI-style request, oldest first."""
    return [p["image_url"]["url"] for m in body["messages"] if isinstance(m["content"], list)
            for p in m["content"] if p["type"] == "image_url"]


chat.new_chat()
win.open_slide(one); wait(1500)
wsi.TILES.wait(); wait(300)
v = win.viewer
with_label, without = v.screenshot(), v.screenshot(label=False)
k = v.viewport().devicePixelRatioF()
corner = lambda i: i.copy(0, 0, int(100 * k), int(100 * k))
check("the picture leaves the slide label out", v.show_label and corner(with_label) != corner(without))
check("Attach view starts off", not chat.view_btn.isChecked())
grab = chat.grab_view
chat.grab_view = lambda: None
chat.view_btn.setChecked(True)
ask("What is this?")
check("without a slide the view can't be attached, nothing sent", not SEEN and "Open a slide" in chat.text()
      and not chat.view_btn.isChecked())
chat.grab_view = grab
chat.new_chat()
if REMOTE:
    use(address=REMOTE + "/v1", key="sk-good", needs_key=True)
    chat.view_btn.setChecked(True)
    path, headers, body = ask("")
    pics = pictures(body)
    img = picture(pics[0]) if pics else QImage()
    last = body["messages"][-1]["content"]
    check("the view goes with the question as a JPEG, sized down, then the button is off",
          len(pics) == 1 and not img.isNull() and max(img.width(), img.height()) <= assistant.VIEW_EDGE
          and assistant.VIEW_QUESTION in last[0]["text"] and "µm per pixel" in last[0]["text"]
          and not chat.view_btn.isChecked(), (len(pics), img.width(), img.height()))
    path, headers, body = ask("And the top left?")
    check("a follow-up sends that picture again", len(pictures(body)) == 1)
    chat.view_btn.setChecked(True)
    path, headers, body = ask("Now?")
    check("a new picture replaces the older one in what is sent",
          len(pictures(body)) == 1 and isinstance(body["messages"][-1]["content"], list))
    chat.new_chat()
use(address=LOCAL + "/v1", model="local-model")
chat.view_btn.setChecked(True)
path, headers, body = ask("What is this?")
pics = pictures(body)
img = picture(pics[0]) if pics else QImage()
check("an LLM on this computer gets a smaller picture",
      len(pics) == 1 and max(img.width(), img.height()) <= assistant.OFFLINE_VIEW_EDGE, (img.width(), img.height()))
chat.new_chat()
use(provider="Claude", kind="claude", address=LOCAL, key="sk-ant-test", needs_key=True, model="claude-opus-5-5")
chat.view_btn.setChecked(True)
path, headers, body = ask("What is this?", timeout=60000)
blocks = body["messages"][-1]["content"] if body else []
check("Claude: the view goes as an image block before the question",
      isinstance(blocks, list) and blocks[0]["type"] == "image" and blocks[0]["source"]["media_type"] == "image/jpeg"
      and not picture(blocks[0]["source"]["data"]).isNull() and blocks[1]["text"].endswith("What is this?"),
      str(blocks)[:200])
chat.new_chat()

# ---------------------------------------------------------------- overlays in the picture and the legend

win.open_slide(one); wait(800)
wsi.TILES.wait(); wait(300)
if not win.tools.annotate.doc.layers:
    win._shape_drawn(shapely.box(100, 100, 3000, 3000), "rectangle"); wait(100)
legend = win.view_for_assistant()[3]
check("the legend names the visible annotation layers and their color",
      "annotation outlines:" in legend and "shape" in legend, legend)
drawn = win.viewer.screenshot(label=False)
win.viewer.set_layer("annotations", False); wait(200)
bare = win.viewer.screenshot(label=False)
check("annotations are in the picture, and hidden ones are left out of it and the legend",
      drawn != bare and "annotation outlines" not in win.view_for_assistant()[3], win.view_for_assistant()[3])
win.viewer.set_layer("annotations", True)
encoded = assistant.encode_view(*win.view_for_assistant(), True)
check("the legend goes with the picture", "Drawn over the slide" in encoded["text"], encoded["text"])

# ---------------------------------------------------------------- Preferences

from workbench.assistant import PrefsSection  # noqa: E402
assistant.load_config = lambda provider=None: {"provider": provider or "Claude",
                                               **dict(zip(("kind", "address", "model", "needs_key"),
                                                          assistant.PROVIDERS[provider or "Claude"])), "key": None}
p = PrefsSection()
names = [p.provider.itemText(i) for i in range(p.provider.count())]
check("the menu has no OpenRouter, Ollama, LM Studio or offline model",
      not any(x in n for n in names for x in ("OpenRouter", "Ollama", "LM Studio", "offline")), names)
p.provider.setCurrentText("Claude")
check("Preferences: Claude asks for a key, Claude Opus 5.5 suggested",
      p.model.text() == "claude-opus-5-5" and p.key.placeholderText() == "Paste key"
      )

win.close()
fails = [r for r in res if not r[1]]
for n, ok, info in res:
    print(("PASS " if ok else "FAIL ") + n + ("" if ok else f"  [{info}]"))
print(f"{len(res) - len(fails)}/{len(res)} passed")
sys.exit(1 if fails else 0)
