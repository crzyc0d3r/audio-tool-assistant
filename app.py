"""Loopback-only browser preview for bounded audio tool calls."""

import argparse
import base64
import binascii
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from catalog import load_tools
from pipeline import FIXTURES, LocalModel, run_fixture

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Audio Tool Assistant</title><style>body{font:17px system-ui;background:#10222c;color:#e5f4ee;max-width:1000px;margin:40px auto;padding:0 24px}h1{font-size:44px}a{color:#86e9c3}section{background:#1c343f;padding:22px;border-radius:12px;margin:20px 0}button,select,input{font:inherit;padding:10px;margin:8px 8px 8px 0}button{background:#9fe2bf;border:0;border-radius:6px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0c1820;padding:20px;border-radius:8px}small{color:#b5cfc9}</style>
<h1>Audio Tool Assistant</h1><p>Audio + ten tool definitions → validated calls → dry-run results.</p>
<p>Calls are inspected without opening apps, running commands, or changing your desktop.</p>
<section><h2>Explore a fixture</h2><p>This returns canned calls. It does not process speech or run a model.</p>
<select id="fixture" aria-label="Fixture"></select><button id="run">Inspect fixture</button></section>
<section><h2>Run a local audio model</h2><p>Upload a 16-bit PCM WAV, 8–48 kHz, mono or stereo, at most 30 seconds. Requires local model assets and the optional package.</p>
<input id="audio" aria-label="WAV audio" type="file" accept=".wav"><button id="infer">Infer from WAV</button><p id="status"></p></section>
<h2>Result</h2><pre id="result" aria-live="polite">Choose a fixture or upload a WAV.</pre>
<details><summary>Tool catalog</summary><pre id="tools"></pre></details>
<p><a href="/api/tools">Catalog JSON</a> · <a href="/health">Health</a> · <a href="https://github.com/neuphonic/neudecide">NeuDecide upstream</a></p>
<script>const result=document.querySelector('#result');async function request(path,data){try{const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});const v=await r.json();result.textContent=JSON.stringify(v,null,2)}catch(e){result.textContent=e.message}}
fetch('/api/tools').then(r=>r.json()).then(v=>document.querySelector('#tools').textContent=JSON.stringify(v,null,2));
fetch('/api/fixtures').then(r=>r.json()).then(v=>{for(const [id,value] of Object.entries(v)){const o=document.createElement('option');o.value=id;o.textContent=value.label;document.querySelector('#fixture').append(o)}});
fetch('/health').then(r=>r.json()).then(v=>document.querySelector('#status').textContent=v.model_configured?'Local model directory configured; inference loads on first request.':'Fixture mode ready. Set NEUDECIDE_MODEL_DIR and install optional dependencies for audio inference.');
document.querySelector('#run').onclick=()=>request('/api/fixture',{fixture:document.querySelector('#fixture').value});
document.querySelector('#infer').onclick=async()=>{const file=document.querySelector('#audio').files[0];if(!file){result.textContent='Choose a WAV first.';return}if(file.size>6000000){result.textContent='WAV exceeds 6 MB.';return}const bytes=new Uint8Array(await file.arrayBuffer());let text='';for(const b of bytes)text+=String.fromCharCode(b);await request('/api/infer',{wav_base64:btoa(text)})};</script></html>"""


def make_handler(tools, model=None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, value, html=False):
            body = (value if html else json.dumps(value, ensure_ascii=False)).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8" if html else "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            routes = {"/health": {"status": "ok", "model_configured": model is not None, "tools": len(tools)},
                      "/api/tools": tools, "/api/fixtures": FIXTURES}
            if self.path == "/":
                self.reply(200, PAGE, html=True)
            elif self.path in routes:
                self.reply(200, routes[self.path])
            elif self.path == "/favicon.ico":
                self.reply(200, {})
            else:
                self.reply(404, {"error": "Unknown route"})

        def do_POST(self):
            if self.path not in {"/api/fixture", "/api/infer"}:
                self.reply(404, {"error": "Unknown route"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8_100_000:
                    raise ValueError("Invalid request size")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("JSON object required")
                if self.path == "/api/fixture":
                    if set(data) != {"fixture"}:
                        raise ValueError("Provide fixture only")
                    value = run_fixture(data["fixture"], tools)
                else:
                    if set(data) != {"wav_base64"} or not isinstance(data["wav_base64"], str):
                        raise ValueError("Provide wav_base64 only")
                    if model is None:
                        self.reply(503, {"error": "Local inference is not configured; use a fixture or set NEUDECIDE_MODEL_DIR"})
                        return
                    value = model.generate(base64.b64decode(data["wav_base64"], validate=True), tools)
                self.reply(200, value)
            except (ValueError, binascii.Error, UnicodeError) as exc:
                self.reply(400, {"error": str(exc)})
            except Exception:
                self.reply(503, {"error": "Local model could not run; verify dependencies and local model assets"})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8910)
    args = parser.parse_args()
    model_dir = os.environ.get("NEUDECIDE_MODEL_DIR")
    model = LocalModel(model_dir) if model_dir else None
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(load_tools(), model))
    print(f"Audio Tool Assistant: http://127.0.0.1:{args.port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
