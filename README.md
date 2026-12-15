# Audio Tool Assistant

Inspect how a small local speech model turns audio and a changing JSON tool
catalog into function calls. The ten tools cover a code editor, Git status,
music, web search, theme, volume, a timer, notes, and no action. All calls end
in a dry run: this app does not open software or execute commands.

The default browser preview uses **explicit canned call fixtures** so the
validation and dispatch pipeline works without model downloads. Fixture labels
are descriptions for the reader; there is no speech recognition or inference
in this mode. The optional model mode passes a recorded WAV directly into
NeuDecide, without a transcript stage.

```mermaid
flowchart LR
  A[PCM WAV] --> B[Local NeuDecide ONNX model]
  T[Ten JSON tool definitions] --> B
  B --> C[Validate call names and arguments]
  F[Explicit canned fixture] --> C
  C --> D[Dry-run dispatcher]
  D --> E[Browser inspection]
```

## Run

```powershell
python -B app.py
```

Open <http://127.0.0.1:8910/>. Choose any fixture to inspect its calls and dry-run
results. Run tests with `python -B -m unittest discover -s tests -v`.
`requirements.txt` has no third-party dependencies.

For real audio inference, use Python 3.10–3.13 and install
`python -m pip install -r requirements-model.txt` in your environment. Obtain
the q4 assets from the upstream [model repository](https://huggingface.co/neuphonic/neudecide).
The model repository is gated: obtain access through your own Hugging Face
account before downloading it. The preview never requests credentials.
Place `config.json`, a supported tokenizer, and all q4 ONNX graphs in one local
directory, retaining their configured relative paths. Then:

```powershell
$env:NEUDECIDE_MODEL_DIR = 'C:\models\neudecide'
python -B app.py
```

Upload an uncompressed **16-bit PCM WAV**, mono or stereo, 8–48 kHz, lasting
at most 30 seconds. The app rejects oversized, empty, compressed, or truncated
audio. NeuDecide performs its own resampling. The local adapter calls
`NeuDecide(model_dir, variant="q4", threads=1, providers=["CPUExecutionProvider"])`
and `model.generate(wav_path, tools)`; it makes no automatic model download.
Returned calls pass the same argument validation as fixtures. An invalid
returned call structure produces an error and no dispatch. Upstream may
normalize unparseable raw generation into an empty call list, and may return
only completed calls when its token limit is reached. An empty list is valid
but is not a confidence signal or proof that speech requested no action.

## Code map

| File | Responsibility |
| --- | --- |
| `app.py` | Loopback HTTP server, JSON endpoints, WAV upload, and self-contained browser UI. |
| `catalog.py` | Load the bounded JSON tool language, reject unknown schemas/calls, validate scalar arguments, and produce dry-run results. |
| `pipeline.py` | Four labeled fixture examples, PCM WAV checks, and a lazy, serialized local model adapter. |
| `tools.json` | Ten concise function definitions, required arguments, enums, and integer bounds. |
| `tests/test_assistant.py` | Schema and dispatch adversarial cases, WAV format/size checks, exact upstream adapter contract, and live HTTP routes. |
| `requirements.txt` | Dependency-free preview environment. |
| `requirements-model.txt` | Optional pinned model package. |

`GET /health`, `GET /api/tools`, and `GET /api/fixtures` expose metadata.
`POST /api/fixture` accepts `{"fixture":"focus"}`. `POST /api/infer` accepts
`{"wav_base64":"..."}` and returns HTTP 503 until model mode is configured.
The schema subset is intentionally limited to object parameters with scalar
string/integer/boolean properties, enums, and integer bounds. To add a tool,
edit `tools.json` within that subset; at most ten tools are supported. All
defined tools use the same inspect-only dispatcher.

## Model limits and verification

The adapter follows [NeuDecide](https://github.com/neuphonic/neudecide) revision
[`c3b5dd9d318220e0adb867fdcf9b896afe7622cb`](https://github.com/neuphonic/neudecide/tree/c3b5dd9d318220e0adb867fdcf9b896afe7622cb),
package version 0.1.0. This independent application does not include model
weights or upstream source. Tests exercise the adapter through a contract
double. An isolated Windows installation of the optional package succeeded,
but downloading model revision `fb0157e06da16d887caf041ca7929f96da419e6b`
returned HTTP 401 because the model repository requires granted access.
**Native ONNX inference and speech accuracy have not been run here**.
No published latency or accuracy claims are reproduced by fixture timings.

The upstream model targets English and can emit calls on noise. Its
`no_action` tool is a useful choice, not a calibrated confidence detector.
Schema validation checks structure and ranges; it cannot prove that a call
matches the speaker's intent. The app therefore keeps every action a dry run.
For use with real desktop actions, a separate reviewed execution policy and
appropriate speech gating would be required.
