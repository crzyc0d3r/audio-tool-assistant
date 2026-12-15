import base64
import copy
import io
import json
import struct
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import wave
from http.server import ThreadingHTTPServer
from pathlib import Path

from app import make_handler
from catalog import dry_run, load_tools, validate_calls
from pipeline import FIXTURES, LocalModel, inspect_wav, run_fixture


def wav_bytes(channels=1, rate=16000, width=2, frames=1600):
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(width)
        audio.setframerate(rate)
        audio.writeframes(b"\x00" * frames * channels * width)
    return output.getvalue()


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.tools = load_tools()

    def test_ten_tools_and_all_fixtures(self):
        self.assertEqual(10, len(self.tools))
        for name in FIXTURES:
            result = run_fixture(name, self.tools)
            self.assertIn("no audio or model inference", result["mode"])
            self.assertTrue(all(not row["executed"] for row in result["results"]))

    def test_all_catalog_tools_dispatch_without_execution(self):
        calls = []
        for tool in self.tools:
            args = {}
            for name in tool["parameters"].get("required", []):
                spec = tool["parameters"]["properties"][name]
                args[name] = spec.get("enum", [spec.get("minimum", "sample")])[0]
            calls.append({"name": tool["name"], "arguments": args})
        self.assertEqual(10, len(dry_run(calls, self.tools)))
        self.assertTrue(all(row["executed"] is False for row in dry_run(calls, self.tools)))

    def test_unknown_tool_and_extra_call_keys(self):
        for call in ({"name": "run_shell", "arguments": {}},
                     {"name": "git_status", "arguments": {}, "execute": True}):
            with self.assertRaises(ValueError):
                validate_calls([call], self.tools)

    def test_argument_types_bounds_and_required(self):
        invalid = [
            {"name": "set_timer", "arguments": {}},
            {"name": "set_timer", "arguments": {"minutes": True}},
            {"name": "set_timer", "arguments": {"minutes": 0}},
            {"name": "set_timer", "arguments": {"minutes": 61}},
            {"name": "set_theme", "arguments": {"theme": "sepia"}},
            {"name": "search_web", "arguments": {"query": " "}},
            {"name": "search_web", "arguments": {"query": "x" * 501}},
            {"name": "git_status", "arguments": {"command": "whoami"}},
        ]
        for call in invalid:
            with self.subTest(call=call), self.assertRaises(ValueError):
                validate_calls([call], self.tools)

    def test_empty_calls_valid_and_too_many_invalid(self):
        self.assertEqual([], dry_run([], self.tools))
        with self.assertRaises(ValueError):
            validate_calls([{"name": "git_status", "arguments": {}}] * 11, self.tools)

    def test_catalog_rejects_ambiguous_schemas(self):
        variants = []
        duplicate = copy.deepcopy(self.tools)
        duplicate[1]["name"] = duplicate[0]["name"]
        variants.append(duplicate)
        unsupported = copy.deepcopy(self.tools)
        unsupported[0]["parameters"]["properties"]["workspace"]["pattern"] = ".*"
        variants.append(unsupported)
        extra = copy.deepcopy(self.tools)
        extra[0]["parameters"]["additionalProperties"] = True
        variants.append(extra)
        reversed_bounds = copy.deepcopy(self.tools)
        reversed_bounds[6]["parameters"]["properties"]["percent"]["minimum"] = 101
        variants.append(reversed_bounds)
        bad_type = copy.deepcopy(self.tools)
        bad_type[0]["parameters"]["properties"]["workspace"]["type"] = []
        variants.append(bad_type)
        bad_bound = copy.deepcopy(self.tools)
        bad_bound[6]["parameters"]["properties"]["percent"].update({"enum": [3], "minimum": "zero"})
        variants.append(bad_bound)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tools.json"
            for value in variants:
                path.write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    load_tools(path)

    def test_unknown_fixture_rejected(self):
        for name in ("missing", [], None):
            with self.assertRaises(ValueError):
                run_fixture(name, self.tools)


class AudioTests(unittest.TestCase):
    def test_mono_and_stereo_headers(self):
        for channels in (1, 2):
            self.assertEqual(channels, inspect_wav(wav_bytes(channels=channels))["channels"])

    def test_reject_unsupported_or_empty_audio(self):
        for data in (b"not wav", wav_bytes(width=1), wav_bytes(rate=4000), wav_bytes(frames=0),
                     wav_bytes(frames=480001), wav_bytes(channels=3), b"x" * 6000001,
                     wav_bytes()[:-2]):
            with self.subTest(size=len(data)), self.assertRaises(ValueError):
                inspect_wav(data)

    def test_reject_partial_pcm_frames_and_malformed_fmt(self):
        for channels, missing in ((1, 1), (2, 2)):
            data = bytearray(wav_bytes(channels=channels))
            size = len(data) - 44 - missing
            data = data[:44 + size]
            data[40:44] = struct.pack("<I", size)
            if size % 2:
                data.append(0)
            data[4:8] = struct.pack("<I", len(data) - 8)
            with self.subTest(channels=channels), self.assertRaises(ValueError):
                inspect_wav(bytes(data))
        data = bytearray(wav_bytes())
        data[17] ^= 255
        with self.assertRaises(ValueError):
            inspect_wav(bytes(data))

    def test_local_constructor_and_generate_contract_and_reuse(self):
        constructors, generations = [], []
        calls = [{"name": "git_status", "arguments": {}}]

        class FakeModel:
            def __init__(self, *args, **kwargs):
                constructors.append((args, kwargs))

            def generate(self, audio, tools):
                self_path = Path(audio)
                generations.append((self_path, tools, self_path.read_bytes()))
                return calls

        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text("{}")
            model = LocalModel(directory, factory=FakeModel)
            tools = load_tools()
            for _ in range(2):
                result = model.generate(wav_bytes(), tools)
                self.assertEqual(calls, result["calls"])
                self.assertEqual("local NeuDecide ONNX inference", result["mode"])
                self.assertFalse(result["results"][0]["executed"])
            self.assertEqual(1, len(constructors))
            self.assertEqual({"variant": "q4", "threads": 1, "providers": ["CPUExecutionProvider"]}, constructors[0][1])
            self.assertEqual(2, len(generations))
            self.assertEqual(wav_bytes(), generations[0][2])
            self.assertEqual(tools, generations[0][1])
            self.assertTrue(all(not path.exists() for path, _, _ in generations))

    def test_invalid_model_output_is_not_dispatched(self):
        class BadModel:
            def __init__(self, *args, **kwargs):
                pass

            def generate(self, *args):
                return [{"name": "shell", "arguments": {}}]

        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text("{}")
            with self.assertRaises(ValueError):
                LocalModel(directory, factory=BadModel).generate(wav_bytes(), load_tools())

    def test_no_model_directory_fails_early(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            LocalModel(directory)


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(load_tools()))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def request(self, path, value=None):
        request = urllib.request.Request(self.base + path,
            data=None if value is None else json.dumps(value).encode(),
            headers={"Content-Type": "application/json"})
        try:
            response = urllib.request.urlopen(request, timeout=5)
        except urllib.error.HTTPError as exc:
            response = exc
        with response:
            return response.status, response.read()

    def test_all_get_routes(self):
        for path in ("/", "/health", "/api/tools", "/api/fixtures", "/favicon.ico"):
            self.assertEqual(200, self.request(path)[0], path)
        self.assertEqual(404, self.request("/missing")[0])

    def test_all_fixture_post_routes(self):
        for name in FIXTURES:
            code, body = self.request("/api/fixture", {"fixture": name})
            self.assertEqual(200, code)
            self.assertIn("no audio", json.loads(body)["mode"])

    def test_error_status_and_missing_model(self):
        self.assertEqual(400, self.request("/api/fixture", {"fixture": []})[0])
        self.assertEqual(400, self.request("/api/fixture", ["focus"])[0])
        self.assertEqual(404, self.request("/unknown", {})[0])
        self.assertEqual(503, self.request("/api/infer", {"wav_base64": base64.b64encode(wav_bytes()).decode()})[0])

    def test_configured_model_http_contract(self):
        class StubModel:
            def generate(self, data, tools):
                inspect_wav(data)
                return {"mode": "test double", "calls": [], "results": []}

        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(load_tools(), StubModel()))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        self.assertEqual(400, self.request("/api/infer", {"wav_base64": "???"})[0])
        self.assertEqual(400, self.request("/api/infer", {"wav_base64": base64.b64encode(b"bad audio").decode()})[0])
        malformed = bytearray(wav_bytes())
        malformed[17] ^= 255
        self.assertEqual(400, self.request("/api/infer", {"wav_base64": base64.b64encode(malformed).decode()})[0])
        self.assertEqual(200, self.request("/api/infer", {"wav_base64": base64.b64encode(wav_bytes()).decode()})[0])


if __name__ == "__main__":
    unittest.main()
