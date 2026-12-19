"""Server-side OpenRouter TTS engine coverage (fork feature).

The OpenRouter branch of /api/tts must:
- route an explicit engine="openrouter" request (and a persisted
  tts_engine="openrouter" setting) to https://openrouter.ai/api/v1/audio/speech
- send {model, input, response_format:"mp3"} (+ voice when configured)
- read OPENROUTER_API_KEY from env, falling back to the profile .env
- resolve model/voice from the profile config.yaml tts.openrouter block
- 503 without a key, 400 on an unsafe configured voice
"""

import io
import json
from types import SimpleNamespace

import pytest

import api.routes as routes


class _FakeHandler:
    def __init__(self, body: bytes, client="10.73.91.2"):
        self.command = "POST"
        self.rfile = io.BytesIO(body)
        self.wfile = io.BytesIO()
        self.headers = {"Content-Length": str(len(body))}
        self.client_address = (client, 12345)
        self.status = None
        self.sent_headers = {}

    def send_response(self, status):
        self.status = status

    def send_header(self, key, value):
        self.sent_headers[key] = value

    def end_headers(self):
        pass

    def audio(self):
        return self.wfile.getvalue()


class _AudioResponse:
    headers = {"Content-Type": "audio/mpeg"}

    def __init__(self, audio):
        self.audio = audio

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self, _size=-1):
        audio, self.audio = self.audio, b""
        return audio


@pytest.fixture(autouse=True)
def _isolated_tts(monkeypatch, tmp_path):
    import api.auth as auth
    import api.config as config
    import api.onboarding as onboarding
    import api.profiles as profiles

    monkeypatch.setattr(auth, "is_auth_enabled", lambda: False)
    monkeypatch.setattr(routes, "is_auth_enabled", lambda: False, raising=False)
    monkeypatch.delenv("HERMES_WEBUI_TRUST_FORWARDED_FOR", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "***")
    monkeypatch.setattr(profiles, "get_active_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(onboarding, "_load_env_file", lambda _p: {})
    monkeypatch.setattr(config, "get_config", lambda: {
        "tts": {
            "openrouter": {
                "model": "fish-audio/s3-pro:free",
            },
        }
    })
    if hasattr(routes._handle_tts, "_tts_limiter"):
        del routes._handle_tts._tts_limiter
    yield
    if hasattr(routes._handle_tts, "_tts_limiter"):
        del routes._handle_tts._tts_limiter


def _request(body: dict, monkeypatch):
    captured = {}

    def _fake_tts_open(req, **_kwargs):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode("utf-8"))
        captured["auth"] = req.headers.get("Authorization")
        return _AudioResponse(b"openrouter-audio")

    monkeypatch.setattr(routes, "_tts_open", _fake_tts_open)
    handler = _FakeHandler(json.dumps(body).encode("utf-8"))
    routes._handle_tts(handler, None)
    return handler, captured


def test_explicit_openrouter_engine(monkeypatch):
    handler, captured = _request(
        {"text": "Hola compa", "engine": "openrouter"}, monkeypatch
    )
    assert handler.status == 200
    assert handler.sent_headers["Content-Type"] == "audio/mpeg"
    assert handler.audio() == b"openrouter-audio"
    assert captured["url"] == "https://openrouter.ai/api/v1/audio/speech"
    assert captured["auth"] == "Bearer ***"
    assert captured["body"] == {
        "model": "fish-audio/s3-pro:free",
        "input": "Hola compa",
        "response_format": "mp3",
    }


def test_persisted_openrouter_engine(monkeypatch):
    monkeypatch.setattr(routes, "load_settings", lambda: {"tts_engine": "OpenRouter"})
    handler, captured = _request({"text": "Hello"}, monkeypatch)
    assert handler.status == 200
    assert captured["url"] == "https://openrouter.ai/api/v1/audio/speech"


def test_missing_key_returns_503(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    handler, _ = _request({"text": "Hello", "engine": "openrouter"}, monkeypatch)
    assert handler.status == 503


def test_config_voice_is_sent(monkeypatch):
    import api.config as config

    monkeypatch.setattr(config, "get_config", lambda: {
        "tts": {"openrouter": {"model": "fish-audio/s3-pro:free", "voice": "nadine"}}
    })
    handler, captured = _request(
        {"text": "Hello", "engine": "openrouter"}, monkeypatch
    )
    assert handler.status == 200
    assert captured["body"]["voice"] == "nadine"


def test_unsafe_config_voice_returns_400(monkeypatch):
    import api.config as config

    monkeypatch.setattr(config, "get_config", lambda: {
        "tts": {"openrouter": {"voice": "bad/../voice"}}
    })
    handler, _ = _request({"text": "Hello", "engine": "openrouter"}, monkeypatch)
    assert handler.status == 400


def test_default_model_when_config_absent(monkeypatch):
    import api.config as config

    monkeypatch.setattr(config, "get_config", lambda: {})
    handler, captured = _request(
        {"text": "Hello", "engine": "openrouter"}, monkeypatch
    )
    assert handler.status == 200
    assert captured["body"]["model"] == "fish-audio/s3-pro:free"
    assert "voice" not in captured["body"]


# ── Frontend wiring guards (source scan, mirrors the #4982/#499 style) ──────

import pathlib

_STATIC = pathlib.Path(__file__).resolve().parents[1] / "static"


def test_settings_dropdown_offers_openrouter():
    src = (_STATIC / "index.html").read_text(encoding="utf-8")
    assert '<option value="openrouter">OpenRouter (server)</option>' in src


def test_voice_mode_dispatches_openrouter():
    src = (_STATIC / "boot.js").read_text(encoding="utf-8")
    assert 'if(engine==="openai"||engine==="openrouter")' in src


def test_listen_and_auto_read_dispatch_openrouter():
    src = (_STATIC / "ui.js").read_text(encoding="utf-8")
    assert "if(engine==='openai'||engine==='openrouter')" in src
    assert "_playOpenaiTts(clean, btn, engine);" in src
    assert "_playOpenaiTts(clean, null, engine);" in src


def test_voice_placeholder_for_openrouter():
    src = (_STATIC / "panels.js").read_text(encoding="utf-8")
    assert "engine==='openrouter'" in src
    assert "OpenRouter voice (server-configured)" in src