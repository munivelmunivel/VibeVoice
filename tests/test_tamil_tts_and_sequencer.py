from __future__ import annotations

import asyncio
import io
import json
import sys
import wave
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.web import app as web_app_module
from demo.web.dialogue_sequencer import (
    DialogueSequencer,
    DialogueSynthesisRequest,
    DialogueTurn,
)
from demo.web.tts_adapters import (
    BaseTTSAdapter,
    EdgeTTSAdapter,
    LocalTamilTTSAdapter,
    SAMPLE_RATE,
    TTSAdapterError,
    TTSAdapterRegistry,
    TTSAdapterTimeoutError,
    TTSAudioSegment,
    TTSRequest,
    VibeVoiceAdapter,
    VoiceMetadata,
    VoicePresetDefaults,
    apply_pitch_and_rate,
    decode_audio_bytes,
    float32_to_pcm16,
    normalize_peak,
    pcm16_to_wav,
    resample_audio,
    to_mono_float32,
)


def _sine_wave(freq_hz: float, duration_sec: float, sample_rate: int = SAMPLE_RATE, amplitude: float = 0.4) -> np.ndarray:
    num_samples = int(round(duration_sec * sample_rate))
    t = np.arange(num_samples, dtype=np.float32) / float(sample_rate)
    return (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


class FakeStreamingTTSService:
    """Lightweight stub mirroring StreamingTTSService for unit & integration tests."""

    def __init__(self) -> None:
        voices_dir = REPO_ROOT / "demo" / "voices" / "streaming_model"
        self.voice_presets: Dict[str, Path] = {
            p.stem: p for p in sorted(voices_dir.glob("*.pt"))
        }
        self.default_voice_key = "en-Carter_man"
        self.sample_rate = SAMPLE_RATE
        self.calls: List[Dict[str, Any]] = []

    def stream(
        self,
        text: str,
        cfg_scale: float = 1.5,
        inference_steps: Optional[int] = None,
        voice_key: Optional[str] = None,
        log_callback: Any = None,
        stop_event: Any = None,
        **kwargs: Any,
    ) -> Iterator[np.ndarray]:
        self.calls.append(
            {
                "text": text,
                "voice_key": voice_key,
                "cfg_scale": cfg_scale,
                "inference_steps": inference_steps,
            }
        )
        if not text.strip():
            return
        # Emit two 100 ms chunks at 440 Hz
        chunk = _sine_wave(440.0, 0.1, SAMPLE_RATE, amplitude=0.35)
        yield chunk
        yield chunk


class StubTamilAdapter(BaseTTSAdapter):
    """Deterministic Tamil adapter emitting distinct tones per voice/character for testing."""

    adapter_id = "edge_tts"
    supported_languages = ("ta-IN",)

    def __init__(
        self,
        *,
        sample_rate: int = 16_000,
        fail_with: Optional[Exception] = None,
        delay_sec: float = 0.0,
    ) -> None:
        self._edge_catalog = EdgeTTSAdapter().list_voices()
        self.sample_rate = sample_rate
        self.fail_with = fail_with
        self.delay_sec = delay_sec
        self.calls: List[TTSRequest] = []
        self._voice_freqs = {
            "ta-IN-PallaviNeural": 320.0,
            "ta-IN-ValluvarNeural": 180.0,
            "ta-narrator": 300.0,
            "ta-elder": 210.0,
            "ta-child": 520.0,
            "ta-grandfather": 165.0,
        }

    def list_voices(self) -> List[VoiceMetadata]:
        return list(self._edge_catalog)

    async def synthesize(self, request: TTSRequest) -> TTSAudioSegment:
        self.calls.append(request)
        if self.delay_sec > 0:
            try:
                await asyncio.wait_for(asyncio.sleep(self.delay_sec), timeout=request.timeout_sec)
            except asyncio.TimeoutError as exc:
                raise TTSAdapterTimeoutError(
                    f"Stub Tamil adapter timed out after {request.timeout_sec:.2f}s.",
                    adapter_id=self.adapter_id,
                    voice_id=request.voice_id,
                    timeout_sec=request.timeout_sec,
                ) from exc

        if self.fail_with is not None:
            raise self.fail_with

        freq = self._voice_freqs.get(request.voice_id or "", 320.0)
        # Produce 0.20s at self.sample_rate so resampling to 24_000 Hz is exercised
        wave_arr = _sine_wave(freq, 0.20, self.sample_rate, amplitude=0.25)
        return TTSAudioSegment(
            samples=wave_arr,
            sample_rate=self.sample_rate,
            adapter_id=self.adapter_id,
            voice_id=request.voice_id or "ta-IN-PallaviNeural",
        )


class StubLocalFallbackAdapter(BaseTTSAdapter):
    adapter_id = "mms_tamil"
    supported_languages = ("ta-IN",)

    def __init__(self) -> None:
        self.calls: List[TTSRequest] = []
        self._voices = LocalTamilTTSAdapter(include_shared_presets=False).list_voices()

    def list_voices(self) -> List[VoiceMetadata]:
        return list(self._voices)

    async def synthesize(self, request: TTSRequest) -> TTSAudioSegment:
        self.calls.append(request)
        return TTSAudioSegment(
            samples=_sine_wave(260.0, 0.15, 16_000, amplitude=0.4),
            sample_rate=16_000,
            adapter_id=self.adapter_id,
            voice_id=request.voice_id or "ta-IN-mms-female",
        )


# ---------------------------------------------------------------------------
# 1. Audio processing & normalization unit tests
# ---------------------------------------------------------------------------


def test_resample_and_normalize_audio():
    # 16 kHz stereo int16 -> 24 kHz mono float32
    mono_16k = _sine_wave(300.0, 0.25, 16_000, amplitude=0.2)
    stereo_int16 = np.stack([(mono_16k * 32767).astype(np.int16)] * 2, axis=-1)

    mono_f32 = to_mono_float32(stereo_int16)
    assert mono_f32.ndim == 1
    assert mono_f32.dtype == np.float32
    assert mono_f32.size == 4_000

    resampled = resample_audio(mono_f32, 16_000, SAMPLE_RATE)
    assert resampled.size == 6_000  # 0.25s * 24_000 Hz
    assert resampled.dtype == np.float32

    normalized = normalize_peak(resampled, target_peak=0.95)
    assert np.isclose(np.max(np.abs(normalized)), 0.95, atol=1e-3)

    # Silent audio must not produce NaNs
    silent = np.zeros(100, dtype=np.float32)
    assert np.all(normalize_peak(silent) == 0.0)


def test_apply_pitch_and_rate_and_wav_roundtrip():
    base = _sine_wave(300.0, 0.2, SAMPLE_RATE, amplitude=0.5)
    elder = apply_pitch_and_rate(base, SAMPLE_RATE, pitch_semitones=-2.5, rate=0.85)
    child = apply_pitch_and_rate(base, SAMPLE_RATE, pitch_semitones=3.5, rate=1.08)

    assert elder.size > base.size
    assert child.size < base.size

    pcm16 = float32_to_pcm16(base)
    wav_bytes = pcm16_to_wav(pcm16, sample_rate=SAMPLE_RATE, channels=1)
    decoded, sr = decode_audio_bytes(wav_bytes)
    assert sr == SAMPLE_RATE
    assert decoded.size == base.size


# ---------------------------------------------------------------------------
# 2. Config catalog & lightweight environment-based startup
# ---------------------------------------------------------------------------


def test_get_config_exposes_tamil_and_vibevoice_voices():
    fake_vv = FakeStreamingTTSService()
    tamil_adapter = StubTamilAdapter()
    registry = TTSAdapterRegistry([VibeVoiceAdapter(fake_vv), tamil_adapter])

    payload = registry.get_config_payload()
    assert payload["sample_rate"] == SAMPLE_RATE
    assert payload["default_voice"] == "en-Carter_man"

    # Backward-compatible keys
    voices = payload["voices"]
    assert isinstance(voices, list)
    assert len(fake_vv.voice_presets) == 7
    for vv_key in fake_vv.voice_presets:
        assert vv_key in voices

    # Structured metadata includes at least 2 ta-IN voices + character presets
    meta_by_id = {entry["voice_id"]: entry for entry in payload["voice_metadata"]}
    tamil_entries = [m for m in payload["voice_metadata"] if m["language"] == "ta-IN"]
    assert len(tamil_entries) >= 2
    assert "ta-IN-PallaviNeural" in meta_by_id
    assert "ta-IN-ValluvarNeural" in meta_by_id
    assert meta_by_id["ta-elder"]["role"] == "elder"
    assert meta_by_id["ta-elder"]["preset_defaults"]["pitch"] < 0
    assert meta_by_id["ta-child"]["role"] == "child"
    assert meta_by_id["ta-child"]["preset_defaults"]["pitch"] > 0


def test_lightweight_tamil_only_startup_without_model_path(monkeypatch):
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.setenv("TTS_ADAPTERS", "edge_tts")
    monkeypatch.delenv("DEFAULT_VOICE", raising=False)

    with TestClient(web_app_module.app) as client:
        resp = client.get("/config")
        assert resp.status_code == 200
        data = resp.json()
        assert data["sample_rate"] == SAMPLE_RATE
        assert data["default_voice"] == "ta-IN-PallaviNeural"
        tamil_voices = [v for v in data["voice_metadata"] if v["language"] == "ta-IN"]
        assert len(tamil_voices) >= 2
        assert web_app_module.app.state.tts_service is None


def test_local_mms_tamil_startup_without_model_path(monkeypatch):
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.setenv("TTS_ADAPTERS", "mms_tamil")

    with TestClient(web_app_module.app) as client:
        resp = client.get("/config")
        assert resp.status_code == 200
        data = resp.json()
        tamil_voices = [v for v in data["voice_metadata"] if v["language"] == "ta-IN"]
        assert len(tamil_voices) >= 2
        assert data["adapters"][0]["id"] == "mms_tamil"


# ---------------------------------------------------------------------------
# 3. Adapter routing, cloud fallback, and multi-turn dialogue sequencing
# ---------------------------------------------------------------------------


def test_dialogue_synthesize_three_tamil_characters_and_bilingual(monkeypatch):
    fake_vv = FakeStreamingTTSService()
    tamil_adapter = StubTamilAdapter(sample_rate=16_000)
    registry = TTSAdapterRegistry([VibeVoiceAdapter(fake_vv), tamil_adapter])

    monkeypatch.setenv("TTS_ADAPTERS", "edge_tts")
    with TestClient(web_app_module.app) as client:
        web_app_module.app.state.tts_registry = registry
        web_app_module.app.state.tts_service = fake_vv
        web_app_module.app.state.dialogue_sequencer = DialogueSequencer(
            registry,
            sample_rate=SAMPLE_RATE,
            exclusive_lock=web_app_module.app.state.websocket_lock,
        )

        # 3 distinct Tamil character turns + 1 English VibeVoice prompt
        payload = {
            "turns": [
                {
                    "character_id": "narrator",
                    "voice_id": "ta-narrator",
                    "text": "ஒரு அழகான கிராமத்தில் ஒரு பாட்டியும் பேத்தியும் வாழ்ந்தார்கள்.",
                    "pause_ms": 250,
                },
                {
                    "character_id": "grandmother",
                    "voice_id": "ta-elder",
                    "text": "கண்ணா, இன்றைக்கு ஒரு புது கதை கேட்கிறாயா?",
                    "pitch": -3.0,
                    "rate": 0.85,
                    "pause_ms": 300,
                },
                {
                    "character_id": "child",
                    "voice_id": "ta-child",
                    "text": "ஆமாம் பாட்டி! சிங்கம் கதை சொல்லுங்க!",
                    "pause_ms": 200,
                },
                {
                    "character_id": "teacher",
                    "voice_id": "en-Carter_man",
                    "text": "Repeat after me: lion means singam.",
                },
            ],
            "default_pause_ms": 350,
            "output_format": "wav",
            "normalize_peak": True,
        }

        resp = client.post("/dialogue/synthesize", json=payload)
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("audio/wav")
        assert resp.headers["x-sample-rate"] == str(SAMPLE_RATE)
        assert resp.headers["x-channels"] == "1"
        assert resp.headers["x-turn-count"] == "4"

        # Verify WAV structure
        with wave.open(io.BytesIO(resp.content), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == SAMPLE_RATE
            frames = wf.readframes(wf.getnframes())

        samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32767.0
        # 4 turns * 0.20s = 0.80s (19_200 samples) + pauses (250 + 300 + 200 = 750ms = 18_000 samples)
        expected_samples = int(round((0.80 + 0.75) * SAMPLE_RATE))
        assert abs(samples.size - expected_samples) <= 4

        # Verify silence gap after turn 0 (from sample 4_800 to 10_800)
        gap0 = samples[4_850:10_750]
        assert np.max(np.abs(gap0)) == 0.0

        # Verify peak normalization
        assert np.isclose(np.max(np.abs(samples)), 0.95, atol=0.02)

        # Verify routing: 3 Tamil turns went to Tamil adapter, 1 English turn went to VibeVoice
        assert len(tamil_adapter.calls) == 3
        assert tamil_adapter.calls[1].pitch == -3.0
        assert tamil_adapter.calls[1].rate == 0.85
        assert len(fake_vv.calls) == 1
        assert fake_vv.calls[0]["voice_key"] == "en-Carter_man"

        # Also test raw pcm16 output format
        payload["output_format"] = "pcm16"
        pcm_resp = client.post("/dialogue/synthesize", json=payload)
        assert pcm_resp.status_code == 200
        assert pcm_resp.headers["x-audio-format"] == "pcm16"
        assert len(pcm_resp.content) == len(frames)


def test_cloud_adapter_failure_falls_back_to_local_tamil_adapter():
    failing_cloud = StubTamilAdapter(
        fail_with=TTSAdapterError(
            "Network unreachable",
            adapter_id="edge_tts",
            error_code="network_error",
            status_code=503,
        )
    )
    local_fallback = StubLocalFallbackAdapter()
    registry = TTSAdapterRegistry(
        [failing_cloud],
        fallback_adapters={"edge_tts": local_fallback},
    )

    segment = asyncio.run(
        registry.synthesize(TTSRequest(text="வணக்கம் உலகம்", voice_id="ta-IN-PallaviNeural"))
    )
    assert segment.adapter_id == "mms_tamil"
    assert segment.samples.size > 0
    assert len(failing_cloud.calls) == 1
    assert len(local_fallback.calls) == 1


def test_dialogue_unknown_voice_returns_bilingual_400(monkeypatch):
    monkeypatch.setenv("TTS_ADAPTERS", "edge_tts")
    with TestClient(web_app_module.app) as client:
        resp = client.post(
            "/dialogue/synthesize",
            json={
                "turns": [
                    {
                        "character_id": "narrator",
                        "voice_id": "nonexistent-voice",
                        "text": "வணக்கம்",
                    }
                ]
            },
        )
        assert resp.status_code == 400
        body = resp.json()
        assert body["error"] == "voice_not_found"
        assert "message_en" in body
        assert "message_ta" in body


# ---------------------------------------------------------------------------
# 4. WebSocket /stream routing, timeout, and concurrency lock release
# ---------------------------------------------------------------------------


def test_websocket_stream_routes_tamil_and_english_voices(monkeypatch):
    fake_vv = FakeStreamingTTSService()
    tamil_adapter = StubTamilAdapter(sample_rate=16_000)
    registry = TTSAdapterRegistry([VibeVoiceAdapter(fake_vv), tamil_adapter])

    monkeypatch.setenv("TTS_ADAPTERS", "edge_tts")
    with TestClient(web_app_module.app) as client:
        web_app_module.app.state.tts_registry = registry
        web_app_module.app.state.tts_service = fake_vv

        # 1. Tamil single-speaker preview on /stream (no missing .pt preset error)
        tamil_audio_bytes = bytearray()
        tamil_events: List[str] = []
        with client.websocket_connect(
            "/stream?voice=ta-IN-PallaviNeural&text=%E0%AE%B5%E0%AE%A3%E0%AE%95%E0%AF%8D%E0%AE%95%E0%AE%AE%E0%AF%8D"
        ) as ws:
            while True:
                msg = ws.receive()
                if msg["type"] == "websocket.close":
                    break
                if msg.get("bytes"):
                    tamil_audio_bytes.extend(msg["bytes"])
                elif msg.get("text"):
                    parsed = json.loads(msg["text"])
                    tamil_events.append(parsed.get("event", ""))

        assert len(tamil_audio_bytes) > 0
        assert len(tamil_audio_bytes) % 2 == 0  # valid PCM16 framing
        assert "backend_error" not in tamil_events
        assert "backend_stream_complete" in tamil_events
        assert not web_app_module.app.state.websocket_lock.locked()

        # 2. English preset routes to StreamingTTSService
        en_audio_bytes = bytearray()
        with client.websocket_connect("/stream?voice=en-Carter_man&text=Hello+world") as ws:
            while True:
                msg = ws.receive()
                if msg["type"] == "websocket.close":
                    break
                if msg.get("bytes"):
                    en_audio_bytes.extend(msg["bytes"])

        assert len(en_audio_bytes) > 0
        assert len(fake_vv.calls) == 1
        assert fake_vv.calls[0]["voice_key"] == "en-Carter_man"
        assert not web_app_module.app.state.websocket_lock.locked()


def test_websocket_stream_timeout_releases_lock_and_returns_structured_error(monkeypatch):
    slow_tamil = StubTamilAdapter(delay_sec=2.0)
    registry = TTSAdapterRegistry([slow_tamil], request_timeout_sec=0.05)

    monkeypatch.setenv("TTS_ADAPTERS", "edge_tts")
    with TestClient(web_app_module.app) as client:
        web_app_module.app.state.tts_registry = registry
        web_app_module.app.state.request_timeout_sec = 0.05

        error_payloads: List[Dict[str, Any]] = []
        with client.websocket_connect("/stream?voice=ta-IN-PallaviNeural&text=Vanakkam") as ws:
            while True:
                msg = ws.receive()
                if msg["type"] == "websocket.close":
                    break
                if msg.get("text"):
                    parsed = json.loads(msg["text"])
                    if parsed.get("event") == "backend_error":
                        error_payloads.append(parsed["data"])

        assert len(error_payloads) == 1
        assert error_payloads[0]["error"] == "tts_adapter_timeout"
        assert error_payloads[0]["adapter"] == "edge_tts"
        assert "message_en" in error_payloads[0]
        assert "message_ta" in error_payloads[0]
        # Lock MUST be released after timeout so subsequent requests do not hang or fail busy
        assert not web_app_module.app.state.websocket_lock.locked()


def test_dialogue_endpoint_timeout_returns_504_and_releases_lock(monkeypatch):
    slow_tamil = StubTamilAdapter(delay_sec=2.0)
    registry = TTSAdapterRegistry([slow_tamil], request_timeout_sec=0.05)

    monkeypatch.setenv("TTS_ADAPTERS", "edge_tts")
    with TestClient(web_app_module.app) as client:
        web_app_module.app.state.tts_registry = registry
        web_app_module.app.state.dialogue_sequencer = DialogueSequencer(
            registry,
            sample_rate=SAMPLE_RATE,
            exclusive_lock=web_app_module.app.state.websocket_lock,
            request_timeout_sec=0.05,
        )

        resp = client.post(
            "/dialogue/synthesize",
            json={
                "turns": [
                    {
                        "character_id": "narrator",
                        "voice_id": "ta-IN-PallaviNeural",
                        "text": "வணக்கம்",
                    }
                ]
            },
        )
        assert resp.status_code == 504
        body = resp.json()
        assert body["error"] == "tts_adapter_timeout"
        assert "message_en" in body
        assert "message_ta" in body
        assert not web_app_module.app.state.websocket_lock.locked()


def test_edge_tts_adapter_with_mocked_edge_module(monkeypatch):
    import types

    wav_bytes = pcm16_to_wav(
        float32_to_pcm16(_sine_wave(320.0, 0.15, SAMPLE_RATE, amplitude=0.5)),
        sample_rate=SAMPLE_RATE,
        channels=1,
    )
    captured_kwargs: Dict[str, Any] = {}

    class FakeCommunicate:
        def __init__(self, text: str, voice: str, rate: str, pitch: str) -> None:
            captured_kwargs.update(text=text, voice=voice, rate=rate, pitch=pitch)

        async def stream(self):
            yield {"type": "audio", "data": wav_bytes[: len(wav_bytes) // 2]}
            yield {"type": "WordBoundary", "data": b""}
            yield {"type": "audio", "data": wav_bytes[len(wav_bytes) // 2 :]}

    fake_module = types.SimpleNamespace(Communicate=FakeCommunicate)
    monkeypatch.setitem(sys.modules, "edge_tts", fake_module)

    adapter = EdgeTTSAdapter(timeout_sec=5.0)
    assert adapter.is_available is True

    segment = asyncio.run(
        adapter.synthesize(
            TTSRequest(
                text="பாட்டி கதை சொல்கிறார்",
                voice_id="ta-elder",
            )
        )
    )
    assert captured_kwargs["voice"] == "ta-IN-PallaviNeural"
    assert captured_kwargs["rate"] == "-15%"
    assert captured_kwargs["pitch"] == "-15Hz"
    assert segment.sample_rate == SAMPLE_RATE
    assert segment.samples.size == int(round(0.15 * SAMPLE_RATE))

