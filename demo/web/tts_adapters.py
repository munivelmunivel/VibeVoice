from __future__ import annotations

import asyncio
import io
import math
import os
import threading
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

SAMPLE_RATE = 24_000
DEFAULT_REQUEST_TIMEOUT_SEC = 30.0
DEFAULT_STREAM_CHUNK_SAMPLES = 4_800  # 200 ms at 24 kHz


class TTSAdapterError(RuntimeError):
    """Structured error raised by TTS adapters with bilingual messaging."""

    def __init__(
        self,
        message_en: str,
        message_ta: Optional[str] = None,
        *,
        adapter_id: str = "unknown",
        error_code: str = "tts_adapter_error",
        status_code: int = 503,
        voice_id: Optional[str] = None,
    ) -> None:
        super().__init__(message_en)
        self.message_en = message_en
        self.message_ta = (
            message_ta
            or "குரல் உருவாக்க சேவையில் பிழை ஏற்பட்டது. சிறிது நேரத்திற்குப் பிறகு மீண்டும் முயற்சிக்கவும்."
        )
        self.adapter_id = adapter_id
        self.error_code = error_code
        self.status_code = status_code
        self.voice_id = voice_id

    def to_payload(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "error": self.error_code,
            "adapter": self.adapter_id,
            "message": self.message_en,
            "message_en": self.message_en,
            "message_ta": self.message_ta,
        }
        if self.voice_id:
            payload["voice_id"] = self.voice_id
        return payload


class TTSAdapterTimeoutError(TTSAdapterError):
    """Raised when a TTS adapter request exceeds its configured timeout."""

    def __init__(
        self,
        message_en: str,
        *,
        adapter_id: str = "unknown",
        voice_id: Optional[str] = None,
        timeout_sec: Optional[float] = None,
    ) -> None:
        ta_msg = (
            "குரல் உருவாக்க கோரிக்கை நேர வரம்பை மீறியது. பிணைய இணைப்பைச் சரிபார்த்து மீண்டும் முயற்சிக்கவும்."
        )
        super().__init__(
            message_en,
            ta_msg,
            adapter_id=adapter_id,
            error_code="tts_adapter_timeout",
            status_code=504,
            voice_id=voice_id,
        )
        self.timeout_sec = timeout_sec


class VoiceNotFoundError(TTSAdapterError):
    """Raised when a requested voice ID is not registered in any enabled adapter."""

    def __init__(self, voice_id: str) -> None:
        super().__init__(
            f"Voice '{voice_id}' is not available in any enabled TTS adapter.",
            f"'{voice_id}' என்ற குரல் தற்போது இயக்கப்பட்ட சேவைகளில் இல்லை.",
            adapter_id="registry",
            error_code="voice_not_found",
            status_code=400,
            voice_id=voice_id,
        )


@dataclass(frozen=True)
class VoicePresetDefaults:
    pitch: float = 0.0  # semitones (-12.0 to +12.0)
    rate: float = 1.0  # speaking rate multiplier (0.5 to 2.0)
    pause_ms: int = 350

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pitch": self.pitch,
            "rate": self.rate,
            "pause_ms": self.pause_ms,
        }


@dataclass(frozen=True)
class VoiceMetadata:
    voice_id: str
    label: str
    language: str
    adapter: str
    base_voice: str
    role: str = "standard"
    preset_defaults: VoicePresetDefaults = field(default_factory=VoicePresetDefaults)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "voice_id": self.voice_id,
            "label": self.label,
            "language": self.language,
            "adapter": self.adapter,
            "base_voice": self.base_voice,
            "role": self.role,
            "preset_defaults": self.preset_defaults.to_dict(),
        }


@dataclass
class TTSRequest:
    text: str
    voice_id: Optional[str] = None
    pitch: Optional[float] = None
    rate: Optional[float] = None
    cfg_scale: float = 1.5
    inference_steps: Optional[int] = None
    timeout_sec: float = DEFAULT_REQUEST_TIMEOUT_SEC


@dataclass
class TTSAudioSegment:
    samples: np.ndarray  # 1-D float32 mono
    sample_rate: int
    adapter_id: str
    voice_id: str


# ---------------------------------------------------------------------------
# Audio normalization, resampling, DSP, and PCM16/WAV encoding utilities
# ---------------------------------------------------------------------------


def to_mono_float32(audio: np.ndarray) -> np.ndarray:
    """Convert an arbitrary numpy audio array to 1-D float32 in [-1.0, 1.0]."""
    arr = np.asarray(audio)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)

    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scale = float(max(abs(info.min), abs(info.max)))
        arr = arr.astype(np.float32) / scale
    else:
        arr = arr.astype(np.float32, copy=False)

    if arr.ndim > 1:
        # Handle both (channels, samples) and (samples, channels)
        if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]:
            arr = np.mean(arr, axis=0)
        else:
            arr = np.mean(arr, axis=-1)

    return np.ascontiguousarray(arr.reshape(-1), dtype=np.float32)


def resample_audio(
    audio: np.ndarray,
    src_rate: int,
    dst_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Resample 1-D float32 audio from src_rate to dst_rate."""
    mono = to_mono_float32(audio)
    if mono.size == 0 or src_rate == dst_rate:
        return mono
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError(f"Invalid sample rates: src={src_rate}, dst={dst_rate}")

    target_len = max(1, int(round(mono.size * (float(dst_rate) / float(src_rate)))))
    if target_len == mono.size:
        return mono

    try:
        from scipy.signal import resample_poly  # type: ignore

        gcd = math.gcd(int(src_rate), int(dst_rate))
        up = int(dst_rate) // gcd
        down = int(src_rate) // gcd
        resampled = resample_poly(mono, up, down).astype(np.float32)
        if resampled.size > target_len:
            resampled = resampled[:target_len]
        elif resampled.size < target_len:
            resampled = np.pad(resampled, (0, target_len - resampled.size))
        return np.ascontiguousarray(resampled, dtype=np.float32)
    except Exception:
        src_indices = np.linspace(0.0, float(mono.size - 1), num=mono.size, dtype=np.float64)
        dst_indices = np.linspace(0.0, float(mono.size - 1), num=target_len, dtype=np.float64)
        resampled = np.interp(dst_indices, src_indices, mono).astype(np.float32)
        return np.ascontiguousarray(resampled, dtype=np.float32)


def apply_pitch_and_rate(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    pitch_semitones: float = 0.0,
    rate: float = 1.0,
) -> np.ndarray:
    """Apply lightweight DSP pitch and speaking-rate adjustments in pure numpy."""
    mono = to_mono_float32(audio)
    if mono.size == 0:
        return mono

    clamped_rate = float(np.clip(rate, 0.5, 2.0))
    clamped_pitch = float(np.clip(pitch_semitones, -12.0, 12.0))

    if abs(clamped_rate - 1.0) < 1e-3 and abs(clamped_pitch) < 1e-3:
        return mono

    # Pitch factor shifts frequency via resampling; combined speed factor scales duration.
    pitch_factor = 2.0 ** (clamped_pitch / 12.0)
    effective_factor = clamped_rate * pitch_factor
    new_len = max(1, int(round(mono.size / effective_factor)))
    if new_len == mono.size:
        return mono

    src_x = np.linspace(0.0, float(mono.size - 1), num=mono.size, dtype=np.float64)
    dst_x = np.linspace(0.0, float(mono.size - 1), num=new_len, dtype=np.float64)
    adjusted = np.interp(dst_x, src_x, mono).astype(np.float32)
    return np.ascontiguousarray(adjusted, dtype=np.float32)


def normalize_peak(audio: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Normalize non-silent float32 audio so its peak amplitude matches target_peak."""
    mono = to_mono_float32(audio)
    if mono.size == 0:
        return mono
    peak = float(np.max(np.abs(mono)))
    if peak <= 1e-6:
        return mono
    scale = float(np.clip(target_peak, 0.05, 1.0)) / peak
    normalized = np.clip(mono * scale, -1.0, 1.0).astype(np.float32)
    return np.ascontiguousarray(normalized, dtype=np.float32)


def generate_silence(duration_ms: int, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Return a mono float32 silence array of the requested duration in milliseconds."""
    if duration_ms <= 0:
        return np.zeros(0, dtype=np.float32)
    num_samples = int(round(sample_rate * (float(duration_ms) / 1000.0)))
    return np.zeros(max(0, num_samples), dtype=np.float32)


def float32_to_pcm16(audio: np.ndarray) -> bytes:
    """Encode 1-D float32 audio in [-1.0, 1.0] to little-endian PCM16 bytes."""
    mono = to_mono_float32(audio)
    if mono.size == 0:
        return b""
    clipped = np.clip(mono, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    return pcm.tobytes()


def pcm16_to_wav(
    pcm16_bytes: bytes,
    sample_rate: int = SAMPLE_RATE,
    channels: int = 1,
) -> bytes:
    """Wrap raw PCM16 bytes in a standard RIFF WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16_bytes)
    return buf.getvalue()


def decode_audio_bytes(raw_bytes: bytes) -> Tuple[np.ndarray, int]:
    """Decode WAV or compressed audio (MP3/OGG/etc.) bytes to mono float32 and sample rate."""
    if not raw_bytes:
        return np.zeros(0, dtype=np.float32), SAMPLE_RATE

    # Fast path for RIFF WAV payloads using stdlib wave
    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        if sampwidth == 2:
            data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        elif sampwidth == 4:
            data = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
        elif sampwidth == 1:
            data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sampwidth}")
        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)
        return np.ascontiguousarray(data, dtype=np.float32), sr

    # Decode MP3/OGG/AAC/etc. via PyAV (bundled in pyproject.toml dependencies)
    try:
        import av  # type: ignore

        container = av.open(io.BytesIO(raw_bytes))
        try:
            audio_stream = next((s for s in container.streams if s.type == "audio"), None)
            if audio_stream is None:
                raise ValueError("No audio stream found in decoded payload")
            resampler = av.audio.resampler.AudioResampler(
                format="fltp",
                layout="mono",
                rate=SAMPLE_RATE,
            )
            chunks: List[np.ndarray] = []
            for frame in container.decode(audio_stream):
                resampled_frames = resampler.resample(frame)
                if not isinstance(resampled_frames, list):
                    resampled_frames = [resampled_frames]
                for rf in resampled_frames:
                    if rf is None:
                        continue
                    arr = rf.to_ndarray()
                    chunks.append(to_mono_float32(arr))
            flushed = resampler.resample(None)
            if flushed:
                if not isinstance(flushed, list):
                    flushed = [flushed]
                for rf in flushed:
                    if rf is not None:
                        chunks.append(to_mono_float32(rf.to_ndarray()))
            if not chunks:
                return np.zeros(0, dtype=np.float32), SAMPLE_RATE
            return np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32), SAMPLE_RATE
        finally:
            container.close()
    except ImportError as exc:
        raise TTSAdapterError(
            "PyAV ('av') is required to decode compressed audio streams from cloud TTS providers.",
            "மேகக் குரல் சேவையின் ஒலியைப் படிக்க 'av' தொகுப்பு தேவை.",
            adapter_id="audio_decoder",
            error_code="missing_audio_decoder",
            status_code=503,
        ) from exc


# ---------------------------------------------------------------------------
# Pluggable TTS Adapter Interface
# ---------------------------------------------------------------------------


class BaseTTSAdapter(ABC):
    """Abstract base interface for all backend TTS adapters."""

    adapter_id: str = "base"
    supported_languages: Tuple[str, ...] = ()
    requires_exclusive_lock: bool = False

    @property
    def is_available(self) -> bool:
        return True

    @abstractmethod
    def list_voices(self) -> List[VoiceMetadata]:
        """Return structured metadata for all voices exposed by this adapter."""

    def get_voice(self, voice_id: str) -> Optional[VoiceMetadata]:
        for voice in self.list_voices():
            if voice.voice_id == voice_id:
                return voice
        return None

    def supports_voice(self, voice_id: str) -> bool:
        return self.get_voice(voice_id) is not None

    @abstractmethod
    async def synthesize(self, request: TTSRequest) -> TTSAudioSegment:
        """Synthesize a full audio segment and return float32 audio with its sample rate."""

    async def stream(
        self,
        request: TTSRequest,
        *,
        log_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> AsyncIterator[np.ndarray]:
        """Yield 24_000 Hz mono float32 chunks for WebSocket streaming."""
        if not request.text.strip():
            return

        segment = await self.synthesize(request)
        samples = resample_audio(segment.samples, segment.sample_rate, SAMPLE_RATE)
        samples = normalize_peak(samples, target_peak=0.95)

        generated_samples = 0
        for start in range(0, samples.size, DEFAULT_STREAM_CHUNK_SAMPLES):
            if stop_event and stop_event.is_set():
                break
            chunk = samples[start : start + DEFAULT_STREAM_CHUNK_SAMPLES]
            if chunk.size == 0:
                continue
            generated_samples += int(chunk.size)
            if log_callback:
                try:
                    log_callback(
                        "model_progress",
                        {
                            "generated_sec": generated_samples / SAMPLE_RATE,
                            "chunk_sec": chunk.size / SAMPLE_RATE,
                        },
                    )
                except Exception:
                    pass
            yield chunk
            await asyncio.sleep(0)


# ---------------------------------------------------------------------------
# VibeVoice Adapter (wraps StreamingTTSService)
# ---------------------------------------------------------------------------


def _infer_vibevoice_language(preset_key: str) -> str:
    lowered = preset_key.lower()
    if lowered.startswith("in-"):
        return "en-IN"
    if lowered.startswith("en-"):
        return "en-US"
    if lowered.startswith("zh-"):
        return "zh-CN"
    return "en-US"


def _format_vibevoice_label(preset_key: str) -> str:
    cleaned = preset_key.replace("_", " ").replace("-", " - ", 1)
    return f"{cleaned} (VibeVoice)"


class VibeVoiceAdapter(BaseTTSAdapter):
    """Adapter wrapping the existing StreamingTTSService for English .pt presets."""

    adapter_id = "vibevoice"
    supported_languages = ("en-US", "en-IN")
    requires_exclusive_lock = True

    def __init__(self, service: Any) -> None:
        self.service = service

    @property
    def is_available(self) -> bool:
        return self.service is not None and bool(getattr(self.service, "voice_presets", None))

    def list_voices(self) -> List[VoiceMetadata]:
        presets = getattr(self.service, "voice_presets", {}) or {}
        voices: List[VoiceMetadata] = []
        for key in sorted(presets.keys()):
            voices.append(
                VoiceMetadata(
                    voice_id=key,
                    label=_format_vibevoice_label(key),
                    language=_infer_vibevoice_language(key),
                    adapter=self.adapter_id,
                    base_voice=key,
                    role="narrator",
                    preset_defaults=VoicePresetDefaults(pitch=0.0, rate=1.0, pause_ms=350),
                )
            )
        return voices

    async def synthesize(self, request: TTSRequest) -> TTSAudioSegment:
        if not request.text.strip():
            return TTSAudioSegment(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=SAMPLE_RATE,
                adapter_id=self.adapter_id,
                voice_id=request.voice_id or getattr(self.service, "default_voice_key", "") or "",
            )

        def _collect() -> np.ndarray:
            chunks = list(
                self.service.stream(
                    request.text,
                    cfg_scale=request.cfg_scale,
                    inference_steps=request.inference_steps,
                    voice_key=request.voice_id,
                )
            )
            if not chunks:
                return np.zeros(0, dtype=np.float32)
            return np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)

        try:
            samples = await asyncio.wait_for(
                asyncio.to_thread(_collect),
                timeout=request.timeout_sec,
            )
        except asyncio.TimeoutError as exc:
            raise TTSAdapterTimeoutError(
                f"VibeVoice synthesis timed out after {request.timeout_sec:.1f}s.",
                adapter_id=self.adapter_id,
                voice_id=request.voice_id,
                timeout_sec=request.timeout_sec,
            ) from exc
        except Exception as exc:
            raise TTSAdapterError(
                f"VibeVoice synthesis failed: {exc}",
                f"VibeVoice குரல் உருவாக்கம் தோல்வியடைந்தது: {exc}",
                adapter_id=self.adapter_id,
                error_code="vibevoice_synthesis_failed",
                status_code=503,
                voice_id=request.voice_id,
            ) from exc

        pitch = request.pitch if request.pitch is not None else 0.0
        rate = request.rate if request.rate is not None else 1.0
        if abs(pitch) > 1e-3 or abs(rate - 1.0) > 1e-3:
            samples = apply_pitch_and_rate(samples, SAMPLE_RATE, pitch_semitones=pitch, rate=rate)

        return TTSAudioSegment(
            samples=samples,
            sample_rate=getattr(self.service, "sample_rate", SAMPLE_RATE),
            adapter_id=self.adapter_id,
            voice_id=request.voice_id or getattr(self.service, "default_voice_key", "") or "",
        )

    async def stream(
        self,
        request: TTSRequest,
        *,
        log_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> AsyncIterator[np.ndarray]:
        if not request.text.strip():
            return

        stop_signal = stop_event or threading.Event()

        def _wrapped_log(event: str, **payload: Any) -> None:
            if log_callback:
                log_callback(event, payload)

        iterator = self.service.stream(
            request.text,
            cfg_scale=request.cfg_scale,
            inference_steps=request.inference_steps,
            voice_key=request.voice_id,
            log_callback=_wrapped_log if log_callback else None,
            stop_event=stop_signal,
        )
        sentinel = object()
        try:
            while not stop_signal.is_set():
                try:
                    chunk = await asyncio.wait_for(
                        asyncio.to_thread(next, iterator, sentinel),
                        timeout=request.timeout_sec,
                    )
                except asyncio.TimeoutError as exc:
                    stop_signal.set()
                    raise TTSAdapterTimeoutError(
                        f"VibeVoice stream timed out after {request.timeout_sec:.1f}s.",
                        adapter_id=self.adapter_id,
                        voice_id=request.voice_id,
                        timeout_sec=request.timeout_sec,
                    ) from exc
                if chunk is sentinel:
                    break
                yield to_mono_float32(chunk)
        finally:
            stop_signal.set()
            close_fn = getattr(iterator, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Tamil Character Presets & Cloud Edge-TTS Adapter
# ---------------------------------------------------------------------------


def build_tamil_voice_catalog(
    adapter_id: str,
    *,
    female_base: str = "ta-IN-PallaviNeural",
    male_base: str = "ta-IN-ValluvarNeural",
    include_base_ids: bool = True,
) -> List[VoiceMetadata]:
    """Build native Tamil voice entries and storytelling character presets."""
    voices: List[VoiceMetadata] = []
    if include_base_ids:
        voices.extend(
            [
                VoiceMetadata(
                    voice_id=female_base,
                    label="Pallavi (Tamil Female / தமிழ் பெண் குரல்)",
                    language="ta-IN",
                    adapter=adapter_id,
                    base_voice=female_base,
                    role="narrator",
                    preset_defaults=VoicePresetDefaults(pitch=0.0, rate=1.0, pause_ms=350),
                ),
                VoiceMetadata(
                    voice_id=male_base,
                    label="Valluvar (Tamil Male / தமிழ் ஆண் குரல்)",
                    language="ta-IN",
                    adapter=adapter_id,
                    base_voice=male_base,
                    role="narrator",
                    preset_defaults=VoicePresetDefaults(pitch=0.0, rate=1.0, pause_ms=350),
                ),
            ]
        )

    voices.extend(
        [
            VoiceMetadata(
                voice_id="ta-narrator",
                label="Tamil Narrator (கதைசொல்லி)",
                language="ta-IN",
                adapter=adapter_id,
                base_voice=female_base,
                role="narrator",
                preset_defaults=VoicePresetDefaults(pitch=0.0, rate=0.95, pause_ms=400),
            ),
            VoiceMetadata(
                voice_id="ta-elder",
                label="Tamil Elder / Grandmother (பாட்டி)",
                language="ta-IN",
                adapter=adapter_id,
                base_voice=female_base,
                role="elder",
                preset_defaults=VoicePresetDefaults(pitch=-2.5, rate=0.85, pause_ms=450),
            ),
            VoiceMetadata(
                voice_id="ta-child",
                label="Tamil Child (குழந்தை)",
                language="ta-IN",
                adapter=adapter_id,
                base_voice=female_base,
                role="child",
                preset_defaults=VoicePresetDefaults(pitch=3.5, rate=1.08, pause_ms=300),
            ),
            VoiceMetadata(
                voice_id="ta-grandfather",
                label="Tamil Grandfather (தாத்தா)",
                language="ta-IN",
                adapter=adapter_id,
                base_voice=male_base,
                role="elder",
                preset_defaults=VoicePresetDefaults(pitch=-2.0, rate=0.88, pause_ms=450),
            ),
        ]
    )
    return voices


def _rate_multiplier_to_edge_str(rate: float) -> str:
    pct = int(round((float(np.clip(rate, 0.5, 2.0)) - 1.0) * 100.0))
    return f"{pct:+d}%"


def _pitch_semitones_to_edge_str(pitch_semitones: float) -> str:
    hz = int(round(float(np.clip(pitch_semitones, -12.0, 12.0)) * 6.0))
    return f"{hz:+d}Hz"


class EdgeTTSAdapter(BaseTTSAdapter):
    """Cloud neural Tamil TTS adapter using Microsoft Edge-TTS (ta-IN-PallaviNeural / ta-IN-ValluvarNeural)."""

    adapter_id = "edge_tts"
    supported_languages = ("ta-IN",)
    requires_exclusive_lock = False

    def __init__(self, timeout_sec: float = DEFAULT_REQUEST_TIMEOUT_SEC) -> None:
        self.timeout_sec = timeout_sec
        self._voices = build_tamil_voice_catalog(
            self.adapter_id,
            female_base="ta-IN-PallaviNeural",
            male_base="ta-IN-ValluvarNeural",
            include_base_ids=True,
        )
        self._voice_map = {v.voice_id: v for v in self._voices}

    @property
    def is_available(self) -> bool:
        try:
            import edge_tts  # type: ignore  # noqa: F401

            return True
        except ImportError:
            return False

    def list_voices(self) -> List[VoiceMetadata]:
        return list(self._voices)

    def get_voice(self, voice_id: str) -> Optional[VoiceMetadata]:
        return self._voice_map.get(voice_id)

    async def _fetch_edge_audio(
        self,
        text: str,
        base_voice: str,
        rate_str: str,
        pitch_str: str,
    ) -> bytes:
        try:
            import edge_tts  # type: ignore
        except ImportError as exc:
            raise TTSAdapterError(
                "edge-tts package is not installed. Install with `pip install edge-tts` or configure a local Tamil adapter.",
                "edge-tts தொகுப்பு நிறுவப்படவில்லை. உள்ளூர் தமிழ் குரல் சேவையை அமைக்கவும்.",
                adapter_id=self.adapter_id,
                error_code="edge_tts_not_installed",
                status_code=503,
                voice_id=base_voice,
            ) from exc

        communicate = edge_tts.Communicate(
            text=text,
            voice=base_voice,
            rate=rate_str,
            pitch=pitch_str,
        )
        audio_chunks: List[bytes] = []
        async for message in communicate.stream():
            if message.get("type") == "audio":
                data = message.get("data")
                if data:
                    audio_chunks.append(data)
        return b"".join(audio_chunks)

    async def synthesize(self, request: TTSRequest) -> TTSAudioSegment:
        voice_id = request.voice_id or "ta-IN-PallaviNeural"
        meta = self.get_voice(voice_id)
        if meta is None:
            raise VoiceNotFoundError(voice_id)

        if not request.text.strip():
            return TTSAudioSegment(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=SAMPLE_RATE,
                adapter_id=self.adapter_id,
                voice_id=voice_id,
            )

        pitch = request.pitch if request.pitch is not None else meta.preset_defaults.pitch
        rate = request.rate if request.rate is not None else meta.preset_defaults.rate
        timeout = request.timeout_sec or self.timeout_sec

        try:
            raw_audio = await asyncio.wait_for(
                self._fetch_edge_audio(
                    request.text.strip(),
                    meta.base_voice,
                    _rate_multiplier_to_edge_str(rate),
                    _pitch_semitones_to_edge_str(pitch),
                ),
                timeout=timeout,
            )
        except asyncio.TimeoutError as exc:
            raise TTSAdapterTimeoutError(
                f"Edge-TTS request for '{voice_id}' timed out after {timeout:.1f}s.",
                adapter_id=self.adapter_id,
                voice_id=voice_id,
                timeout_sec=timeout,
            ) from exc
        except TTSAdapterError:
            raise
        except Exception as exc:
            raise TTSAdapterError(
                f"Edge-TTS cloud provider failed for '{voice_id}': {exc}",
                f"மேகத் தமிழ் குரல் சேவை ('{voice_id}') தோல்வியடைந்தது: {exc}",
                adapter_id=self.adapter_id,
                error_code="edge_tts_provider_error",
                status_code=503,
                voice_id=voice_id,
            ) from exc

        if not raw_audio:
            raise TTSAdapterError(
                f"Edge-TTS returned empty audio for '{voice_id}'.",
                f"மேகத் தமிழ் குரல் சேவை ('{voice_id}') காலியான ஒலியைத் திருப்பியது.",
                adapter_id=self.adapter_id,
                error_code="edge_tts_empty_audio",
                status_code=503,
                voice_id=voice_id,
            )

        samples, sr = await asyncio.to_thread(decode_audio_bytes, raw_audio)
        return TTSAudioSegment(
            samples=samples,
            sample_rate=sr,
            adapter_id=self.adapter_id,
            voice_id=voice_id,
        )


# ---------------------------------------------------------------------------
# Local Open-Source Tamil TTS Adapter (Meta MMS-TTS-Tamil)
# ---------------------------------------------------------------------------


class LocalTamilTTSAdapter(BaseTTSAdapter):
    """Local open-source Tamil TTS adapter backed by Meta MMS-TTS-Tamil (facebook/mms-tts-tam)."""

    adapter_id = "mms_tamil"
    supported_languages = ("ta-IN",)
    requires_exclusive_lock = False

    def __init__(
        self,
        model_id: Optional[str] = None,
        device: Optional[str] = None,
        timeout_sec: float = DEFAULT_REQUEST_TIMEOUT_SEC,
        include_shared_presets: bool = True,
    ) -> None:
        self.model_id = model_id or os.environ.get("MMS_TAMIL_MODEL_ID", "facebook/mms-tts-tam")
        self.device = device or os.environ.get("MMS_TAMIL_DEVICE", "cpu")
        self.timeout_sec = timeout_sec
        self._model: Any = None
        self._tokenizer: Any = None
        self._load_lock = threading.Lock()

        voices: List[VoiceMetadata] = [
            VoiceMetadata(
                voice_id="ta-IN-mms-female",
                label="MMS Tamil Voice 1 (உள்ளூர் தமிழ் குரல் 1)",
                language="ta-IN",
                adapter=self.adapter_id,
                base_voice=self.model_id,
                role="narrator",
                preset_defaults=VoicePresetDefaults(pitch=0.0, rate=1.0, pause_ms=350),
            ),
            VoiceMetadata(
                voice_id="ta-IN-mms-male",
                label="MMS Tamil Voice 2 (உள்ளூர் தமிழ் குரல் 2)",
                language="ta-IN",
                adapter=self.adapter_id,
                base_voice=self.model_id,
                role="narrator",
                preset_defaults=VoicePresetDefaults(pitch=-2.5, rate=0.95, pause_ms=350),
            ),
        ]
        if include_shared_presets:
            voices.extend(
                build_tamil_voice_catalog(
                    self.adapter_id,
                    female_base=self.model_id,
                    male_base=self.model_id,
                    include_base_ids=False,
                )
            )
        self._voices = voices
        self._voice_map = {v.voice_id: v for v in self._voices}

    @property
    def is_available(self) -> bool:
        try:
            import torch  # type: ignore  # noqa: F401
            import transformers  # type: ignore  # noqa: F401

            return True
        except ImportError:
            return False

    def list_voices(self) -> List[VoiceMetadata]:
        return list(self._voices)

    def get_voice(self, voice_id: str) -> Optional[VoiceMetadata]:
        return self._voice_map.get(voice_id)

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        with self._load_lock:
            if self._model is not None and self._tokenizer is not None:
                return
            try:
                import torch  # type: ignore
                from transformers import AutoTokenizer, VitsModel  # type: ignore
            except ImportError as exc:
                raise TTSAdapterError(
                    "Local MMS-TTS-Tamil requires 'torch' and 'transformers'.",
                    "உள்ளூர் தமிழ் குரல் சேவைக்கு 'torch' மற்றும் 'transformers' தேவை.",
                    adapter_id=self.adapter_id,
                    error_code="mms_tamil_missing_dependencies",
                    status_code=503,
                ) from exc

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self._model = VitsModel.from_pretrained(self.model_id)
            if self.device != "cpu" and torch.cuda.is_available():
                self._model = self._model.to(self.device)
            self._model.eval()

    def _synthesize_sync(self, text: str) -> Tuple[np.ndarray, int]:
        import torch  # type: ignore

        self._ensure_loaded()
        inputs = self._tokenizer(text, return_tensors="pt")
        if self.device != "cpu" and torch.cuda.is_available():
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            output = self._model(**inputs).waveform
        waveform = output.squeeze().detach().cpu().numpy().astype(np.float32)
        sr = int(getattr(self._model.config, "sampling_rate", 16_000))
        return to_mono_float32(waveform), sr

    async def synthesize(self, request: TTSRequest) -> TTSAudioSegment:
        voice_id = request.voice_id or "ta-IN-mms-female"
        meta = self.get_voice(voice_id)
        defaults = meta.preset_defaults if meta else VoicePresetDefaults()

        if not request.text.strip():
            return TTSAudioSegment(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=SAMPLE_RATE,
                adapter_id=self.adapter_id,
                voice_id=voice_id,
            )

        timeout = request.timeout_sec or self.timeout_sec
        try:
            samples, sr = await asyncio.wait_for(
                asyncio.to_thread(self._synthesize_sync, request.text.strip()),
                timeout=timeout,
            )
        except asyncio.TimeoutError as exc:
            raise TTSAdapterTimeoutError(
                f"Local MMS-TTS-Tamil timed out after {timeout:.1f}s.",
                adapter_id=self.adapter_id,
                voice_id=voice_id,
                timeout_sec=timeout,
            ) from exc
        except TTSAdapterError:
            raise
        except Exception as exc:
            raise TTSAdapterError(
                f"Local MMS-TTS-Tamil failed: {exc}",
                f"உள்ளூர் தமிழ் குரல் உருவாக்கம் தோல்வியடைந்தது: {exc}",
                adapter_id=self.adapter_id,
                error_code="mms_tamil_synthesis_failed",
                status_code=503,
                voice_id=voice_id,
            ) from exc

        samples = resample_audio(samples, sr, SAMPLE_RATE)
        pitch = request.pitch if request.pitch is not None else defaults.pitch
        rate = request.rate if request.rate is not None else defaults.rate
        samples = apply_pitch_and_rate(samples, SAMPLE_RATE, pitch_semitones=pitch, rate=rate)

        return TTSAudioSegment(
            samples=samples,
            sample_rate=SAMPLE_RATE,
            adapter_id=self.adapter_id,
            voice_id=voice_id,
        )


# ---------------------------------------------------------------------------
# Adapter Registry & Routing with Graceful Fallback
# ---------------------------------------------------------------------------


class TTSAdapterRegistry:
    """Routes voice requests to registered TTS adapters with optional Tamil fallback."""

    def __init__(
        self,
        adapters: Optional[Sequence[BaseTTSAdapter]] = None,
        *,
        default_voice: Optional[str] = None,
        fallback_adapters: Optional[Dict[str, BaseTTSAdapter]] = None,
        request_timeout_sec: float = DEFAULT_REQUEST_TIMEOUT_SEC,
    ) -> None:
        self._adapters: Dict[str, BaseTTSAdapter] = {}
        self._fallback_adapters: Dict[str, BaseTTSAdapter] = dict(fallback_adapters or {})
        self._voice_index: Dict[str, Tuple[BaseTTSAdapter, VoiceMetadata]] = {}
        self.request_timeout_sec = request_timeout_sec
        self._explicit_default_voice = default_voice

        for adapter in adapters or ():
            self.register_adapter(adapter)

    def register_adapter(self, adapter: BaseTTSAdapter) -> None:
        self._adapters[adapter.adapter_id] = adapter
        for meta in adapter.list_voices():
            # Preserve first-registered adapter for shared preset IDs
            if meta.voice_id not in self._voice_index:
                self._voice_index[meta.voice_id] = (adapter, meta)

    def set_fallback_adapter(self, primary_adapter_id: str, fallback_adapter: BaseTTSAdapter) -> None:
        self._fallback_adapters[primary_adapter_id] = fallback_adapter

    def get_adapter(self, adapter_id: str) -> Optional[BaseTTSAdapter]:
        return self._adapters.get(adapter_id)

    def list_adapters(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": adapter.adapter_id,
                "languages": list(adapter.supported_languages),
                "available": adapter.is_available,
                "voice_count": len(adapter.list_voices()),
                "fallback": (
                    self._fallback_adapters[adapter.adapter_id].adapter_id
                    if adapter.adapter_id in self._fallback_adapters
                    else None
                ),
            }
            for adapter in self._adapters.values()
        ]

    def list_voice_metadata(self) -> List[VoiceMetadata]:
        return [meta for _, meta in self._voice_index.values()]

    def list_voice_ids(self) -> List[str]:
        return sorted(self._voice_index.keys())

    @property
    def default_voice(self) -> Optional[str]:
        if self._explicit_default_voice and self._explicit_default_voice in self._voice_index:
            return self._explicit_default_voice

        vibevoice = self._adapters.get("vibevoice")
        if vibevoice is not None:
            vv_default = getattr(getattr(vibevoice, "service", None), "default_voice_key", None)
            if vv_default and vv_default in self._voice_index:
                return vv_default

        for preferred in ("ta-IN-PallaviNeural", "ta-narrator", "ta-IN-mms-female"):
            if preferred in self._voice_index:
                return preferred

        ids = self.list_voice_ids()
        return ids[0] if ids else None

    def resolve(self, voice_id: Optional[str]) -> Tuple[BaseTTSAdapter, VoiceMetadata]:
        target_id = voice_id or self.default_voice
        if not target_id or target_id not in self._voice_index:
            raise VoiceNotFoundError(target_id or "")
        return self._voice_index[target_id]

    def get_config_payload(self) -> Dict[str, Any]:
        metadata_list = sorted(
            (meta.to_dict() for meta in self.list_voice_metadata()),
            key=lambda item: item["voice_id"],
        )
        return {
            "voices": [item["voice_id"] for item in metadata_list],
            "default_voice": self.default_voice,
            "voice_metadata": metadata_list,
            "adapters": self.list_adapters(),
            "sample_rate": SAMPLE_RATE,
        }

    async def synthesize(self, request: TTSRequest) -> TTSAudioSegment:
        adapter, meta = self.resolve(request.voice_id)
        effective_request = TTSRequest(
            text=request.text,
            voice_id=meta.voice_id,
            pitch=request.pitch if request.pitch is not None else meta.preset_defaults.pitch,
            rate=request.rate if request.rate is not None else meta.preset_defaults.rate,
            cfg_scale=request.cfg_scale,
            inference_steps=request.inference_steps,
            timeout_sec=request.timeout_sec or self.request_timeout_sec,
        )
        try:
            return await adapter.synthesize(effective_request)
        except TTSAdapterError as primary_err:
            fallback = self._fallback_adapters.get(adapter.adapter_id)
            if fallback is not None and fallback.adapter_id != adapter.adapter_id:
                try:
                    return await fallback.synthesize(effective_request)
                except TTSAdapterError as fallback_err:
                    raise TTSAdapterError(
                        f"Primary adapter '{adapter.adapter_id}' failed ({primary_err.message_en}) "
                        f"and fallback adapter '{fallback.adapter_id}' also failed ({fallback_err.message_en}).",
                        f"முதன்மை குரல் சேவை ('{adapter.adapter_id}') மற்றும் மாற்று சேவை ('{fallback.adapter_id}') இரண்டும் தோல்வியடைந்தன.",
                        adapter_id=adapter.adapter_id,
                        error_code="tts_all_adapters_failed",
                        status_code=primary_err.status_code,
                        voice_id=meta.voice_id,
                    ) from fallback_err
            raise

    async def stream(
        self,
        request: TTSRequest,
        *,
        log_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> AsyncIterator[np.ndarray]:
        adapter, meta = self.resolve(request.voice_id)
        effective_request = TTSRequest(
            text=request.text,
            voice_id=meta.voice_id,
            pitch=request.pitch if request.pitch is not None else meta.preset_defaults.pitch,
            rate=request.rate if request.rate is not None else meta.preset_defaults.rate,
            cfg_scale=request.cfg_scale,
            inference_steps=request.inference_steps,
            timeout_sec=request.timeout_sec or self.request_timeout_sec,
        )
        yielded_any = False
        try:
            async for chunk in adapter.stream(
                effective_request,
                log_callback=log_callback,
                stop_event=stop_event,
            ):
                yielded_any = True
                yield chunk
        except TTSAdapterError as primary_err:
            fallback = self._fallback_adapters.get(adapter.adapter_id)
            if not yielded_any and fallback is not None and fallback.adapter_id != adapter.adapter_id:
                if log_callback:
                    log_callback(
                        "adapter_fallback",
                        {
                            "from_adapter": adapter.adapter_id,
                            "to_adapter": fallback.adapter_id,
                            "reason": primary_err.message_en,
                        },
                    )
                async for chunk in fallback.stream(
                    effective_request,
                    log_callback=log_callback,
                    stop_event=stop_event,
                ):
                    yield chunk
                return
            raise


def build_registry_from_env(
    *,
    vibevoice_service: Optional[Any] = None,
    service_factory: Optional[Callable[[str, str], Any]] = None,
) -> Tuple[TTSAdapterRegistry, Optional[Any]]:
    """Build a TTSAdapterRegistry from environment variables without requiring GPU/MODEL_PATH."""
    raw_adapters = os.environ.get("TTS_ADAPTERS", "auto").strip()
    timeout_sec = float(os.environ.get("TTS_REQUEST_TIMEOUT_SEC", str(DEFAULT_REQUEST_TIMEOUT_SEC)))
    default_voice = os.environ.get("DEFAULT_VOICE") or None
    fallback_name = os.environ.get("TAMIL_TTS_FALLBACK_ADAPTER", "").strip().lower()

    model_path = os.environ.get("MODEL_PATH")
    device = os.environ.get("MODEL_DEVICE", "cuda")

    if raw_adapters.lower() in ("", "auto"):
        adapter_names: List[str] = []
        if vibevoice_service is not None or model_path:
            adapter_names.append("vibevoice")
        adapter_names.append("edge_tts")
    else:
        adapter_names = [item.strip().lower() for item in raw_adapters.split(",") if item.strip()]

    adapters: List[BaseTTSAdapter] = []
    loaded_service = vibevoice_service
    edge_enabled = "edge_tts" in adapter_names

    for name in adapter_names:
        if name == "vibevoice":
            if loaded_service is None:
                if not model_path:
                    raise RuntimeError("MODEL_PATH not set in environment for 'vibevoice' adapter")
                if service_factory is None:
                    raise RuntimeError("VibeVoice service factory not available")
                loaded_service = service_factory(model_path, device)
                loaded_service.load()
            adapters.append(VibeVoiceAdapter(loaded_service))
        elif name == "edge_tts":
            adapters.append(EdgeTTSAdapter(timeout_sec=timeout_sec))
        elif name in ("mms_tamil", "local_tamil"):
            adapters.append(
                LocalTamilTTSAdapter(
                    timeout_sec=timeout_sec,
                    include_shared_presets=not edge_enabled,
                )
            )
        else:
            raise ValueError(f"Unsupported TTS adapter specified in TTS_ADAPTERS: {name!r}")

    registry = TTSAdapterRegistry(
        adapters,
        default_voice=default_voice,
        request_timeout_sec=timeout_sec,
    )

    if fallback_name in ("mms_tamil", "local_tamil"):
        fallback_adapter = registry.get_adapter("mms_tamil") or LocalTamilTTSAdapter(
            timeout_sec=timeout_sec,
            include_shared_presets=True,
        )
        if registry.get_adapter("edge_tts") is not None:
            registry.set_fallback_adapter("edge_tts", fallback_adapter)

    return registry, loaded_service
