from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field, field_validator

try:
    from .tts_adapters import (
        DEFAULT_REQUEST_TIMEOUT_SEC,
        SAMPLE_RATE,
        TTSAdapterError,
        TTSAdapterRegistry,
        TTSRequest,
        float32_to_pcm16,
        generate_silence,
        normalize_peak,
        pcm16_to_wav,
        resample_audio,
    )
except ImportError:  # pragma: no cover - direct script import fallback
    from tts_adapters import (
        DEFAULT_REQUEST_TIMEOUT_SEC,
        SAMPLE_RATE,
        TTSAdapterError,
        TTSAdapterRegistry,
        TTSRequest,
        float32_to_pcm16,
        generate_silence,
        normalize_peak,
        pcm16_to_wav,
        resample_audio,
    )


class DialogueTurn(BaseModel):
    character_id: str = Field(..., min_length=1, description="Character identifier (e.g., narrator, paatti, child)")
    voice_id: str = Field(..., min_length=1, description="Voice or character preset ID from GET /config")
    text: str = Field(..., min_length=1, description="UTF-8 dialogue text (Tamil, English, or bilingual)")
    pitch: Optional[float] = Field(default=None, ge=-12.0, le=12.0, description="Optional pitch override in semitones")
    rate: Optional[float] = Field(default=None, ge=0.5, le=2.0, description="Optional speaking rate multiplier")
    pause_ms: Optional[int] = Field(
        default=None,
        ge=0,
        le=5000,
        description="Optional silence gap in milliseconds after this turn",
    )
    cfg_scale: Optional[float] = Field(default=None, gt=0.0, description="Optional VibeVoice CFG scale")
    inference_steps: Optional[int] = Field(default=None, gt=0, description="Optional VibeVoice inference steps")

    @field_validator("character_id", "voice_id", "text")
    @classmethod
    def _must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be empty or whitespace-only")
        return stripped


class DialogueSynthesisRequest(BaseModel):
    turns: List[DialogueTurn] = Field(..., min_length=1, description="Ordered list of dialogue turns")
    default_pause_ms: int = Field(
        default=350,
        ge=0,
        le=5000,
        description="Default silence gap in milliseconds inserted between consecutive turns",
    )
    output_format: Literal["wav", "pcm16"] = Field(
        default="wav",
        description="Output audio framing: 'wav' (24 kHz mono PCM16 WAV) or 'pcm16' (raw 24 kHz mono PCM16 bytes)",
    )
    normalize_peak: bool = Field(default=True, description="Normalize peak amplitude per turn and on final track")
    target_peak: float = Field(default=0.95, gt=0.0, le=1.0, description="Target peak amplitude when normalizing")


@dataclass
class SequencedTurnInfo:
    turn_index: int
    character_id: str
    voice_id: str
    adapter_id: str
    start_sample: int
    end_sample: int
    pause_after_ms: int


@dataclass
class SequencedDialogueResult:
    samples: np.ndarray  # 24_000 Hz mono float32
    pcm16_bytes: bytes
    audio_bytes: bytes  # WAV or PCM16 depending on output_format
    output_format: str
    sample_rate: int
    duration_sec: float
    turns: List[SequencedTurnInfo]

    @property
    def media_type(self) -> str:
        return "audio/wav" if self.output_format == "wav" else "audio/pcm"


class DialogueSequencer:
    """Synthesizes and sequences multi-character dialogue turns into one 24 kHz mono PCM16 track."""

    def __init__(
        self,
        registry: TTSAdapterRegistry,
        *,
        sample_rate: int = SAMPLE_RATE,
        exclusive_lock: Optional[asyncio.Lock] = None,
        request_timeout_sec: float = DEFAULT_REQUEST_TIMEOUT_SEC,
    ) -> None:
        self.registry = registry
        self.sample_rate = sample_rate
        self.exclusive_lock = exclusive_lock
        self.request_timeout_sec = request_timeout_sec

    async def _synthesize_turn(
        self,
        turn: DialogueTurn,
        turn_index: int,
    ) -> Tuple[np.ndarray, str, int]:
        adapter, meta = self.registry.resolve(turn.voice_id)
        tts_request = TTSRequest(
            text=turn.text,
            voice_id=meta.voice_id,
            pitch=turn.pitch if turn.pitch is not None else meta.preset_defaults.pitch,
            rate=turn.rate if turn.rate is not None else meta.preset_defaults.rate,
            cfg_scale=turn.cfg_scale if turn.cfg_scale is not None else 1.5,
            inference_steps=turn.inference_steps,
            timeout_sec=self.request_timeout_sec,
        )

        acquired = False
        try:
            if adapter.requires_exclusive_lock and self.exclusive_lock is not None:
                await asyncio.wait_for(
                    self.exclusive_lock.acquire(),
                    timeout=self.request_timeout_sec,
                )
                acquired = True
            segment = await self.registry.synthesize(tts_request)
        except asyncio.TimeoutError as exc:
            raise TTSAdapterError(
                f"Timed out waiting for TTS lock on turn {turn_index} ({turn.character_id}).",
                f"உரையாடல் பகுதி {turn_index + 1} ({turn.character_id}) நேர வரம்பை மீறியது.",
                adapter_id=adapter.adapter_id,
                error_code="tts_lock_timeout",
                status_code=504,
                voice_id=meta.voice_id,
            ) from exc
        finally:
            if acquired and self.exclusive_lock is not None:
                self.exclusive_lock.release()

        resampled = resample_audio(segment.samples, segment.sample_rate, self.sample_rate)
        pause_ms = (
            turn.pause_ms
            if turn.pause_ms is not None
            else meta.preset_defaults.pause_ms
        )
        return resampled, segment.adapter_id, pause_ms

    async def synthesize_dialogue(
        self,
        request: DialogueSynthesisRequest,
    ) -> SequencedDialogueResult:
        # Pre-validate all requested voice IDs before running synthesis
        for turn in request.turns:
            self.registry.resolve(turn.voice_id)

        segments: List[np.ndarray] = []
        turn_infos: List[SequencedTurnInfo] = []
        cursor = 0
        total_turns = len(request.turns)

        for idx, turn in enumerate(request.turns):
            samples, adapter_id, resolved_pause_ms = await self._synthesize_turn(turn, idx)
            if request.normalize_peak and samples.size > 0:
                samples = normalize_peak(samples, target_peak=request.target_peak)

            start_sample = cursor
            end_sample = cursor + int(samples.size)
            segments.append(samples)
            cursor = end_sample

            is_last = idx == total_turns - 1
            if turn.pause_ms is not None:
                pause_after_ms = turn.pause_ms
            elif not is_last:
                pause_after_ms = request.default_pause_ms
            else:
                pause_after_ms = 0

            if pause_after_ms > 0:
                silence = generate_silence(pause_after_ms, self.sample_rate)
                segments.append(silence)
                cursor += int(silence.size)

            turn_infos.append(
                SequencedTurnInfo(
                    turn_index=idx,
                    character_id=turn.character_id,
                    voice_id=turn.voice_id,
                    adapter_id=adapter_id,
                    start_sample=start_sample,
                    end_sample=end_sample,
                    pause_after_ms=pause_after_ms,
                )
            )

        if segments:
            combined = np.ascontiguousarray(np.concatenate(segments), dtype=np.float32)
        else:
            combined = np.zeros(0, dtype=np.float32)

        if request.normalize_peak and combined.size > 0:
            combined = normalize_peak(combined, target_peak=request.target_peak)

        pcm16 = float32_to_pcm16(combined)
        audio_bytes = (
            pcm16_to_wav(pcm16, sample_rate=self.sample_rate, channels=1)
            if request.output_format == "wav"
            else pcm16
        )
        duration_sec = float(combined.size) / float(self.sample_rate)

        return SequencedDialogueResult(
            samples=combined,
            pcm16_bytes=pcm16,
            audio_bytes=audio_bytes,
            output_format=request.output_format,
            sample_rate=self.sample_rate,
            duration_sec=duration_sec,
            turns=turn_infos,
        )
