"""
Audio Input Handling and Preprocessing Utilities
------------------------------------------------
Converts browser-recorded audio (WebM, OGG, MP4, MP3, WAV, FLAC) into
16 kHz mono 16-bit PCM WAV files suitable for AI4Bharat IndicConformer
and other local/online STT engines.

Also performs lightweight signal quality checks (silence detection,
duration bounds, DC-offset removal, and peak normalization) so unclear
speech or background-noise-only recordings are handled gracefully.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
MIN_AUDIO_DURATION_SEC = 0.35
MAX_AUDIO_DURATION_SEC = 45.0
# RMS threshold (normalized -1.0..1.0 float32) below which audio is treated as silence/too quiet
MIN_RMS_THRESHOLD = 0.004


@dataclass
class AudioValidationResult:
    """Result of validating and normalizing an incoming audio recording."""

    valid: bool
    wav_path: Optional[str] = None
    duration_sec: float = 0.0
    rms_level: float = 0.0
    peak_level: float = 0.0
    is_silent: bool = False
    is_clipped: bool = False
    error_code: Optional[str] = None
    error_message: Optional[str] = None


def _find_ffmpeg_executable() -> Optional[str]:
    """Locate ffmpeg either on PATH or via the bundled imageio-ffmpeg binary."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and os.path.isfile(bundled):
            return bundled
    except Exception:
        pass

    return None


def convert_to_16khz_mono_wav(input_path: str, output_wav_path: str) -> None:
    """
    Convert any supported audio file to 16 kHz, mono, 16-bit PCM WAV.
    Uses ffmpeg (system or bundled imageio-ffmpeg). If input is already a valid
    16 kHz mono 16-bit WAV and ffmpeg is unavailable, falls back to pure-Python check.
    """
    ffmpeg_exe = _find_ffmpeg_executable()
    if ffmpeg_exe:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            input_path,
            "-ac",
            str(TARGET_CHANNELS),
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-sample_fmt",
            "s16",
            "-f",
            "wav",
            output_wav_path,
        ]
        completed = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=30,
        )
        if completed.returncode != 0 or not os.path.isfile(output_wav_path):
            stderr_text = completed.stderr.decode("utf-8", errors="ignore").strip()
            raise RuntimeError(f"Audio conversion failed: {stderr_text[-300:]}")
        return

    # Fallback if ffmpeg is not available: accept already-formatted WAV files directly
    try:
        with wave.open(input_path, "rb") as wf:
            if (
                wf.getnchannels() == TARGET_CHANNELS
                and wf.getframerate() == TARGET_SAMPLE_RATE
                and wf.getsampwidth() == 2
            ):
                shutil.copyfile(input_path, output_wav_path)
                return
    except wave.Error:
        pass

    raise RuntimeError(
        "FFmpeg is not available to convert non-WAV browser audio. "
        "Install imageio-ffmpeg or add ffmpeg to PATH."
    )


def _read_pcm16_wav(wav_path: str) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file into a float32 numpy array in [-1.0, 1.0]."""
    with wave.open(wav_path, "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit")

    samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)
    return samples, sample_rate


def _write_pcm16_wav(wav_path: str, samples: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> None:
    """Write a float32 numpy array in [-1.0, 1.0] to a 16-bit mono PCM WAV file."""
    clipped = np.clip(samples, -1.0, 1.0)
    int16_data = (clipped * 32767.0).astype(np.int16)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16_data.tobytes())


def preprocess_and_validate_audio(
    raw_audio_bytes: bytes,
    original_filename: str = "recording.webm",
    work_dir: Optional[str] = None,
) -> AudioValidationResult:
    """
    Save uploaded audio bytes, convert to 16 kHz mono PCM WAV, apply DC-offset removal
    and gentle peak normalization, and validate duration and energy levels.
    """
    if not raw_audio_bytes or len(raw_audio_bytes) < 100:
        return AudioValidationResult(
            valid=False,
            is_silent=True,
            error_code="EMPTY_AUDIO",
            error_message="No audio data was received. Please press the microphone and speak.",
        )

    target_dir = work_dir or tempfile.mkdtemp(prefix="voice_proc_")
    os.makedirs(target_dir, exist_ok=True)

    ext = Path(original_filename).suffix.lower() or ".webm"
    raw_path = os.path.join(target_dir, f"input{ext}")
    converted_path = os.path.join(target_dir, "converted_16k.wav")
    normalized_path = os.path.join(target_dir, "normalized_16k.wav")

    with open(raw_path, "wb") as f:
        f.write(raw_audio_bytes)

    try:
        convert_to_16khz_mono_wav(raw_path, converted_path)
        samples, sample_rate = _read_pcm16_wav(converted_path)
    except Exception as exc:
        return AudioValidationResult(
            valid=False,
            error_code="AUDIO_DECODE_ERROR",
            error_message=f"Could not decode audio recording: {exc}",
        )

    duration_sec = float(len(samples) / max(sample_rate, 1))
    if duration_sec < MIN_AUDIO_DURATION_SEC:
        return AudioValidationResult(
            valid=False,
            duration_sec=duration_sec,
            is_silent=True,
            error_code="AUDIO_TOO_SHORT",
            error_message="Recording was too short. Please hold or speak for at least 1 second.",
        )

    if duration_sec > MAX_AUDIO_DURATION_SEC:
        return AudioValidationResult(
            valid=False,
            duration_sec=duration_sec,
            error_code="AUDIO_TOO_LONG",
            error_message="Recording exceeded 45 seconds. Please speak a shorter sentence.",
        )

    # Remove DC offset
    samples = samples - np.mean(samples)

    rms_level = float(np.sqrt(np.mean(np.square(samples)))) if len(samples) else 0.0
    peak_level = float(np.max(np.abs(samples))) if len(samples) else 0.0
    is_clipped = peak_level >= 0.99

    if rms_level < MIN_RMS_THRESHOLD:
        return AudioValidationResult(
            valid=False,
            duration_sec=duration_sec,
            rms_level=rms_level,
            peak_level=peak_level,
            is_silent=True,
            error_code="AUDIO_SILENT",
            error_message="No clear speech detected (audio too quiet). Please speak closer to the microphone.",
        )

    # Gentle peak normalization to 0.85 if audio is quiet, improving STT robustness
    if 0.0 < peak_level < 0.7:
        samples = samples * (0.85 / peak_level)

    _write_pcm16_wav(normalized_path, samples, sample_rate)

    return AudioValidationResult(
        valid=True,
        wav_path=normalized_path,
        duration_sec=round(duration_sec, 2),
        rms_level=round(rms_level, 4),
        peak_level=round(peak_level, 4),
        is_silent=False,
        is_clipped=is_clipped,
    )


def cleanup_temp_dir(path: Optional[str]) -> None:
    """Safely remove a temporary working directory or file parent."""
    if not path:
        return
    try:
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        elif os.path.isfile(path):
            parent = os.path.dirname(path)
            if os.path.basename(parent).startswith("voice_proc_"):
                shutil.rmtree(parent, ignore_errors=True)
            else:
                os.remove(path)
    except OSError:
        pass
