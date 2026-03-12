"""Audio format conversion and level utilities."""
import numpy as np
from scipy import signal

from config import AZURE_SAMPLE_RATE, NOISE_REDUCTION

# High-pass cutoff for rumble removal (Hz) — speech is typically 85+ Hz
HPF_CUTOFF_HZ = 80

# Optional WebRTC/av import for resample_audio
try:
    from av import AudioFrame
    _HAS_AV = True
except ImportError:
    _HAS_AV = False


def audio_level_db(audio_bytes: bytes) -> float:
    """Rough audio level in dB (0 = silent, -60 = very quiet)."""
    arr = np.frombuffer(audio_bytes, dtype=np.int16)
    rms = np.sqrt(np.mean(arr.astype(np.float64) ** 2))
    if rms < 1:
        return -60.0
    return 20 * np.log10(rms / 32768)


def _high_pass_filter(arr: np.ndarray, sample_rate: int, cutoff_hz: float = HPF_CUTOFF_HZ) -> np.ndarray:
    """Apply high-pass filter to remove low-frequency rumble (AC hum, fan noise)."""
    nyquist = sample_rate / 2.0
    normalized = min(cutoff_hz / nyquist, 0.99)
    b, a = signal.butter(4, normalized, btype="high")
    return signal.filtfilt(b, a, arr.astype(np.float64))


def pcm_to_azure_format(raw_pcm: bytes, sample_rate: int = 48000) -> bytes:
    """Convert raw PCM (int16) to Azure format (16 kHz mono).
    Optionally applies high-pass filter for noise reduction when NOISE_REDUCTION=1.
    """
    arr = np.frombuffer(raw_pcm, dtype=np.int16)
    arr = arr.astype(np.float32) / 32768.0
    if sample_rate != AZURE_SAMPLE_RATE:
        num_samples = int(len(arr) * AZURE_SAMPLE_RATE / sample_rate)
        arr = signal.resample(arr, num_samples)
        effective_rate = AZURE_SAMPLE_RATE
    else:
        effective_rate = sample_rate
    arr = np.clip(arr * 32767, -32768, 32767).astype(np.int16)
    if NOISE_REDUCTION and len(arr) > 64:
        arr_float = arr.astype(np.float64) / 32768.0
        arr_float = _high_pass_filter(arr_float, effective_rate)
        arr = np.clip(arr_float * 32767, -32768, 32767).astype(np.int16)
    return arr.tobytes()


def resample_audio(frame: "AudioFrame") -> bytes:
    """Convert WebRTC audio frame to Azure-compatible 16 kHz mono PCM."""
    if not _HAS_AV:
        raise ImportError("av is required for resample_audio (WebRTC)")
    arr = frame.to_ndarray()
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32) / 32768.0
    orig_rate = frame.sample_rate
    if orig_rate != AZURE_SAMPLE_RATE:
        num_samples = int(len(arr) * AZURE_SAMPLE_RATE / orig_rate)
        arr = signal.resample(arr, num_samples)
    arr = np.clip(arr * 32767, -32768, 32767).astype(np.int16)
    return arr.tobytes()
