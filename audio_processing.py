
"""
PlantWhisper - Audio Processing Engine
"""

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import stft


def load_audio(file):
    """Load audio from a file path or file-like object."""

    if hasattr(file, "seek"):
        file.seek(0)
        audio, sample_rate = sf.read(file, dtype="float32")
    else:
        path = Path(file)

        if not path.exists():
            raise FileNotFoundError(f"Audio not found: {path}")

        audio, sample_rate = sf.read(path, dtype="float32")

    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    if audio.ndim != 1 or len(audio) < 16:
        raise ValueError("Audio is empty or too short.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains invalid values.")

    return audio, sample_rate


def extract_features(audio, sample_rate):
    """
    Extract audio features for the experimental classifier.
    Frequency-band energies are normalized to total power.
    """

    audio = np.asarray(audio, dtype=np.float32)

    if sample_rate <= 0 or len(audio) < 16:
        raise ValueError("Invalid audio or sample rate.")

    rms = float(np.sqrt(np.mean(audio ** 2)))
    peak_amplitude = float(np.max(np.abs(audio)))

    frequencies, _, spectrum = stft(
        audio,
        fs=sample_rate,
        nperseg=min(1024, len(audio)),
        noverlap=min(512, min(1024, len(audio)) // 2)
    )

    power = np.abs(spectrum) ** 2
    total_power = float(np.sum(power))
    nyquist = sample_rate / 2

    def band_energy(low, high):
        if high <= low or total_power <= 0:
            return 0.0

        mask = (frequencies >= low) & (frequencies < high)

        return float(np.sum(power[mask]) / total_power)

    return {
        "rms": rms,
        "peak_amplitude": peak_amplitude,
        "duration_seconds": len(audio) / sample_rate,
        "sample_rate": int(sample_rate),
        "nyquist_frequency": float(nyquist),
        "low_band_energy": band_energy(0, min(5000, nyquist)),
        "mid_band_energy": band_energy(5000, min(20000, nyquist)),
        "ultrasonic_band_energy": band_energy(20000, min(100000, nyquist))
    }


def analyze_audio(file):
    """Load audio and return its extracted features."""

    audio, sample_rate = load_audio(file)

    return {
        "sample_rate": sample_rate,
        "duration": len(audio) / sample_rate,
        "features": extract_features(audio, sample_rate)
    }


def analyze_audio_quality(audio, sample_rate):
    """Check basic recording quality."""

    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    rms = float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0
    duration = len(audio) / sample_rate

    quality = []

    if rms < 0.001:
        quality.append("Recording is very quiet.")
    elif rms < 0.01:
        quality.append("Recording has a low audio level.")
    else:
        quality.append("Audio level looks acceptable.")

    if peak >= 0.99:
        quality.append("Warning: Possible audio clipping.")
    else:
        quality.append("No obvious clipping detected.")

    if duration < 5:
        quality.append("Recording is short.")
    else:
        quality.append("Recording duration is sufficient.")

    if sample_rate < 40000:
        quality.append(
            "Sample rate cannot capture frequencies above 20 kHz."
        )
    else:
        quality.append(
            "Sample rate supports frequencies above 20 kHz, "
            "subject to microphone capability."
        )

    return quality
