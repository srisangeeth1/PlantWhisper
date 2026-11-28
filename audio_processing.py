
"""
PlantWhisper - Audio Processing Engine
"""

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import stft


def load_audio(file_path):
    path = Path(file_path)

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
    audio = np.asarray(audio, dtype=np.float32)

    if sample_rate <= 0 or len(audio) < 16:
        raise ValueError("Invalid audio or sample rate.")

    rms = float(np.sqrt(np.mean(audio ** 2)))
    peak = float(np.max(np.abs(audio)))

    frequencies, _, spectrum = stft(
        audio,
        fs=sample_rate,
        nperseg=min(1024, len(audio)),
        noverlap=min(512, len(audio) // 2)
    )

    power = np.abs(spectrum) ** 2
    total_power = float(np.sum(power))
    nyquist = sample_rate / 2

    def band_energy(low, high):
        mask = (frequencies >= low) & (frequencies < high)
        energy = float(np.sum(power[mask]))
        return energy / total_power if total_power > 0 else 0.0

    return {
        "rms": rms,
        "peak_amplitude": peak,
        "duration_seconds": len(audio) / sample_rate,
        "sample_rate": int(sample_rate),
        "nyquist_frequency": float(nyquist),
        "low_band_energy": band_energy(0, min(5000, nyquist)),
        "mid_band_energy": band_energy(5000, min(20000, nyquist)),
        "ultrasonic_band_energy": band_energy(
            20000, min(100000, nyquist)
        )
    }


def analyze_audio(file_path):
    audio, sample_rate = load_audio(file_path)
    return extract_features(audio, sample_rate)




