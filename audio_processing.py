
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


import numpy as np
import soundfile as sf
from scipy.signal import stft


def load_audio(file):
    """
    Load an audio file or file-like object.
    Convert stereo audio into mono.
    """
    if hasattr(file, "seek"):
        file.seek(0)

    audio, sample_rate = sf.read(file)

    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    audio = np.asarray(audio, dtype=np.float32)

    if len(audio) == 0:
        raise ValueError("The audio file is empty.")

    return audio, sample_rate


def extract_features(audio, sample_rate):
    """
    Extract experimental audio features.
    These features are not a validated plant-stress diagnosis.
    """
    audio = np.asarray(audio, dtype=np.float32)

    if len(audio) == 0:
        raise ValueError("No audio samples found.")

    if sample_rate <= 0:
        raise ValueError("Invalid sample rate.")

    rms = float(np.sqrt(np.mean(audio ** 2)))
    peak_amplitude = float(np.max(np.abs(audio)))

    frequencies, times, spectrum = stft(
        audio,
        fs=sample_rate,
        nperseg=min(1024, len(audio)),
        noverlap=None
    )

    power = np.abs(spectrum) ** 2

    def band_energy(low, high):
        mask = (frequencies >= low) & (frequencies < high)

        if not np.any(mask):
            return 0.0

        return float(np.mean(power[mask]))

    features = {
        "rms": rms,
        "peak_amplitude": peak_amplitude,
        "low_band_energy": band_energy(0, 1000),
        "mid_band_energy": band_energy(1000, 8000),
        "ultrasonic_band_energy": band_energy(20000, 80000)
    }

    return features


def analyze_audio(file):
    """
    Load an audio file and extract its features.
    """
    audio, sample_rate = load_audio(file)
    features = extract_features(audio, sample_rate)

    return {
        "sample_rate": sample_rate,
        "duration": len(audio) / sample_rate,
        "features": features
    }
def analyze_audio_quality(audio, sample_rate):
    import numpy as np

    peak = float(np.max(np.abs(audio))) if len(audio) else 0
    rms = float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0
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

    nyquist = sample_rate / 2

    if nyquist < 20000:
        quality.append("Sample rate cannot represent the full frequency range above 20 kHz.")
    else:
        quality.append("Sample rate can represent frequencies above 20 kHz, subject to microphone capability.")

    return quality

