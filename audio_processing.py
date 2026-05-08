"""
Audio feature extraction module.
Mel filterbank creation, MFCC computation, and spectral feature extraction.
"""

import numpy as np
from scipy.fftpack import dct
from config import N_FFT, HOP_LENGTH, N_MELS


def hz_to_mel(hz: float) -> float:
    """Convert frequency in Hz to Mel scale."""
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: float) -> float:
    """Convert Mel scale to frequency in Hz."""
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def create_mel_filterbank(n_fft: int, sr: int, n_mels: int = 40,
                          fmin: float = 500.0, fmax: float = None) -> np.ndarray:
    """
    Create a Mel-spaced filterbank matrix.
    
    Args:
        n_fft: FFT size
        sr: Sample rate
        n_mels: Number of Mel bands
        fmin: Minimum frequency (Hz)
        fmax: Maximum frequency (Hz), defaults to Nyquist
        
    Returns:
        Filterbank matrix of shape (n_mels, n_fft//2 + 1)
    """
    fmax = fmax if fmax is not None else sr / 2.0
    fmax = min(fmax, sr / 2.0)  # Ensure fmax doesn't exceed Nyquist
    
    # Convert frequency range to Mel scale
    mel_min = hz_to_mel(fmin)
    mel_max = hz_to_mel(fmax)
    mels = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = mel_to_hz(mels)
    
    # Convert to FFT bin indices
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)
    bins = np.clip(bins, 0, n_fft // 2)  # FIX: Ensure bins are valid
    
    n_freqs = n_fft // 2 + 1
    filterbank = np.zeros((n_mels, n_freqs))
    
    for i in range(n_mels):
        left = bins[i]
        center = bins[i + 1]
        right = bins[i + 2]
        
        # Rising slope
        if center > left:
            for j in range(left, center + 1):
                if j < n_freqs:
                    filterbank[i, j] = (j - left) / max(center - left, 1)
        
        # Falling slope
        if right > center:
            for j in range(center, right + 1):
                if j < n_freqs:
                    filterbank[i, j] = (right - j) / max(right - center, 1)
    
    return filterbank


def compute_frame_features(frame: np.ndarray, n_fft: int, sr: int,
                          mel_fb: np.ndarray, prev_mag: np.ndarray = None) -> tuple:
    """
    Compute spectral features for a single frame.
    
    Returns:
        Tuple of (feature_vector, magnitude_spectrum)
    """
    # Apply Hanning window
    window = np.hanning(len(frame))
    windowed = frame * window
    
    # Compute magnitude spectrum
    mag = np.abs(np.fft.rfft(windowed, n=n_fft))
    pwr = mag ** 2
    
    # Frequency bins
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    
    # Spectral features
    total_energy = np.sum(mag) + 1e-10
    
    # Spectral centroid
    centroid = np.sum(mag * freqs) / total_energy
    
    # Spectral spread
    spread = np.sqrt(np.sum(mag * (freqs - centroid) ** 2) / total_energy)
    
    # Spectral flux
    if prev_mag is not None and len(prev_mag) == len(mag):
        flux = np.sqrt(np.sum((mag - prev_mag) ** 2))
    else:
        flux = 0.0
    
    # Spectral rolloff (85%)
    cumulative = np.cumsum(pwr)
    rolloff_idx = np.searchsorted(cumulative, 0.85 * cumulative[-1])
    rolloff_idx = min(rolloff_idx, len(freqs) - 1)
    rolloff = freqs[rolloff_idx]
    
    # Spectral flatness (geometric mean / arithmetic mean)
    log_pwr = np.log(pwr + 1e-10)
    geometric_mean = np.exp(np.mean(log_pwr))
    arithmetic_mean = np.mean(pwr) + 1e-10
    flatness = geometric_mean / arithmetic_mean
    
    # Mel spectrogram and MFCCs
    mel_spec = np.log(np.dot(pwr, mel_fb.T) + 1e-10)
    mfccs = dct(mel_spec, type=2, axis=0, norm="ortho")[:13].flatten()
    
    # Combine features: 5 spectral + 13 MFCCs = 18 total
    features = np.concatenate([[centroid, spread, flux, rolloff, flatness], mfccs])
    
    return features, mag


def extract_features(audio: np.ndarray, sr: int, n_mels: int = 40) -> np.ndarray:
    """
    Extract frame-wise features from audio signal.
    
    Args:
        audio: Audio samples (1D array)
        sr: Sample rate
        n_mels: Number of Mel bands
        
    Returns:
        Feature matrix of shape (n_frames, n_features)
    """
    n_fft = N_FFT
    hop = HOP_LENGTH
    
    mel_fb = create_mel_filterbank(n_fft, sr, n_mels, 500, sr / 2)
    
    features = []
    prev_mag = None
    
    for i in range(0, len(audio) - n_fft + 1, hop):
        frame = audio[i:i + n_fft]
        
        # Pad if necessary
        if len(frame) < n_fft:
            frame = np.pad(frame, (0, n_fft - len(frame)))
        
        feat, prev_mag = compute_frame_features(frame, n_fft, sr, mel_fb, prev_mag)
        features.append(feat)
    
    return np.array(features) if features else np.array([]).reshape(0, 18)


def resample_features(features: np.ndarray, target_frames: int = 15) -> np.ndarray:
    """
    Resample feature matrix to a fixed number of frames.
    
    Args:
        features: Feature matrix of shape (n_frames, n_features)
        target_frames: Desired number of output frames
        
    Returns:
        Resampled feature matrix
    """
    if len(features) == 0:
        return features
    if len(features) <= target_frames:
        return features
    
    indices = np.linspace(0, len(features) - 1, target_frames, dtype=int)
    return features[indices]