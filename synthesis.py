"""
Synthetic bird song generation module.
Generates realistic avian vocalizations for 4 call types.
"""

import numpy as np
from scipy import signal as scipy_signal


def _apply_envelope(t: np.ndarray, sr: int, fade_ms: float = 15) -> np.ndarray:
    """Apply fade-in/fade-out envelope to prevent clicks."""
    envelope = np.ones_like(t)
    fade_samples = max(1, int(fade_ms * 1e-3 * sr))
    
    if fade_samples < len(t):
        envelope[:fade_samples] = np.linspace(0, 1, fade_samples)
        envelope[-fade_samples:] = np.linspace(1, 0, fade_samples)
    
    return envelope


def gen_rattle(sr: int, dur: float, params: dict) -> np.ndarray:
    """
    Generate a rattle call - dense broadband pulses.
    Characterized by rapid amplitude modulation creating a rattling sound.
    """
    n_pulses = max(1, int(dur * params["rattle_rate"]))
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    output = np.zeros_like(t)
    pulse_len = int(0.008 * sr)
    
    for i in range(n_pulses):
        center = int((i + 0.5) * dur / n_pulses * sr)
        start = max(0, center - pulse_len // 2)
        end = min(len(output), center + pulse_len // 2)
        
        if end > start:
            seg_len = end - start
            freq = params["base_freq"] + np.random.randn() * 500
            noise = np.random.randn(seg_len) * 0.6
            tone = np.sin(2 * np.pi * freq * np.arange(seg_len) / sr) * 0.4
            output[start:end] += (noise + tone) * np.hanning(seg_len)
    
    return output * _apply_envelope(t, sr, 10) * 0.5


def gen_trill(sr: int, dur: float, params: dict) -> np.ndarray:
    """
    Generate a trill call - rapid frequency modulation.
    Characterized by sinusoidal FM creating a trilling effect.
    """
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    
    # Amplitude modulation for trill effect
    modulator = 0.5 * (1 + scipy_signal.sawtooth(2 * np.pi * params["trill_rate"] * t, 0.5))
    
    # Frequency modulation
    freq = params["f_low"] + (params["f_high"] - params["f_low"]) * modulator
    freq += np.random.randn(len(t)) * 30  # Add slight jitter
    
    phase = 2 * np.pi * np.cumsum(freq) / sr
    output = np.sin(phase) + 0.3 * np.sin(2 * phase)  # Add harmonic
    
    return output * _apply_envelope(t, sr, 15) * 0.4


def gen_whistle(sr: int, dur: float, params: dict) -> np.ndarray:
    """
    Generate a whistle call - smooth frequency sweep.
    Characterized by a clean tonal sweep from f_start to f_end.
    """
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    
    # Smooth frequency sweep with slight vibrato
    freq = np.linspace(params["f_start"], params["f_end"], len(t))
    freq += 30 * np.sin(2 * np.pi * 5 * t)  # Subtle vibrato
    
    phase = 2 * np.pi * np.cumsum(freq) / sr
    output = np.sin(phase) + 0.1 * np.sin(2 * phase)  # Add slight harmonic
    
    return output * _apply_envelope(t, sr, 20) * 0.5


def gen_complex(sr: int, dur: float, params: dict) -> np.ndarray:
    """
    Generate a complex song - combination of multiple elements.
    Sequences whistles, trills, and rattles in random order.
    """
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    output = np.zeros_like(t)
    
    n_elements = np.random.randint(3, 7)
    seg_len = len(t) // n_elements
    
    for i in range(n_elements):
        start = i * seg_len
        end = min((i + 1) * seg_len, len(t))
        seg_t = t[start:end]
        seg_samples = end - start
        
        # Randomly choose element type
        elem_type = np.random.choice(["whistle", "trill", "rattle"], p=[0.4, 0.35, 0.25])
        
        if elem_type == "whistle":
            f1 = params["f_start"] + np.random.randn() * 300
            f2 = params["f_end"] + np.random.randn() * 300
            freq = np.linspace(f1, f2, seg_samples)
            y = np.sin(2 * np.pi * np.cumsum(freq) / sr)
            
        elif elem_type == "trill":
            f_low = params["f_low"] + np.random.randn() * 200
            f_high = params["f_high"] + np.random.randn() * 200
            rate = params["trill_rate"] + np.random.randn() * 5
            mod = 0.5 * (1 + scipy_signal.sawtooth(2 * np.pi * rate * seg_t, 0.5))
            freq = f_low + (f_high - f_low) * mod
            y = np.sin(2 * np.pi * np.cumsum(freq) / sr)
            y += 0.2 * np.sin(4 * np.pi * np.cumsum(freq) / sr)
            
        else:  # rattle
            y = np.zeros(seg_samples)
            n_pulses = max(1, int(seg_samples / (sr * 0.01)))
            for j in range(n_pulses):
                center = int((j + 0.5) * seg_samples / n_pulses)
                a = max(0, center - int(0.005 * sr))
                b = min(seg_samples, center + int(0.01 * sr))
                if b > a:
                    y[a:b] = np.random.randn(b - a) * np.hanning(b - a) * 0.3
        
        # Apply segment envelope
        seg_env = np.ones(seg_samples)
        fade = min(int(0.005 * sr), seg_samples // 4)
        if fade > 0:
            seg_env[:fade] = np.linspace(0, 1, fade)
            seg_env[-fade:] = np.linspace(1, 0, fade)
        
        output[start:end] += y * seg_env
    
    return output * _apply_envelope(t, sr, 10) * 0.35


# Dictionary mapping call types to generator functions
CALL_GENERATORS = {
    "rattle": gen_rattle,
    "trill": gen_trill,
    "whistle": gen_whistle,
    "complex": gen_complex,
}


def generate_call(call_type: str, sr: int, duration: float, params: dict) -> np.ndarray:
    """
    Generate a synthetic bird call.
    
    Args:
        call_type: One of "rattle", "trill", "whistle", "complex"
        sr: Sample rate
        duration: Duration in seconds
        params: Species-specific acoustic parameters
        
    Returns:
        Audio samples as numpy array
    """
    generator = CALL_GENERATORS.get(call_type)
    if generator is None:
        raise ValueError(f"Unknown call type: {call_type}")
    return generator(sr, duration, params)


def add_variation(params: dict, variation: float = 0.15) -> dict:
    """
    Add random variation to acoustic parameters.
    
    Args:
        params: Base parameters dictionary
        variation: Amount of variation (0.0 to 1.0)
        
    Returns:
        Varied parameters dictionary
    """
    varied = {}
    for key, value in params.items():
        if isinstance(value, (int, float)):
            varied[key] = value * np.random.uniform(1 - variation, 1 + variation)
        else:
            varied[key] = value
    return varied