"""
Audio and feature analysis visualization canvases.
Spectrogram, waveform, and feature distribution plots.
"""

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from scipy import signal as scipy_signal
from config import (BG, GRID_C, LABEL_C, SUBTITLE_C, TEXT_C, DIM_C,
                    CALL_TYPES, CALL_COLORS, CALL_LABELS)


class AudioCanvas(FigureCanvas):
    """
    Combined spectrogram and waveform display.
    """
    
    def __init__(self):
        self.fig = Figure(figsize=(10, 2.5), facecolor=BG)
        super().__init__(self.fig)
        
        self.ax_spectrogram = self.fig.add_subplot(121, facecolor=BG)
        self.ax_waveform = self.fig.add_subplot(122, facecolor=BG)
    
    def update_plot(self, audio: np.ndarray, sr: int, title: str = "") -> None:
        """
        Update spectrogram and waveform displays.
        
        Args:
            audio: Audio samples
            sr: Sample rate
            title: Title for the plots
        """
        # Clear axes
        self.ax_spectrogram.cla()
        self.ax_waveform.cla()
        
        if audio is None or len(audio) == 0:
            self._draw_empty(self.ax_spectrogram, "Spectrogram")
            self._draw_empty(self.ax_waveform, "Waveform")
            self.draw()
            return
        
        # Spectrogram
        nperseg = max(32, min(256, len(audio) // 4))
        freqs, times, Sxx = scipy_signal.spectrogram(
            audio, sr, nperseg=nperseg,
            noverlap=nperseg * 3 // 4, window="hann"
        )
        
        self.ax_spectrogram.pcolormesh(
            times * 1000, freqs, 10 * np.log10(Sxx + 1e-10),
            shading="gouraud", cmap="inferno", vmin=-60, vmax=0
        )
        self.ax_spectrogram.set_ylabel("Hz", color=LABEL_C, fontsize=7)
        self.ax_spectrogram.set_xlabel("ms", color=LABEL_C, fontsize=7)
        self.ax_spectrogram.set_title(
            f"Spectrogram — {title}", color=SUBTITLE_C, fontsize=9, pad=3
        )
        self.ax_spectrogram.tick_params(colors="#444460", labelsize=6)
        self.ax_spectrogram.set_ylim(0, min(sr / 2, 8000))
        
        # Waveform with envelope
        time_axis = np.linspace(0, len(audio) / sr, len(audio))
        self.ax_waveform.plot(
            time_axis * 1000, audio, color="#00ccff", lw=0.4, alpha=0.8
        )
        
        # Compute and plot envelope using Hilbert transform
        try:
            envelope = np.abs(scipy_signal.hilbert(audio))
            self.ax_waveform.plot(
                time_axis * 1000, envelope, color="#ff3366", lw=0.8, alpha=0.6
            )
            self.ax_waveform.fill_between(
                time_axis * 1000, -envelope, envelope,
                color="#ff3366", alpha=0.08
            )
        except Exception:
            pass  # Hilbert transform can fail for very short signals
        
        self.ax_waveform.set_ylabel("Amp", color=LABEL_C, fontsize=7)
        self.ax_waveform.set_xlabel("ms", color=LABEL_C, fontsize=7)
        self.ax_waveform.set_title(
            f"Waveform — {title}", color=SUBTITLE_C, fontsize=9, pad=3
        )
        self.ax_waveform.tick_params(colors="#444460", labelsize=6)
        
        self.fig.tight_layout(pad=0.4)
        self.draw()
    
    def _draw_empty(self, ax, title: str) -> None:
        """Draw empty state placeholder."""
        ax.text(
            0.5, 0.5, "No data",
            transform=ax.transAxes, ha="center", va="center",
            color=DIM_C, fontsize=10
        )
        ax.set_title(title, color=SUBTITLE_C, fontsize=9)


class FeatureCanvas(FigureCanvas):
    """
    Feature distribution comparison across call types.
    """
    
    def __init__(self):
        self.fig = Figure(figsize=(10, 2.5), facecolor=BG)
        super().__init__(self.fig)
        self.ax = self.fig.add_subplot(111, facecolor=BG)
    
    def update_plot(self, features: np.ndarray, ct_ids: np.ndarray) -> None:
        """
        Update feature distribution plot.
        
        Args:
            features: Feature matrix
            ct_ids: Call type IDs
        """
        self.ax.cla()
        
        if features is None or len(features) == 0:
            self.draw()
            return
        
        # Select first 8 features for display
        feature_names = [
            "Centroid", "Spread", "Flux", "Rolloff", "Flatness",
            "MFCC-1", "MFCC-2", "MFCC-3"
        ]
        n_features = min(len(feature_names), features.shape[1])
        
        # Normalize for comparison
        max_vals = np.max(np.abs(features[:, :n_features]), axis=0) + 1e-10
        
        # Plot bars for each call type
        for ct_idx in range(4):
            mask = ct_ids == ct_idx
            if not np.any(mask):
                continue
            
            means = np.mean(features[mask, :n_features], axis=0) / max_vals
            stds = np.std(features[mask, :n_features], axis=0) / max_vals
            
            x_positions = np.arange(n_features) + ct_idx * 0.2
            
            self.ax.bar(
                x_positions, means, 0.18,
                color=CALL_COLORS[CALL_TYPES[ct_idx]],
                alpha=0.8,
                label=CALL_LABELS[CALL_TYPES[ct_idx]]
            )
            self.ax.errorbar(
                x_positions, means, yerr=stds, fmt="none",
                ecolor=CALL_COLORS[CALL_TYPES[ct_idx]],
                alpha=0.4, capsize=2
            )
        
        # Configure axes
        self.ax.set_xticks(np.arange(n_features) + 0.3)
        self.ax.set_xticklabels(
            feature_names[:n_features], rotation=45, ha="right",
            color=LABEL_C, fontsize=6
        )
        self.ax.tick_params(colors="#444460", labelsize=6)
        self.ax.set_title(
            "Normalised Feature Means ± σ", color=SUBTITLE_C, fontsize=9, pad=3
        )
        self.ax.legend(
            fontsize=6, loc="upper right",
            facecolor="#12121e", edgecolor=GRID_C, labelcolor=TEXT_C
        )
        
        self.fig.tight_layout(pad=0.3)
        self.draw()