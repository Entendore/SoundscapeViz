"""
Visualization canvases for Acoustic Manifold Explorer.
3D manifold, spectrograms, features, and statistical plots.
"""

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from mpl_toolkits.mplot3d import proj3d
from scipy import signal as scipy_signal
from PySide6.QtCore import Signal
from config import (BG, GRID_C, LABEL_C, SUBTITLE_C, TEXT_C, DIM_C, EDGE_C, ACCENT,
                    CALL_TYPES, CALL_COLORS, CALL_LABELS)

try:
    from logging_config import get_logger
    logger = get_logger("Canvases")
except ImportError:
    import logging
    logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# 3D Manifold Canvas
# ═══════════════════════════════════════════════════════════════
class ManifoldCanvas(FigureCanvas):
    """Interactive 3D manifold visualization with glow effects and click selection."""
    
    point_selected = Signal(int)
    
    def __init__(self):
        self.fig = Figure(facecolor=BG)
        super().__init__(self.fig)
        self.ax = self.fig.add_subplot(111, projection="3d", facecolor=BG)
        
        self._elev = 25
        self._azim = 45
        self._first_render = True
        self.coords = None
        self.ct_ids = None
        self.sp_ids = None
        self.paths = None
        self.pipeline = None
        self.highlight_idx = -1
        
        self._setup_axes()
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
    
    def _setup_axes(self) -> None:
        ax = self.ax
        for label, setter in [("UMAP-1", ax.set_xlabel), ("UMAP-2", ax.set_ylabel), ("UMAP-3", ax.set_zlabel)]:
            setter(label, color=LABEL_C, fontsize=8, labelpad=-2)
        ax.tick_params(colors="#444460", labelsize=6)
        for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
            pane.fill = False
            pane.set_edgecolor(EDGE_C)
        ax.grid(True, alpha=0.08, color=GRID_C)
    
    def _on_click(self, event) -> None:
        if event.inaxes != self.ax or self.coords is None or len(self.coords) == 0:
            return
        try:
            M = self.ax.get_proj()
            xs, ys, _ = proj3d.proj_transform(self.coords[:, 0], self.coords[:, 1], self.coords[:, 2], M)
            if event.xdata is not None and event.ydata is not None:
                dists = (event.xdata - xs) ** 2 + (event.ydata - ys) ** 2
                self.point_selected.emit(int(np.argmin(dists)))
        except Exception:
            pass
    
    def update_plot(self, coords: np.ndarray, ct_ids: np.ndarray, sp_ids: np.ndarray,
                    paths: list = None, show_paths: bool = True, hl_sp=None, hl_ct=None,
                    time_frac: float = None, show_clusters: bool = False,
                    cluster_labels: np.ndarray = None, highlight_idx: int = -1) -> None:
        self._elev, self._azim = self.ax.elev, self.ax.azim
        self.ax.cla()
        self._setup_axes()
        
        self.coords, self.ct_ids, self.sp_ids = coords, ct_ids, sp_ids
        self.paths, self.highlight_idx = paths, highlight_idx
        
        if coords is None or len(coords) == 0:
            self.draw()
            return
        
        mask = np.ones(len(coords), dtype=bool)
        if hl_sp is not None:
            mask &= np.isin(sp_ids, hl_sp) if isinstance(hl_sp, list) else (sp_ids == hl_sp)
        if hl_ct is not None:
            mask &= np.isin(ct_ids, hl_ct) if isinstance(hl_ct, list) else (ct_ids == hl_ct)
        if time_frac is not None and self.pipeline is not None:
            mask &= self.pipeline.temporal_order <= time_frac
        
        filtered_coords, filtered_ct = coords[mask], ct_ids[mask]
        
        if show_paths and paths:
            self._draw_temporal_paths(paths, sp_ids, ct_ids, coords, hl_sp, hl_ct, time_frac)
        
        edge_colors, edge_width = self._get_cluster_styles(mask, show_clusters, cluster_labels)
        self._draw_scatter_points(filtered_coords, filtered_ct, show_clusters, cluster_labels, mask, edge_colors, edge_width)
        
        if 0 <= highlight_idx < len(coords):
            self._draw_highlight(coords[highlight_idx], ct_ids[highlight_idx])
        
        self._set_axis_limits(filtered_coords)
        
        if self._first_render:
            self.ax.view_init(25, 45)
            self._first_render = False
        else:
            self.ax.view_init(self._elev, self._azim)
        
        title = "Acoustic Manifold"
        if time_frac is not None:
            title += f"  [t = {time_frac:.0%}]"
        if show_clusters:
            title += "  [+clusters]"
        self.ax.set_title(title, color=SUBTITLE_C, fontsize=11, pad=5)
        self.fig.tight_layout(pad=0.5)
        self.draw()
    
    def _draw_temporal_paths(self, paths, sp_ids, ct_ids, coords, hl_sp, hl_ct, time_frac) -> None:
        for path in paths:
            if len(path) < 2:
                continue
            path_sp, path_ct = sp_ids[path[0]], ct_ids[path[0]]
            if hl_sp is not None and path_sp not in (hl_sp if isinstance(hl_sp, list) else [hl_sp]):
                continue
            if hl_ct is not None and path_ct not in (hl_ct if isinstance(hl_ct, list) else [hl_ct]):
                continue
            
            path_coords = coords[path]
            color = CALL_COLORS[CALL_TYPES[path_ct]]
            
            if time_frac is not None and self.pipeline is not None:
                time_mask = self.pipeline.temporal_order[path] <= time_frac
                if not np.any(time_mask):
                    continue
                filtered_coords = path_coords[time_mask]
                gaps = np.where(np.diff(self.pipeline.temporal_order[path][time_mask]) > 0.01)[0]
                segments = []
                if len(gaps) > 0:
                    segments.append(filtered_coords[:gaps[0] + 1])
                    for i in range(1, len(gaps)):
                        segments.append(filtered_coords[gaps[i-1] + 1:gaps[i] + 1])
                    segments.append(filtered_coords[gaps[-1] + 1:])
                else:
                    segments.append(filtered_coords)
                for seg in segments:
                    if len(seg) >= 2:
                        self.ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=color, alpha=0.15, lw=0.8)
            else:
                self.ax.plot(path_coords[:, 0], path_coords[:, 1], path_coords[:, 2], color=color, alpha=0.15, lw=0.8)
    
    def _get_cluster_styles(self, mask, show_clusters, cluster_labels):
        if show_clusters and cluster_labels is not None:
            cmap = matplotlib.colormaps["tab20"]
            cl_masked = cluster_labels[mask]
            return [cmap(c % 20) if c >= 0 else (0.3, 0.3, 0.3, 0.3) for c in cl_masked], 1.2
        return "none", 0
    
    def _draw_scatter_points(self, filtered_coords, filtered_ct, show_clusters, cluster_labels, mask, edge_colors, edge_width):
        for ct_idx in range(4):
            ct_mask = filtered_ct == ct_idx
            if not np.any(ct_mask):
                continue
            points = filtered_coords[ct_mask]
            color = CALL_COLORS[CALL_TYPES[ct_idx]]
            
            self.ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=color, s=50, alpha=0.10, edgecolors="none", depthshade=True)
            
            if show_clusters and cluster_labels is not None:
                pt_indices = np.where(ct_mask)[0]
                pt_edge_colors = [edge_colors[i] for i in pt_indices]
            else:
                pt_edge_colors = "none"
            
            sizes = np.random.uniform(8, 18, len(points))
            self.ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=color, s=sizes, alpha=0.85, edgecolors=pt_edge_colors, linewidths=edge_width, depthshade=True)
    
    def _draw_highlight(self, point, ct_id):
        color = CALL_COLORS[CALL_TYPES[ct_id]]
        self.ax.scatter([point[0]], [point[1]], [point[2]], c="white", s=120, marker="*", edgecolors="white", linewidths=0.5, zorder=100, alpha=0.95)
        self.ax.scatter([point[0]], [point[1]], [point[2]], c=color, s=250, alpha=0.25, edgecolors="none", zorder=99)
    
    def _set_axis_limits(self, coords):
        if len(coords) == 0:
            return
        for i, setter in enumerate([self.ax.set_xlim, self.ax.set_ylim, self.ax.set_zlim]):
            values = coords[:, i]
            margin = max(0.5, (values.max() - values.min()) * 0.12)
            setter(values.min() - margin, values.max() + margin)


# ═══════════════════════════════════════════════════════════════
# Audio Canvas (Spectrogram + Waveform + Level Meter)
# ═══════════════════════════════════════════════════════════════
class AudioCanvas(FigureCanvas):
    """Combined spectrogram and waveform display with playback cursor and level meter."""
    
    seek_requested = Signal(float)
    
    def __init__(self):
        self.fig = Figure(figsize=(10, 2.5), facecolor=BG)
        super().__init__(self.fig)
        
        self.ax_spectrogram = self.fig.add_axes([0.05, 0.15, 0.40, 0.75], facecolor=BG)
        self.ax_waveform = self.fig.add_axes([0.55, 0.15, 0.35, 0.75], facecolor=BG)
        self.ax_level = self.fig.add_axes([0.92, 0.15, 0.03, 0.75], facecolor="#12121e")
        
        self._playback_position = -1.0
        self._is_playing = False
        self._cursor_lines = {}
        self._level_bars = {}
        self._rms_level = 0.0
        self._peak_hold = 0.0
        
        self._current_audio = None
        self._current_sr = None
        self._spec_times = None
        self._wave_times = None
        
        self._comparison_audio = None
        self._comparison_sr = None
        self._comparison_title = ""
        self._comparison_mode = False
        
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
    
    def _on_click(self, event) -> None:
        if event.inaxes == self.ax_waveform and self._wave_times is not None and event.xdata is not None:
            max_time_ms = self._wave_times[-1] * 1000
            if max_time_ms > 0:
                self.seek_requested.emit(max(0.0, min(1.0, event.xdata / max_time_ms)))
    
    def update_playback_position(self, position: float) -> None:
        self._playback_position = position
        self._draw_cursor()
        self.draw_idle()
    
    def update_level(self, rms: float, peak: float) -> None:
        self._rms_level = rms
        self._peak_hold = max(peak, self._peak_hold * 0.95)
        self._draw_level_meter()
        self.draw_idle()
    
    def set_comparison(self, audio: np.ndarray, sr: int, title: str) -> None:
        self._comparison_audio, self._comparison_sr, self._comparison_title = audio, sr, title
        self._comparison_mode = True
    
    def clear_comparison(self) -> None:
        self._comparison_audio = self._comparison_sr = self._comparison_title = None
        self._comparison_mode = False
    
    def update_plot(self, audio: np.ndarray, sr: int, title: str = "") -> None:
        for ax in [self.ax_spectrogram, self.ax_waveform, self.ax_level]:
            ax.cla()
        self._cursor_lines.clear()
        self._level_bars.clear()
        
        self._current_audio, self._current_sr = audio, sr
        
        if audio is None or len(audio) == 0:
            self._draw_empty(self.ax_spectrogram, "Spectrogram")
            self._draw_empty(self.ax_waveform, "Waveform")
            self._setup_level_meter()
            self.draw()
            return
        
        nperseg = max(32, min(256, len(audio) // 4))
        freqs, times, Sxx = scipy_signal.spectrogram(audio, sr, nperseg=nperseg, noverlap=nperseg * 3 // 4, window="hann")
        self._spec_times = times
        
        self.ax_spectrogram.pcolormesh(times * 1000, freqs, 10 * np.log10(Sxx + 1e-10), shading="gouraud", cmap="inferno", vmin=-60, vmax=0)
        self.ax_spectrogram.set_ylabel("Hz", color=LABEL_C, fontsize=7)
        self.ax_spectrogram.set_xlabel("ms", color=LABEL_C, fontsize=7)
        comp_suffix = f" vs {self._comparison_title}" if self._comparison_mode else ""
        self.ax_spectrogram.set_title(f"Spectrogram — {title}{comp_suffix}", color=SUBTITLE_C, fontsize=9, pad=3)
        self.ax_spectrogram.tick_params(colors="#444460", labelsize=6)
        self.ax_spectrogram.set_ylim(0, min(sr / 2, 8000))
        
        time_axis = np.linspace(0, len(audio) / sr, len(audio))
        self._wave_times = time_axis
        
        if self._comparison_mode and self._comparison_audio is not None:
            comp_time = np.linspace(0, len(self._comparison_audio) / self._comparison_sr, len(self._comparison_audio))
            self.ax_waveform.plot(comp_time * 1000, self._comparison_audio, color="#6666aa", lw=0.3, alpha=0.4, label=self._comparison_title)
        
        self.ax_waveform.plot(time_axis * 1000, audio, color="#00ccff", lw=0.4, alpha=0.8, label=title if self._comparison_mode else None)
        
        try:
            envelope = np.abs(scipy_signal.hilbert(audio))
            self.ax_waveform.plot(time_axis * 1000, envelope, color="#ff3366", lw=0.8, alpha=0.6)
            self.ax_waveform.fill_between(time_axis * 1000, -envelope, envelope, color="#ff3366", alpha=0.08)
        except Exception:
            pass
        
        self.ax_waveform.set_ylabel("Amp", color=LABEL_C, fontsize=7)
        self.ax_waveform.set_xlabel("ms (click to scrub)", color=LABEL_C, fontsize=7)
        self.ax_waveform.set_title(f"Waveform — {title}", color=SUBTITLE_C, fontsize=9, pad=3)
        self.ax_waveform.tick_params(colors="#444460", labelsize=6)
        
        if self._comparison_mode:
            self.ax_waveform.legend(fontsize=6, loc="upper right", facecolor="#12121e", edgecolor=GRID_C, labelcolor=TEXT_C)
        
        self._setup_level_meter()
        self._draw_cursor()
        self.draw()
    
    def _setup_level_meter(self) -> None:
        ax = self.ax_level
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("Level", color=LABEL_C, fontsize=6, pad=2)
        
        colors = ["#00ff00"] * 4 + ["#ffff00"] * 2 + ["#ff8800"] * 2 + ["#ff0000"] * 2
        for i, color in enumerate(colors):
            y0, y1 = i / len(colors), (i + 1) / len(colors)
            ax.add_patch(Rectangle((0, y0), 1, y1 - 0.01, facecolor=color, alpha=0.15, edgecolor=None))
    
    def _draw_level_meter(self) -> None:
        for bar in self._level_bars.values():
            try:
                bar.remove()
            except Exception:
                pass
        self._level_bars.clear()
        
        rms_height = min(1.0, self._rms_level * 3)
        peak_height = min(1.0, self._peak_hold * 3)
        rms_color = "#00ff00" if rms_height < 0.6 else "#ffff00" if rms_height < 0.8 else "#ff4400"
        
        self._level_bars['rms'] = self.ax_level.axhspan(0, rms_height, color=rms_color, alpha=0.8)
        self._level_bars['peak'] = self.ax_level.axhline(peak_height, color="white", lw=2, alpha=0.9)
    
    def _draw_cursor(self) -> None:
        for line in self._cursor_lines.values():
            try:
                line.remove()
            except Exception:
                pass
        self._cursor_lines.clear()
        
        if self._playback_position < 0 or self._current_audio is None:
            return
        
        pos_frac = self._playback_position
        
        if self._spec_times is not None:
            cursor_ms = pos_frac * self._spec_times[-1] * 1000
            self._cursor_lines['spec_line'] = self.ax_spectrogram.axvline(cursor_ms, color="#ffaa00", lw=1.5, alpha=0.9)
            self._cursor_lines['spec_region'] = self.ax_spectrogram.axvspan(0, cursor_ms, alpha=0.1, color="#ffaa00")
        
        if self._wave_times is not None:
            cursor_ms = pos_frac * self._wave_times[-1] * 1000
            self._cursor_lines['wave_line'] = self.ax_waveform.axvline(cursor_ms, color="#ffaa00", lw=1.5, alpha=0.9)
            self._cursor_lines['wave_region'] = self.ax_waveform.axvspan(0, cursor_ms, alpha=0.1, color="#ffaa00")
    
    def _draw_empty(self, ax, title: str):
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center", color=DIM_C, fontsize=10)
        ax.set_title(title, color=SUBTITLE_C, fontsize=9)


# ═══════════════════════════════════════════════════════════════
# Feature Canvas (Bar Chart + Radar)
# ═══════════════════════════════════════════════════════════════
class FeatureCanvas(FigureCanvas):
    """Feature distribution with highlight and radar chart."""
    
    def __init__(self):
        self.fig = Figure(figsize=(10, 2.5), facecolor=BG)
        super().__init__(self.fig)
        self.ax_bar = self.fig.add_axes([0.05, 0.15, 0.42, 0.75], facecolor=BG)
        self.ax_radar = self.fig.add_axes([0.52, 0.15, 0.45, 0.75], facecolor=BG, polar=True)
        self._highlight_ct = -1
        self._last_features = None
        self._last_ct_ids = None
    
    def set_highlight(self, ct_idx: int) -> None:
        self._highlight_ct = ct_idx
        if self._last_features is not None:
            self.update_plot(self._last_features, self._last_ct_ids)
    
    def update_plot(self, features: np.ndarray, ct_ids: np.ndarray) -> None:
        self._last_features, self._last_ct_ids = features, ct_ids
        self.ax_bar.cla()
        self.ax_radar.cla()
        
        if features is None or len(features) == 0:
            self.draw()
            return
        
        feature_names = ["Centroid", "Spread", "Flux", "Rolloff", "Flatness", "MFCC-1", "MFCC-2", "MFCC-3"]
        n_features = min(len(feature_names), features.shape[1])
        max_vals = np.max(np.abs(features[:, :n_features]), axis=0) + 1e-10
        means_by_type = {}
        
        for ct_idx in range(4):
            mask = ct_ids == ct_idx
            if not np.any(mask):
                means_by_type[ct_idx] = np.zeros(n_features)
                continue
            
            means = np.mean(features[mask, :n_features], axis=0) / max_vals
            stds = np.std(features[mask, :n_features], axis=0) / max_vals
            means_by_type[ct_idx] = means
            
            x_positions = np.arange(n_features) + ct_idx * 0.2
            is_highlighted = (self._highlight_ct == ct_idx) or (self._highlight_ct < 0)
            alpha = 0.9 if is_highlighted else 0.2
            edge_color = "white" if (self._highlight_ct == ct_idx) else "none"
            edge_width = 1.5 if (self._highlight_ct == ct_idx) else 0
            
            self.ax_bar.bar(x_positions, means, 0.18, color=CALL_COLORS[CALL_TYPES[ct_idx]], alpha=alpha, label=CALL_LABELS[CALL_TYPES[ct_idx]], edgecolor=edge_color, linewidth=edge_width)
            if is_highlighted:
                self.ax_bar.errorbar(x_positions, means, yerr=stds, fmt="none", ecolor=CALL_COLORS[CALL_TYPES[ct_idx]], alpha=0.4, capsize=2)
        
        self.ax_bar.set_xticks(np.arange(n_features) + 0.3)
        self.ax_bar.set_xticklabels(feature_names[:n_features], rotation=45, ha="right", color=LABEL_C, fontsize=6)
        self.ax_bar.tick_params(colors="#444460", labelsize=6)
        self.ax_bar.set_title("Feature Means ± σ", color=SUBTITLE_C, fontsize=9, pad=3)
        self.ax_bar.legend(fontsize=6, loc="upper right", facecolor="#12121e", edgecolor=GRID_C, labelcolor=TEXT_C)
        
        angles = np.linspace(0, 2 * np.pi, n_features, endpoint=False).tolist() + [0]
        for ct_idx in range(4):
            values = means_by_type.get(ct_idx, np.zeros(n_features)).tolist() + [means_by_type.get(ct_idx, np.zeros(n_features))[0]]
            is_highlighted = (self._highlight_ct == ct_idx) or (self._highlight_ct < 0)
            alpha = 0.3 if is_highlighted else 0.05
            self.ax_radar.plot(angles, values, color=CALL_COLORS[CALL_TYPES[ct_idx]], alpha=alpha, lw=2 if is_highlighted else 0.5)
            self.ax_radar.fill(angles, values, color=CALL_COLORS[CALL_TYPES[ct_idx]], alpha=alpha * 0.3)
        
        self.ax_radar.set_xticks(angles[:-1])
        self.ax_radar.set_xticklabels(feature_names[:n_features], color=LABEL_C, fontsize=6)
        self.ax_radar.set_yticklabels([])
        self.ax_radar.set_title("Feature Radar", color=SUBTITLE_C, fontsize=9, pad=15)
        self.ax_radar.spines['polar'].set_color(GRID_C)
        self.ax_radar.grid(color=GRID_C, alpha=0.3)
        self.draw()


# ═══════════════════════════════════════════════════════════════
# 2D View Canvas
# ═══════════════════════════════════════════════════════════════
class View2DCanvas(FigureCanvas):
    """Three 2D projection views (XY, XZ, YZ) with hover tooltips."""
    
    point_selected = Signal(int)
    
    def __init__(self):
        self.fig = Figure(figsize=(10, 3), facecolor=BG)
        super().__init__(self.fig)
        self.axes = [self.fig.add_subplot(1, 3, i + 1, facecolor=BG) for i in range(3)]
        self.axis_titles = [("UMAP-1", "UMAP-2"), ("UMAP-1", "UMAP-3"), ("UMAP-2", "UMAP-3")]
        self.axis_dim_pairs = [(0, 1), (0, 2), (1, 2)]
        self.coords = None
        self.ct_ids = None
        self._annotation = None
        
        for i, ax in enumerate(self.axes):
            ax.tick_params(colors="#444460", labelsize=5)
            self.fig.canvas.mpl_connect("button_press_event", lambda e, a=ax, idx=i: self._on_click(e, a, idx))
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_hover)
    
    def _on_click(self, event, ax, axis_idx) -> None:
        if event.inaxes != ax or self.coords is None:
            return
        d0, d1 = self.axis_dim_pairs[axis_idx]
        distances = (self.coords[:, d0] - event.xdata) ** 2 + (self.coords[:, d1] - event.ydata) ** 2
        self.point_selected.emit(int(np.argmin(distances)))
    
    def _on_hover(self, event) -> None:
        if self._annotation:
            try:
                self._annotation.remove()
            except Exception:
                pass
            self._annotation = None
        
        for i, ax in enumerate(self.axes):
            if event.inaxes == ax and self.coords is not None:
                d0, d1 = self.axis_dim_pairs[i]
                distances = (self.coords[:, d0] - event.xdata) ** 2 + (self.coords[:, d1] - event.ydata) ** 2
                nearest = int(np.argmin(distances))
                if self.ct_ids is not None and nearest < len(self.ct_ids):
                    self._annotation = ax.annotate(CALL_LABELS[CALL_TYPES[self.ct_ids[nearest]]], (event.xdata, event.ydata), textcoords="offset points", xytext=(8, 8), fontsize=6, color="white", bbox=dict(boxstyle="round,pad=0.2", fc="#1a1a2e", ec=EDGE_C, alpha=0.9))
                self.draw_idle()
                return
        if self._annotation:
            self.draw_idle()
    
    def update_plot(self, coords: np.ndarray, ct_ids: np.ndarray, sp_ids: np.ndarray, hl_sp=None, hl_ct=None, highlight_idx: int = -1) -> None:
        self.coords, self.ct_ids = coords, ct_ids
        
        mask = np.ones(len(coords), dtype=bool) if coords is not None else None
        if mask is not None:
            if hl_sp is not None:
                mask &= np.isin(sp_ids, hl_sp) if isinstance(hl_sp, list) else (sp_ids == hl_sp)
            if hl_ct is not None:
                mask &= np.isin(ct_ids, hl_ct) if isinstance(hl_ct, list) else (ct_ids == hl_ct)
        
        for i, ax in enumerate(self.axes):
            ax.cla()
            ax.tick_params(colors="#444460", labelsize=5)
            title_x, title_y = self.axis_titles[i]
            ax.set_title(f"{title_x} vs {title_y}", color=SUBTITLE_C, fontsize=8)
            ax.set_xlabel(title_x, color=LABEL_C, fontsize=6)
            ax.set_ylabel(title_y, color=LABEL_C, fontsize=6)
            ax.grid(True, alpha=0.06, color=GRID_C)
            
            if coords is None or mask is None:
                continue
            
            filtered_coords, filtered_ct = coords[mask], ct_ids[mask]
            d0, d1 = self.axis_dim_pairs[i]
            
            for ct_idx in range(4):
                ct_mask = filtered_ct == ct_idx
                if np.any(ct_mask):
                    points = filtered_coords[ct_mask]
                    ax.scatter(points[:, d0], points[:, d1], c=CALL_COLORS[CALL_TYPES[ct_idx]], s=6, alpha=0.7, edgecolors="none")
            
            if 0 <= highlight_idx < len(coords):
                p = coords[highlight_idx]
                ax.scatter([p[d0]], [p[d1]], c="white", s=80, marker="*", zorder=100)
        
        self.fig.tight_layout(pad=0.5)
        self.draw()


# ═══════════════════════════════════════════════════════════════
# PCA Scree Plot Canvas
# ═══════════════════════════════════════════════════════════════
class ScreeCanvas(FigureCanvas):
    """PCA explained variance scree plot."""
    
    def __init__(self):
        self.fig = Figure(figsize=(10, 2.5), facecolor=BG)
        super().__init__(self.fig)
        self.ax = self.fig.add_subplot(111, facecolor=BG)
    
    def update_plot(self, var_ratio: np.ndarray, cum_var: np.ndarray) -> None:
        self.ax.cla()
        if var_ratio is None:
            self.ax.text(0.5, 0.5, "No PCA data", transform=self.ax.transAxes, ha="center", color=DIM_C)
            self.draw()
            return
        
        x = np.arange(1, len(var_ratio) + 1)
        self.ax.bar(x, var_ratio * 100, color=ACCENT, alpha=0.7, label="Individual")
        self.ax.plot(x, cum_var * 100, color="#ff3366", lw=2, marker="o", ms=4, label="Cumulative", zorder=5)
        self.ax.axhline(90, color="#ffaa00", ls="--", lw=1, alpha=0.5)
        self.ax.text(len(var_ratio) * 0.7, 91, "90%", color="#ffaa00", fontsize=7)
        self.ax.set_xlabel("Component", color=LABEL_C, fontsize=7)
        self.ax.set_ylabel("Variance %", color=LABEL_C, fontsize=7)
        self.ax.set_title("PCA Explained Variance", color=SUBTITLE_C, fontsize=9, pad=3)
        self.ax.tick_params(colors="#444460", labelsize=6)
        self.ax.legend(fontsize=6, facecolor="#12121e", edgecolor=GRID_C, labelcolor=TEXT_C)
        self.ax.grid(True, alpha=0.08, color=GRID_C)
        self.fig.tight_layout(pad=0.3)
        self.draw()


# ═══════════════════════════════════════════════════════════════
# Distance Heatmap Canvas
# ═══════════════════════════════════════════════════════════════
class HeatmapCanvas(FigureCanvas):
    """Call type distance heatmap."""
    
    def __init__(self):
        self.fig = Figure(figsize=(5, 3), facecolor=BG)
        super().__init__(self.fig)
        self.ax = self.fig.add_subplot(111, facecolor=BG)
    
    def update_plot(self, dist_matrix: np.ndarray) -> None:
        self.ax.cla()
        if dist_matrix is None:
            self.ax.text(0.5, 0.5, "No data", transform=self.ax.transAxes, ha="center", color=DIM_C)
            self.draw()
            return
        
        labels = list(CALL_LABELS.values())
        im = self.ax.imshow(dist_matrix, cmap="magma", aspect="auto")
        self.ax.set_xticks(range(4))
        self.ax.set_yticks(range(4))
        self.ax.set_xticklabels(labels, color=TEXT_C, fontsize=7, rotation=45, ha="right")
        self.ax.set_yticklabels(labels, color=TEXT_C, fontsize=7)
        
        max_val = dist_matrix.max()
        for i in range(4):
            for j in range(4):
                text_color = "white" if dist_matrix[i, j] > max_val * 0.6 else "#aaaacc"
                self.ax.text(j, i, f"{dist_matrix[i, j]:.1f}", ha="center", va="center", color=text_color, fontsize=7)
        
        self.ax.set_title("Mean Pairwise Manifold Distance", color=SUBTITLE_C, fontsize=9, pad=3)
        cb = self.fig.colorbar(im, ax=self.ax, shrink=0.8, pad=0.02)
        cb.ax.tick_params(colors="#444460", labelsize=6)
        cb.set_label("Distance", color=LABEL_C, fontsize=7)
        self.fig.tight_layout(pad=0.3)
        self.draw()


# ═══════════════════════════════════════════════════════════════
# Correlation Matrix Canvas
# ═══════════════════════════════════════════════════════════════
class CorrelationCanvas(FigureCanvas):
    """Feature correlation matrix visualization."""
    
    def __init__(self):
        self.fig = Figure(figsize=(6, 4), facecolor=BG)
        super().__init__(self.fig)
        self.ax = self.fig.add_subplot(111, facecolor=BG)
    
    def update_plot(self, corr: np.ndarray, names: list) -> None:
        self.ax.cla()
        if corr is None:
            self.ax.text(0.5, 0.5, "No data", transform=self.ax.transAxes, ha="center", color=DIM_C)
            self.draw()
            return
        
        n = len(names)
        im = self.ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        short_names = [nm.replace("MFCC-", "M") for nm in names]
        self.ax.set_xticks(range(n))
        self.ax.set_yticks(range(n))
        self.ax.set_xticklabels(short_names, color=TEXT_C, fontsize=5, rotation=90)
        self.ax.set_yticklabels(short_names, color=TEXT_C, fontsize=5)
        self.ax.set_title("Feature Correlation Matrix", color=SUBTITLE_C, fontsize=9, pad=3)
        cb = self.fig.colorbar(im, ax=self.ax, shrink=0.8, pad=0.02)
        cb.ax.tick_params(colors="#444460", labelsize=6)
        self.fig.tight_layout(pad=0.3)
        self.draw()