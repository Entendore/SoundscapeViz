"""
Statistical visualization canvases.
2D projections, PCA scree plot, distance heatmap, and correlation matrix.
"""

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from config import (BG, GRID_C, LABEL_C, SUBTITLE_C, TEXT_C, DIM_C, EDGE_C,
                    ACCENT, CALL_TYPES, CALL_COLORS, CALL_LABELS)
from PySide6.QtCore import Signal


class View2DCanvas(FigureCanvas):
    """
    Three 2D projection views (XY, XZ, YZ) with hover tooltips.
    """
    
    point_selected = Signal(int)
    
    def __init__(self):
        self.fig = Figure(figsize=(10, 3), facecolor=BG)
        super().__init__(self.fig)
        
        self.axes = [
            self.fig.add_subplot(1, 3, i + 1, facecolor=BG)
            for i in range(3)
        ]
        
        self.axis_titles = [
            ("UMAP-1", "UMAP-2"),
            ("UMAP-1", "UMAP-3"),
            ("UMAP-2", "UMAP-3")
        ]
        
        self.axis_dim_pairs = [(0, 1), (0, 2), (1, 2)]
        
        # Data references
        self.coords = None
        self.ct_ids = None
        
        # Annotation for hover tooltip
        self._annotation = None
        
        # Connect events
        for i, ax in enumerate(self.axes):
            ax.tick_params(colors="#444460", labelsize=5)
            self.fig.canvas.mpl_connect(
                "button_press_event",
                lambda e, a=ax, idx=i: self._on_click(e, a, idx)
            )
        
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_hover)
    
    def _on_click(self, event, ax, axis_idx) -> None:
        """Handle click for point selection."""
        if event.inaxes != ax or self.coords is None:
            return
        
        d0, d1 = self.axis_dim_pairs[axis_idx]
        distances = (
            (self.coords[:, d0] - event.xdata) ** 2 +
            (self.coords[:, d1] - event.ydata) ** 2
        )
        nearest = int(np.argmin(distances))
        self.point_selected.emit(nearest)
    
    def _on_hover(self, event) -> None:
        """Handle mouse hover for tooltips."""
        # Remove existing annotation
        if self._annotation is not None:
            try:
                self._annotation.remove()
            except Exception:
                pass
            self._annotation = None
        
        # Check if hovering over any axis
        for i, ax in enumerate(self.axes):
            if event.inaxes == ax and self.coords is not None:
                d0, d1 = self.axis_dim_pairs[i]
                
                distances = (
                    (self.coords[:, d0] - event.xdata) ** 2 +
                    (self.coords[:, d1] - event.ydata) ** 2
                )
                nearest = int(np.argmin(distances))
                
                if self.ct_ids is not None and nearest < len(self.ct_ids):
                    label = CALL_LABELS[CALL_TYPES[self.ct_ids[nearest]]]
                    self._annotation = ax.annotate(
                        label,
                        (event.xdata, event.ydata),
                        textcoords="offset points",
                        xytext=(8, 8),
                        fontsize=6,
                        color="white",
                        bbox=dict(
                            boxstyle="round,pad=0.2",
                            fc="#1a1a2e", ec=EDGE_C, alpha=0.9
                        )
                    )
                
                self.draw_idle()
                return
        
        # Not hovering - clear annotation
        if self._annotation is not None:
            self.draw_idle()
    
    def update_plot(self, coords: np.ndarray, ct_ids: np.ndarray,
                    sp_ids: np.ndarray, hl_sp=None, hl_ct=None,
                    highlight_idx: int = -1) -> None:
        """
        Update all three 2D projection views.
        """
        self.coords = coords
        self.ct_ids = ct_ids
        
        # Build filter mask
        mask = None
        if coords is not None:
            mask = np.ones(len(coords), dtype=bool)
            
            if hl_sp is not None:
                if isinstance(hl_sp, list):
                    mask &= np.isin(sp_ids, hl_sp)
                else:
                    mask &= (sp_ids == hl_sp)
            
            if hl_ct is not None:
                if isinstance(hl_ct, list):
                    mask &= np.isin(ct_ids, hl_ct)
                else:
                    mask &= (ct_ids == hl_ct)
        
        # Update each projection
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
            
            filtered_coords = coords[mask]
            filtered_ct = ct_ids[mask]
            
            d0, d1 = self.axis_dim_pairs[i]
            
            # Draw points by call type
            for ct_idx in range(4):
                ct_mask = filtered_ct == ct_idx
                if not np.any(ct_mask):
                    continue
                
                points = filtered_coords[ct_mask]
                ax.scatter(
                    points[:, d0], points[:, d1],
                    c=CALL_COLORS[CALL_TYPES[ct_idx]],
                    s=6, alpha=0.7, edgecolors="none"
                )
            
            # Draw highlight
            if 0 <= highlight_idx < len(coords):
                p = coords[highlight_idx]
                ax.scatter(
                    [p[d0]], [p[d1]],
                    c="white", s=80, marker="*", zorder=100
                )
        
        self.fig.tight_layout(pad=0.5)
        self.draw()


class ScreeCanvas(FigureCanvas):
    """
    PCA explained variance scree plot.
    """
    
    def __init__(self):
        self.fig = Figure(figsize=(10, 2.5), facecolor=BG)
        super().__init__(self.fig)
        self.ax = self.fig.add_subplot(111, facecolor=BG)
    
    def update_plot(self, var_ratio: np.ndarray, cum_var: np.ndarray) -> None:
        """Update scree plot with variance data."""
        self.ax.cla()
        
        if var_ratio is None:
            self.ax.text(
                0.5, 0.5, "No PCA data",
                transform=self.ax.transAxes, ha="center", color=DIM_C
            )
            self.draw()
            return
        
        x = np.arange(1, len(var_ratio) + 1)
        
        # Individual variance bars
        self.ax.bar(
            x, var_ratio * 100,
            color=ACCENT, alpha=0.7, label="Individual"
        )
        
        # Cumulative variance line
        self.ax.plot(
            x, cum_var * 100,
            color="#ff3366", lw=2, marker="o", ms=4,
            label="Cumulative", zorder=5
        )
        
        # 90% reference line
        self.ax.axhline(90, color="#ffaa00", ls="--", lw=1, alpha=0.5)
        self.ax.text(len(var_ratio) * 0.7, 91, "90%", color="#ffaa00", fontsize=7)
        
        self.ax.set_xlabel("Component", color=LABEL_C, fontsize=7)
        self.ax.set_ylabel("Variance %", color=LABEL_C, fontsize=7)
        self.ax.set_title("PCA Explained Variance", color=SUBTITLE_C, fontsize=9, pad=3)
        self.ax.tick_params(colors="#444460", labelsize=6)
        self.ax.legend(
            fontsize=6, facecolor="#12121e", edgecolor=GRID_C, labelcolor=TEXT_C
        )
        self.ax.grid(True, alpha=0.08, color=GRID_C)
        
        self.fig.tight_layout(pad=0.3)
        self.draw()


class HeatmapCanvas(FigureCanvas):
    """
    Call type distance heatmap.
    """
    
    def __init__(self):
        self.fig = Figure(figsize=(5, 3), facecolor=BG)
        super().__init__(self.fig)
        self.ax = self.fig.add_subplot(111, facecolor=BG)
    
    def update_plot(self, dist_matrix: np.ndarray) -> None:
        """Update distance heatmap."""
        self.ax.cla()
        
        if dist_matrix is None:
            self.ax.text(
                0.5, 0.5, "No data",
                transform=self.ax.transAxes, ha="center", color=DIM_C
            )
            self.draw()
            return
        
        labels = list(CALL_LABELS.values())
        
        im = self.ax.imshow(dist_matrix, cmap="magma", aspect="auto")
        
        self.ax.set_xticks(range(4))
        self.ax.set_yticks(range(4))
        self.ax.set_xticklabels(
            labels, color=TEXT_C, fontsize=7, rotation=45, ha="right"
        )
        self.ax.set_yticklabels(labels, color=TEXT_C, fontsize=7)
        
        # Add value labels
        max_val = dist_matrix.max()
        for i in range(4):
            for j in range(4):
                text_color = "white" if dist_matrix[i, j] > max_val * 0.6 else "#aaaacc"
                self.ax.text(
                    j, i, f"{dist_matrix[i, j]:.1f}",
                    ha="center", va="center",
                    color=text_color, fontsize=7
                )
        
        self.ax.set_title(
            "Mean Pairwise Manifold Distance",
            color=SUBTITLE_C, fontsize=9, pad=3
        )
        
        cb = self.fig.colorbar(im, ax=self.ax, shrink=0.8, pad=0.02)
        cb.ax.tick_params(colors="#444460", labelsize=6)
        cb.set_label("Distance", color=LABEL_C, fontsize=7)
        
        self.fig.tight_layout(pad=0.3)
        self.draw()


class CorrelationCanvas(FigureCanvas):
    """
    Feature correlation matrix visualization.
    """
    
    def __init__(self):
        self.fig = Figure(figsize=(6, 4), facecolor=BG)
        super().__init__(self.fig)
        self.ax = self.fig.add_subplot(111, facecolor=BG)
    
    def update_plot(self, corr: np.ndarray, names: list) -> None:
        """Update correlation matrix."""
        self.ax.cla()
        
        if corr is None:
            self.ax.text(
                0.5, 0.5, "No data",
                transform=self.ax.transAxes, ha="center", color=DIM_C
            )
            self.draw()
            return
        
        n = len(names)
        
        im = self.ax.imshow(
            corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto"
        )
        
        # Shorten labels for display
        short_names = [nm.replace("MFCC-", "M") for nm in names]
        
        self.ax.set_xticks(range(n))
        self.ax.set_yticks(range(n))
        self.ax.set_xticklabels(short_names, color=TEXT_C, fontsize=5, rotation=90)
        self.ax.set_yticklabels(short_names, color=TEXT_C, fontsize=5)
        
        self.ax.set_title(
            "Feature Correlation Matrix",
            color=SUBTITLE_C, fontsize=9, pad=3
        )
        
        cb = self.fig.colorbar(im, ax=self.ax, shrink=0.8, pad=0.02)
        cb.ax.tick_params(colors="#444460", labelsize=6)
        
        self.fig.tight_layout(pad=0.3)
        self.draw()