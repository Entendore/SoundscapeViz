"""
3D Manifold visualization canvas.
Interactive 3D scatter plot with glow effects, temporal paths, and click selection.
"""

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import proj3d
from config import BG, GRID_C, LABEL_C, SUBTITLE_C, EDGE_C, CALL_TYPES, CALL_COLORS
from PySide6.QtCore import Signal


class ManifoldCanvas(FigureCanvas):
    """
    Interactive 3D manifold visualization.
    
    Features:
    - Click-to-select points
    - Glow effect layer
    - Temporal path visualization
    - DBSCAN cluster overlay
    - Time-based filtering
    """
    
    point_selected = Signal(int)
    
    def __init__(self):
        self.fig = Figure(facecolor=BG)
        super().__init__(self.fig)
        
        self.ax = self.fig.add_subplot(111, projection="3d", facecolor=BG)
        
        # View state preservation
        self._elev = 25
        self._azim = 45
        self._first_render = True
        
        # Data references
        self.coords = None
        self.ct_ids = None
        self.sp_ids = None
        self.paths = None
        self.pipeline = None
        
        # Selection state
        self.highlight_idx = -1
        
        self._setup_axes()
        
        # Connect click event
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
    
    def _setup_axes(self) -> None:
        """Configure 3D axes appearance."""
        ax = self.ax
        
        labels = [("UMAP-1", ax.set_xlabel),
                  ("UMAP-2", ax.set_ylabel),
                  ("UMAP-3", ax.set_zlabel)]
        
        for label, setter in labels:
            setter(label, color=LABEL_C, fontsize=8, labelpad=-2)
        
        ax.tick_params(colors="#444460", labelsize=6)
        
        for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
            pane.fill = False
            pane.set_edgecolor(EDGE_C)
        
        ax.grid(True, alpha=0.08, color=GRID_C)
    
    def _on_click(self, event) -> None:
        """Handle mouse click for point selection."""
        if event.inaxes != self.ax:
            return
        if self.coords is None or len(self.coords) == 0:
            return
        
        try:
            # Project 3D points to 2D screen coordinates
            M = self.ax.get_proj()
            xs, ys, _ = proj3d.proj_transform(
                self.coords[:, 0],
                self.coords[:, 1],
                self.coords[:, 2],
                M
            )
            
            # Find nearest point
            if event.xdata is not None and event.ydata is not None:
                dists = (event.xdata - xs) ** 2 + (event.ydata - ys) ** 2
                nearest_idx = int(np.argmin(dists))
                self.point_selected.emit(nearest_idx)
        except Exception:
            pass
    
    def update_plot(self, coords: np.ndarray, ct_ids: np.ndarray,
                    sp_ids: np.ndarray, paths: list = None,
                    show_paths: bool = True, hl_sp=None, hl_ct=None,
                    time_frac: float = None, show_clusters: bool = False,
                    cluster_labels: np.ndarray = None,
                    highlight_idx: int = -1) -> None:
        """
        Update the 3D visualization.
        
        Args:
            coords: 3D coordinates array
            ct_ids: Call type IDs
            sp_ids: Species IDs
            paths: List of temporal path index lists
            show_paths: Whether to draw temporal paths
            hl_sp: Species filter (index or list)
            hl_ct: Call type filter (index or list)
            time_frac: Time filter (0-1 or None for no filter)
            show_clusters: Whether to show DBSCAN clusters
            cluster_labels: DBSCAN cluster labels
            highlight_idx: Index of point to highlight
        """
        # Preserve view angle
        self._elev = self.ax.elev
        self._azim = self.ax.azim
        
        # Clear and re-setup
        self.ax.cla()
        self._setup_axes()
        
        # Store references
        self.coords = coords
        self.ct_ids = ct_ids
        self.sp_ids = sp_ids
        self.paths = paths
        self.highlight_idx = highlight_idx
        
        # Handle empty data
        if coords is None or len(coords) == 0:
            self.draw()
            return
        
        # Build filter mask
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
        
        if time_frac is not None and self.pipeline is not None:
            mask &= self.pipeline.temporal_order <= time_frac
        
        filtered_coords = coords[mask]
        filtered_ct = ct_ids[mask]
        
        # Draw temporal paths
        if show_paths and paths:
            self._draw_temporal_paths(paths, sp_ids, ct_ids, coords,
                                      hl_sp, hl_ct, time_frac)
        
        # Prepare cluster edge colors
        edge_colors, edge_width = self._get_cluster_styles(
            mask, show_clusters, cluster_labels
        )
        
        # Draw scatter points with glow
        self._draw_scatter_points(filtered_coords, filtered_ct,
                                  show_clusters, cluster_labels, mask, edge_colors, edge_width)
        
        # Draw highlight
        if 0 <= highlight_idx < len(coords):
            self._draw_highlight(coords[highlight_idx], ct_ids[highlight_idx])
        
        # Set axis limits
        self._set_axis_limits(filtered_coords)
        
        # Restore view
        if self._first_render:
            self.ax.view_init(25, 45)
            self._first_render = False
        else:
            self.ax.view_init(self._elev, self._azim)
        
        # Set title
        title = "Acoustic Manifold"
        if time_frac is not None:
            title += f"  [t = {time_frac:.0%}]"
        if show_clusters:
            title += "  [+clusters]"
        self.ax.set_title(title, color=SUBTITLE_C, fontsize=11, pad=5)
        
        self.fig.tight_layout(pad=0.5)
        self.draw()
    
    def _draw_temporal_paths(self, paths, sp_ids, ct_ids, coords,
                             hl_sp, hl_ct, time_frac) -> None:
        """Draw temporal evolution paths."""
        for path in paths:
            if len(path) < 2:
                continue
            
            path_sp = sp_ids[path[0]]
            path_ct = ct_ids[path[0]]
            
            # Check filters
            if hl_sp is not None:
                valid_sp = hl_sp if isinstance(hl_sp, list) else [hl_sp]
                if path_sp not in valid_sp:
                    continue
            
            if hl_ct is not None:
                valid_ct = hl_ct if isinstance(hl_ct, list) else [hl_ct]
                if path_ct not in valid_ct:
                    continue
            
            path_coords = coords[path]
            color = CALL_COLORS[CALL_TYPES[path_ct]]
            
            # Handle time filtering
            if time_frac is not None and self.pipeline is not None:
                time_mask = self.pipeline.temporal_order[path] <= time_frac
                if not np.any(time_mask):
                    continue
                
                filtered_coords = path_coords[time_mask]
                filtered_times = self.pipeline.temporal_order[path][time_mask]
                
                # Draw segments, breaking at time gaps
                gaps = np.where(np.diff(filtered_times) > 0.01)[0]
                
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
                        self.ax.plot(seg[:, 0], seg[:, 1], seg[:, 2],
                                     color=color, alpha=0.15, lw=0.8)
            else:
                self.ax.plot(path_coords[:, 0], path_coords[:, 1], path_coords[:, 2],
                             color=color, alpha=0.15, lw=0.8)
    
    def _get_cluster_styles(self, mask, show_clusters, cluster_labels):
        """Get edge colors for cluster visualization."""
        if show_clusters and cluster_labels is not None:
            cmap = matplotlib.colormaps["tab20"]
            cl_masked = cluster_labels[mask]
            edge_colors = [
                cmap(c % 20) if c >= 0 else (0.3, 0.3, 0.3, 0.3)
                for c in cl_masked
            ]
            edge_width = 1.2
        else:
            edge_colors = "none"
            edge_width = 0
        
        return edge_colors, edge_width
    
    def _draw_scatter_points(self, filtered_coords, filtered_ct,
                             show_clusters, cluster_labels, mask,
                             edge_colors, edge_width) -> None:
        """Draw scatter points with glow effect."""
        for ct_idx in range(4):
            ct_mask = filtered_ct == ct_idx
            if not np.any(ct_mask):
                continue
            
            points = filtered_coords[ct_mask]
            color = CALL_COLORS[CALL_TYPES[ct_idx]]
            
            # Glow layer (larger, transparent)
            self.ax.scatter(
                points[:, 0], points[:, 1], points[:, 2],
                c=color, s=50, alpha=0.10,
                edgecolors="none", depthshade=True
            )
            
            # Get per-point edge colors if clustering
            if show_clusters and cluster_labels is not None:
                pt_indices = np.where(ct_mask)[0]
                pt_edge_colors = [edge_colors[i] for i in pt_indices]
            else:
                pt_edge_colors = "none"
            
            # Main point layer (with size variation for visual interest)
            sizes = np.random.uniform(8, 18, len(points))
            self.ax.scatter(
                points[:, 0], points[:, 1], points[:, 2],
                c=color, s=sizes, alpha=0.85,
                edgecolors=pt_edge_colors, linewidths=edge_width,
                depthshade=True
            )
    
    def _draw_highlight(self, point, ct_id) -> None:
        """Draw highlight marker for selected point."""
        color = CALL_COLORS[CALL_TYPES[ct_id]]
        
        # Star marker
        self.ax.scatter(
            [point[0]], [point[1]], [point[2]],
            c="white", s=120, marker="*",
            edgecolors="white", linewidths=0.5,
            zorder=100, alpha=0.95
        )
        
        # Colored glow
        self.ax.scatter(
            [point[0]], [point[1]], [point[2]],
            c=color, s=250, alpha=0.25,
            edgecolors="none", zorder=99
        )
    
    def _set_axis_limits(self, coords) -> None:
        """Set axis limits with padding."""
        if len(coords) == 0:
            return
        
        setters = [self.ax.set_xlim, self.ax.set_ylim, self.ax.set_zlim]
        
        for i, setter in enumerate(setters):
            values = coords[:, i]
            margin = max(0.5, (values.max() - values.min()) * 0.12)
            setter(values.min() - margin, values.max() + margin)