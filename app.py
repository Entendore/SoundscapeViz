"""
Main application window and UI panels.
Entry point for Acoustic Manifold Explorer.
"""

import sys
import csv
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QFormLayout, QLabel, QCheckBox, QComboBox, QTabWidget,
    QScrollArea, QFileDialog, QStatusBar, QSlider
)
from PySide6.QtCore import Qt, QTimer, Signal

from config import (
    BG, PANEL_BG, EDGE_C, TEXT_C, DIM_C, SUBTITLE_C,
    CALL_TYPES, CALL_COLORS, CALL_LABELS, CALL_DESC, SPECIES,
    UMAP_PRESETS, SAMPLE_RATE
)

from widgets import SGroupBox, create_slider, create_slider_row, create_styled_button, create_styled_combo_box
from canvases_3d import ManifoldCanvas
from canvases_analysis import AudioCanvas, FeatureCanvas
from canvases_stats import View2DCanvas, ScreeCanvas, HeatmapCanvas, CorrelationCanvas
from pipeline import AcousticPipeline
from audio_engine import AudioEngine, HAS_AUDIO as AUDIO_AVAILABLE


# ═══════════════════════════════════════════════════════════════
# Control Panel
# ═══════════════════════════════════════════════════════════════
class ControlPanel(QScrollArea):
    """Left sidebar with all controls."""
    
    species_changed = Signal(list)
    call_filter_changed = Signal(list)
    regenerate_requested = Signal()
    reproject_requested = Signal()
    params_changed = Signal()
    play_clicked = Signal()
    stop_clicked = Signal()
    
    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFixedWidth(230)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        
        widget = QWidget()
        self.setWidget(widget)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        
        self._build_species_section(layout)
        self._build_call_section(layout)
        self._build_projection_section(layout)
        self._build_clustering_section(layout)
        self._build_display_section(layout)
        self._build_action_buttons(layout)
        self._build_export_section(layout)
        layout.addStretch()
    
    def _build_species_section(self, parent_layout):
        group = SGroupBox("Species")
        group_layout = QVBoxLayout(group)
        
        self.species_checkboxes = []
        for i, species in enumerate(SPECIES):
            cb = QCheckBox(species["name"])
            cb.setChecked(True)
            cb.setStyleSheet(f"color:{TEXT_C};font-size:9px;")
            cb.stateChanged.connect(self._on_species_changed)
            group_layout.addWidget(cb)
            self.species_checkboxes.append(cb)
            
            latin_label = QLabel(f"  {species['latin']}")
            latin_label.setStyleSheet(
                f"color:{DIM_C};font-size:7px;font-style:italic;"
            )
            group_layout.addWidget(latin_label)
        
        parent_layout.addWidget(group)
    
    def _build_call_section(self, parent_layout):
        group = SGroupBox("Call Types")
        group_layout = QVBoxLayout(group)
        
        self.call_checkboxes = []
        for call_type in CALL_TYPES:
            cb = QCheckBox(CALL_LABELS[call_type])
            cb.setChecked(True)
            cb.setStyleSheet(
                f"color:{CALL_COLORS[call_type]};font-size:9px;font-weight:bold;"
            )
            cb.stateChanged.connect(self._on_call_changed)
            group_layout.addWidget(cb)
            self.call_checkboxes.append(cb)
        
        parent_layout.addWidget(group)
    
    def _build_projection_section(self, parent_layout):
        group = SGroupBox("Projection")
        form_layout = QFormLayout(group)
        form_layout.setSpacing(6)
        
        # Preset selector
        self.preset_combo = create_styled_combo_box()
        self.preset_combo.addItems(list(UMAP_PRESETS.keys()))
        self.preset_combo.currentTextChanged.connect(self._apply_preset)
        form_layout.addRow("Preset:", self.preset_combo)
        
        # N neighbors
        self.sl_neighbors, self.lb_neighbors = create_slider(5, 50, 15, "15")
        form_layout.addRow("Neighbors:", create_slider_row(self.sl_neighbors, self.lb_neighbors))
        self.sl_neighbors.valueChanged.connect(
            lambda v: (self.lb_neighbors.setText(str(v)), self.params_changed.emit())
        )
        
        # Min distance
        self.sl_min_dist, self.lb_min_dist = create_slider(0, 50, 10, "0.10")
        form_layout.addRow("Min Dist:", create_slider_row(self.sl_min_dist, self.lb_min_dist))
        self.sl_min_dist.valueChanged.connect(
            lambda v: (self.lb_min_dist.setText(f"{v/100:.2f}"), self.params_changed.emit())
        )
        
        # PCA dimensions
        self.sl_pca_dims, self.lb_pca_dims = create_slider(3, 18, 10, "10")
        form_layout.addRow("PCA Dims:", create_slider_row(self.sl_pca_dims, self.lb_pca_dims))
        self.sl_pca_dims.valueChanged.connect(
            lambda v: (self.lb_pca_dims.setText(str(v)), self.params_changed.emit())
        )
        
        parent_layout.addWidget(group)
    
    def _build_clustering_section(self, parent_layout):
        group = SGroupBox("Clustering (DBSCAN)")
        group_layout = QVBoxLayout(group)
        
        self.cluster_checkbox = QCheckBox("Show clusters")
        self.cluster_checkbox.setStyleSheet(f"color:{TEXT_C};font-size:9px;")
        self.cluster_checkbox.stateChanged.connect(self.params_changed.emit)
        group_layout.addWidget(self.cluster_checkbox)
        
        h_layout = QHBoxLayout()
        self.sl_eps, self.lb_eps = create_slider(5, 100, 15, "1.5")
        h_layout.addWidget(self.sl_eps)
        h_layout.addWidget(self.lb_eps)
        group_layout.addLayout(h_layout)
        
        self.sl_eps.valueChanged.connect(
            lambda v: (self.lb_eps.setText(f"{v/10:.1f}"), self.params_changed.emit())
        )
        
        parent_layout.addWidget(group)
    
    def _build_display_section(self, parent_layout):
        group = SGroupBox("Display")
        group_layout = QVBoxLayout(group)
        
        # Path visibility
        self.path_checkbox = QCheckBox("Show Temporal Paths")
        self.path_checkbox.setChecked(True)
        self.path_checkbox.setStyleSheet(f"color:{TEXT_C};font-size:9px;")
        group_layout.addWidget(self.path_checkbox)
        
        # Time filter
        time_layout = QHBoxLayout()
        time_layout.addWidget(QLabel("Time Filter:"))
        time_layout.addWidget(QLabel("0%"))
        
        self.sl_time = QSlider(Qt.Horizontal)
        self.sl_time.setRange(0, 100)
        self.sl_time.setValue(100)
        self.sl_time.setStyleSheet(
            f"QSlider::groove:horizontal{{background:#1a1a2e;height:3px;border-radius:1px;}}"
            f"QSlider::handle:horizontal{{background:#ffaa00;width:10px;height:10px;"
            f"margin:-3px 0;border-radius:5px;}}"
        )
        time_layout.addWidget(self.sl_time)
        
        time_layout.addWidget(QLabel("100%"))
        
        self.lb_time = QLabel("100%")
        self.lb_time.setStyleSheet(f"color:{TEXT_C};font-size:9px;min-width:30px;")
        time_layout.addWidget(self.lb_time)
        
        self.sl_time.valueChanged.connect(
            lambda v: (self.lb_time.setText(f"{v}%"), self.params_changed.emit())
        )
        group_layout.addLayout(time_layout)
        
        # Animation controls
        anim_layout = QHBoxLayout()
        
        self.btn_play = create_styled_button("▶ Play", "#ffaa00")
        self.btn_play.setFixedHeight(26)
        self.btn_play.clicked.connect(self.play_clicked.emit)
        anim_layout.addWidget(self.btn_play)
        
        self.btn_stop = create_styled_button("■ Stop", "#ff3366")
        self.btn_stop.setFixedHeight(26)
        self.btn_stop.clicked.connect(self.stop_clicked.emit)
        anim_layout.addWidget(self.btn_stop)
        
        group_layout.addLayout(anim_layout)
        
        # Speed control
        speed_layout = QHBoxLayout()
        speed_layout.addWidget(QLabel("Speed:"))
        
        self.sl_speed, self.lb_speed = create_slider(1, 10, 3, "3")
        speed_layout.addWidget(self.sl_speed)
        speed_layout.addWidget(self.lb_speed)
        
        self.sl_speed.valueChanged.connect(lambda v: self.lb_speed.setText(str(v)))
        group_layout.addLayout(speed_layout)
        
        parent_layout.addWidget(group)
    
    def _build_action_buttons(self, parent_layout):
        btn_regen = create_styled_button("⟳  REGENERATE", "#ff3366")
        btn_regen.clicked.connect(self.regenerate_requested.emit)
        parent_layout.addWidget(btn_regen)
        
        btn_reproj = create_styled_button("◈  REPROJECT", "#00ff88")
        btn_reproj.clicked.connect(self.reproject_requested.emit)
        parent_layout.addWidget(btn_reproj)
    
    def _build_export_section(self, parent_layout):
        group = SGroupBox("Export")
        group_layout = QVBoxLayout(group)
        
        for text, color in [
            ("Save PNG", "#3399ff"),
            ("Save CSV", "#00ff88"),
            ("Save NPY", "#ffaa00")
        ]:
            btn = create_styled_button(text, color, small=True)
            # Store export type in button property
            btn.export_type = text
            group_layout.addWidget(btn)
        
        parent_layout.addWidget(group)
        self.export_group = group
    
    def _on_species_changed(self):
        selected = [i for i, cb in enumerate(self.species_checkboxes) if cb.isChecked()]
        self.species_changed.emit(selected)
    
    def _on_call_changed(self):
        selected = [i for i, cb in enumerate(self.call_checkboxes) if cb.isChecked()]
        self.call_filter_changed.emit(selected)
    
    def _apply_preset(self, name: str):
        if name in UMAP_PRESETS:
            neighbors, min_dist, pca_dims = UMAP_PRESETS[name]
            self.sl_neighbors.setValue(neighbors)
            self.sl_min_dist.setValue(int(min_dist * 100))
            self.sl_pca_dims.setValue(pca_dims)
    
    def get_time_frac(self):
        value = self.sl_time.value()
        return value / 100.0 if value < 100 else None
    
    def get_params(self) -> dict:
        return {
            "n_neighbors": self.sl_neighbors.value(),
            "min_dist": self.sl_min_dist.value() / 100.0,
            "pca_dims": self.sl_pca_dims.value(),
            "show_paths": self.path_checkbox.isChecked(),
            "show_clusters": self.cluster_checkbox.isChecked(),
            "cluster_eps": self.sl_eps.value() / 10.0,
            "anim_speed": self.sl_speed.value()
        }


# ═══════════════════════════════════════════════════════════════
# Info Panel
# ═══════════════════════════════════════════════════════════════
class InfoPanel(QScrollArea):
    """Right sidebar with info, legend, and playback."""
    
    play_audio_requested = Signal()
    
    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFixedWidth(210)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        
        widget = QWidget()
        self.setWidget(widget)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        
        self._build_playback_section(layout)
        self._build_legend_section(layout)
        self._build_selection_section(layout)
        self._build_methodology_section(layout)
        self._build_stats_section(layout)
        
        # Backend indicator
        from pipeline import HAS_UMAP
        backend_label = QLabel(f"Projection: {'UMAP' if HAS_UMAP else 't-SNE (fallback)'}")
        backend_label.setStyleSheet(f"color:{DIM_C};font-size:7px;font-style:italic;")
        layout.addWidget(backend_label)
        
        layout.addStretch()
    
    def _build_playback_section(self, parent_layout):
        group = SGroupBox("Playback")
        group_layout = QVBoxLayout(group)
        
        self.btn_play_audio = create_styled_button("🔊  Play Selected Call", "#ffaa00")
        self.btn_play_audio.clicked.connect(self.play_audio_requested.emit)
        group_layout.addWidget(self.btn_play_audio)
        
        status_text = "✓ ready" if AUDIO_AVAILABLE else "✗ unavailable"
        self.audio_status = QLabel(f"Audio: {status_text}")
        self.audio_status.setStyleSheet(f"color:{DIM_C};font-size:7px;")
        group_layout.addWidget(self.audio_status)
        
        parent_layout.addWidget(group)
    
    def _build_legend_section(self, parent_layout):
        group = SGroupBox("Legend")
        group_layout = QVBoxLayout(group)
        
        for call_type in CALL_TYPES:
            row = QHBoxLayout()
            
            dot = QLabel("●")
            dot.setStyleSheet(f"color:{CALL_COLORS[call_type]};font-size:14px;")
            dot.setFixedWidth(16)
            
            name_label = QLabel(CALL_LABELS[call_type])
            name_label.setStyleSheet(f"color:{TEXT_C};font-size:9px;")
            
            row.addWidget(dot)
            row.addWidget(name_label)
            row.addStretch()
            group_layout.addLayout(row)
            
            desc_label = QLabel(f"  {CALL_DESC[call_type]}")
            desc_label.setStyleSheet(f"color:{DIM_C};font-size:7px;")
            desc_label.setWordWrap(True)
            group_layout.addWidget(desc_label)
        
        parent_layout.addWidget(group)
    
    def _build_selection_section(self, parent_layout):
        group = SGroupBox("Selected Point")
        group_layout = QVBoxLayout(group)
        
        self.selection_info = QLabel("Click a point to inspect")
        self.selection_info.setWordWrap(True)
        self.selection_info.setStyleSheet(f"color:{TEXT_C};font-size:8px;")
        group_layout.addWidget(self.selection_info)
        
        parent_layout.addWidget(group)
    
    def _build_methodology_section(self, parent_layout):
        group = SGroupBox("Methodology")
        group_layout = QVBoxLayout(group)
        
        methodology_steps = [
            "① Acoustic analysis of song",
            "② 40-band Mel filterbank",
            "③ 13 MFCCs + 5 spectral desc.",
            "④ PCA dimensionality reduction",
            "⑤ UMAP → 3D manifold",
            "",
            "Distances = timbral similarity",
            "Paths = signal evolution"
        ]
        
        for step in methodology_steps:
            label = QLabel(step)
            label.setStyleSheet(f"color:{DIM_C};font-size:7px;")
            label.setWordWrap(True)
            group_layout.addWidget(label)
        
        parent_layout.addWidget(group)
    
    def _build_stats_section(self, parent_layout):
        group = SGroupBox("Statistics")
        group_layout = QVBoxLayout(group)
        
        self.stats_label = QLabel("No data")
        self.stats_label.setWordWrap(True)
        self.stats_label.setStyleSheet(f"color:{TEXT_C};font-size:8px;")
        group_layout.addWidget(self.stats_label)
        
        parent_layout.addWidget(group)
    
    def update_stats(self, n_points: int, n_calls: int, n_species: int,
                     pca_variance: float, n_clusters: int = -1):
        """Update statistics display."""
        text = (
            f"Points: {n_points}\n"
            f"Calls: {n_calls}\n"
            f"Species: {n_species}\n"
            f"PCA var: {pca_variance:.1f}%"
        )
        if n_clusters >= 0:
            text += f"\nClusters: {n_clusters}"
        self.stats_label.setText(text)
    
    def show_point_info(self, idx: int, sp_id: int, ct_id: int, features: np.ndarray):
        """Display information for selected point."""
        if idx < 0:
            self.selection_info.setText("Click a point to inspect")
            return
        
        feature_names = (
            ["Centroid", "Spread", "Flux", "Rolloff", "Flatness"] +
            [f"MFCC-{i}" for i in range(1, 14)]
        )
        
        color = CALL_COLORS[CALL_TYPES[ct_id]]
        lines = [
            f"<b style='color:{color}'>{SPECIES[sp_id]['name']}</b>",
            f"<span style='color:{color}'>{CALL_LABELS[CALL_TYPES[ct_id]]}</span>",
            f"Point #{idx}",
            ""
        ]
        
        for i, name in enumerate(feature_names[:8]):
            if i < len(features):
                lines.append(f"{name}: {features[i]:.2f}")
        
        if len(features) > 8:
            lines.append(f"… +{len(features) - 8} more")
        
        self.selection_info.setText("<br>".join(lines))


# ═══════════════════════════════════════════════════════════════
# Bottom Tab Panel
# ═══════════════════════════════════════════════════════════════
class BottomTabs(QWidget):
    """Tabbed panel for analysis views."""
    
    spectrogram_requested = Signal(int, int)
    
    def __init__(self):
        super().__init__()
        self.setFixedHeight(240)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(0)
        
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet(
            f"QTabWidget::pane{{border:1px solid {EDGE_C};background:{BG};border-radius:4px;}}"
            f"QTabBar::tab{{background:#12121e;color:{DIM_C};padding:5px 12px;"
            f"border:1px solid {EDGE_C};border-bottom:none;border-radius:4px 4px 0 0;"
            f"font-size:8px;margin-right:2px;}}"
            f"QTabBar::tab:selected{{background:{BG};color:{TEXT_C};}}"
        )
        layout.addWidget(self.tabs)
        
        self._build_audio_tab()
        self._build_features_tab()
        self._build_2d_views_tab()
        self._build_pca_tab()
        self._build_distances_tab()
    
    def _build_audio_tab(self):
        tab_widget = QWidget()
        tab_layout = QHBoxLayout(tab_widget)
        tab_layout.setContentsMargins(4, 4, 4, 4)
        
        self.audio_canvas = AudioCanvas()
        tab_layout.addWidget(self.audio_canvas, 4)
        
        selector_group = SGroupBox("Select Call")
        selector_layout = QVBoxLayout(selector_group)
        
        self.species_combo = create_styled_combo_box()
        for species in SPECIES:
            self.species_combo.addItem(species["name"])
        selector_layout.addWidget(self.species_combo)
        
        self.call_combo = create_styled_combo_box()
        for call_type in CALL_TYPES:
            self.call_combo.addItem(CALL_LABELS[call_type])
        selector_layout.addWidget(self.call_combo)
        
        view_btn = create_styled_button("View", "#3399ff")
        view_btn.clicked.connect(
            lambda: self.spectrogram_requested.emit(
                self.species_combo.currentIndex(),
                self.call_combo.currentIndex()
            )
        )
        selector_layout.addWidget(view_btn)
        selector_layout.addStretch()
        
        tab_layout.addWidget(selector_group, 1)
        self.tabs.addTab(tab_widget, "Audio")
    
    def _build_features_tab(self):
        self.feature_canvas = FeatureCanvas()
        self.tabs.addTab(self.feature_canvas, "Features")
    
    def _build_2d_views_tab(self):
        self.view_2d_canvas = View2DCanvas()
        self.tabs.addTab(self.view_2d_canvas, "2D Views")
    
    def _build_pca_tab(self):
        self.scree_canvas = ScreeCanvas()
        self.tabs.addTab(self.scree_canvas, "PCA")
    
    def _build_distances_tab(self):
        tab_widget = QWidget()
        tab_layout = QHBoxLayout(tab_widget)
        tab_layout.setContentsMargins(4, 4, 4, 4)
        
        self.heatmap_canvas = HeatmapCanvas()
        tab_layout.addWidget(self.heatmap_canvas, 2)
        
        self.correlation_canvas = CorrelationCanvas()
        tab_layout.addWidget(self.correlation_canvas, 3)
        
        self.tabs.addTab(tab_widget, "Distances")


# ═══════════════════════════════════════════════════════════════
# Main Window
# ═══════════════════════════════════════════════════════════════
class MainWindow(QMainWindow):
    """Main application window."""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Acoustic Manifold Explorer v2.0")
        self.setMinimumSize(1200, 800)
        
        # Core components
        self.pipeline = AcousticPipeline(sr=SAMPLE_RATE)
        self.audio_engine = AudioEngine(sr=SAMPLE_RATE)
        
        # State
        self.highlight_idx = -1
        self.anim_time = 0
        self.is_animating = False
        
        # Animation timer
        self.anim_timer = QTimer()
        self.anim_timer.setInterval(60)
        self.anim_timer.timeout.connect(self._animation_step)
        
        # Build UI
        self._build_ui()
        self._apply_style()
        self._connect_signals()
        
        # Initial data generation
        QTimer.singleShot(100, self._regenerate)
    
    def _build_ui(self):
        """Build the main UI layout."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        # Header
        self._build_header(main_layout)
        
        # Content area
        content_layout = QHBoxLayout()
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)
        
        # Left panel (controls)
        self.control_panel = ControlPanel()
        content_layout.addWidget(self.control_panel)
        
        # Center area
        center_layout = QVBoxLayout()
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)
        
        # 3D Canvas
        self.manifold_canvas = ManifoldCanvas()
        center_layout.addWidget(self.manifold_canvas, 1)
        
        # Bottom tabs
        self.bottom_tabs = BottomTabs()
        center_layout.addWidget(self.bottom_tabs)
        
        content_layout.addLayout(center_layout, 1)
        
        # Right panel (info)
        self.info_panel = InfoPanel()
        content_layout.addWidget(self.info_panel)
        
        main_layout.addLayout(content_layout, 1)
        
        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.setStyleSheet(f"color:{DIM_C};font-size:8px;")
    
    def _build_header(self, parent_layout):
        """Build the header bar."""
        header = QWidget()
        header.setFixedHeight(48)
        header.setStyleSheet(
            f"background:{PANEL_BG};border-bottom:1px solid {EDGE_C};"
        )
        
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(16, 0, 16, 0)
        
        title = QLabel("ACOUSTIC MANIFOLD EXPLORER")
        title.setStyleSheet(
            f"color:#ccccee;font-size:14px;font-weight:bold;letter-spacing:3px;"
        )
        header_layout.addWidget(title)
        
        subtitle = QLabel("Spatial reconstruction of avian frequency")
        subtitle.setStyleSheet(f"color:{DIM_C};font-size:9px;font-style:italic;")
        header_layout.addStretch()
        header_layout.addWidget(subtitle)
        
        parent_layout.addWidget(header)
    
    def _apply_style(self):
        """Apply global stylesheet."""
        self.setStyleSheet(
            f"QMainWindow{{background:{BG};}}"
            f"QWidget{{background:{BG};}}"
            f"QScrollArea{{border:none;}}"
            f"QSlider::groove:horizontal{{background:#1a1a2e;height:4px;border-radius:2px;}}"
            f"QSlider::handle:horizontal{{background:{SUBTITLE_C};width:12px;height:12px;"
            f"margin:-4px 0;border-radius:6px;}}"
            f"QSlider::handle:horizontal:hover{{background:{TEXT_C};}}"
        )
    
    def _connect_signals(self):
        """Connect all signals."""
        # Control panel signals
        self.control_panel.regenerate_requested.connect(self._regenerate)
        self.control_panel.reproject_requested.connect(self._reproject)
        self.control_panel.params_changed.connect(self._update_display)
        self.control_panel.play_clicked.connect(self._start_animation)
        self.control_panel.stop_clicked.connect(self._stop_animation)
        
        # Export buttons
        for btn in self.control_panel.export_group.findChildren(
            type(self.control_panel.export_group)
        ):
            pass  # Buttons are handled in _connect_export_buttons
        
        # Manifold canvas selection
        self.manifold_canvas.point_selected.connect(self._on_point_selected)
        self.manifold_canvas.pipeline = self.pipeline
        
        # 2D view selection
        self.bottom_tabs.view_2d_canvas.point_selected.connect(self._on_point_selected)
        
        # Spectrogram request
        self.bottom_tabs.spectrogram_requested.connect(self._show_spectrogram)
        
        # Audio playback
        self.info_panel.play_audio_requested.connect(self._play_selected_audio)
    
    def _regenerate(self):
        """Regenerate the dataset."""
        self.status_bar.showMessage("Generating dataset...")
        QApplication.processEvents()
        
        species_indices = [
            i for i, cb in enumerate(self.control_panel.species_checkboxes)
            if cb.isChecked()
        ]
        
        if not species_indices:
            self.status_bar.showMessage("No species selected")
            return
        
        self.pipeline.generate_dataset(species_indices)
        self._reproject()
        
        self.status_bar.showMessage(
            f"Generated {self.pipeline.n_generated_calls} calls, "
            f"{len(self.pipeline.raw_features)} feature vectors"
        )
    
    def _reproject(self):
        """Reproject data with current parameters."""
        if self.pipeline.raw_features is None or len(self.pipeline.raw_features) == 0:
            return
        
        self.status_bar.showMessage("Computing projection...")
        QApplication.processEvents()
        
        params = self.control_panel.get_params()
        
        self.pipeline.project(
            n_neighbors=params["n_neighbors"],
            min_dist=params["min_dist"],
            pca_dims=params["pca_dims"]
        )
        
        self._update_all_views()
        self.status_bar.showMessage("Projection complete")
    
    def _update_display(self):
        """Update display with current filter settings."""
        self._update_all_views()
    
    def _update_all_views(self):
        """Update all visualization components."""
        if self.pipeline.projected_3d is None:
            return
        
        params = self.control_panel.get_params()
        
        # Get filter settings
        species_filter = [
            i for i, cb in enumerate(self.control_panel.species_checkboxes)
            if cb.isChecked()
        ] or None
        
        call_filter = [
            i for i, cb in enumerate(self.control_panel.call_checkboxes)
            if cb.isChecked()
        ] or None
        
        time_frac = self.control_panel.get_time_frac()
        
        # Compute clusters if needed
        cluster_labels = None
        if params["show_clusters"]:
            cluster_labels = self.pipeline.compute_clusters(params["cluster_eps"])
        
        # Update 3D manifold
        self.manifold_canvas.update_plot(
            self.pipeline.projected_3d,
            self.pipeline.call_type_ids,
            self.pipeline.species_ids,
            paths=self.pipeline.path_indices,
            show_paths=params["show_paths"],
            hl_sp=species_filter,
            hl_ct=call_filter,
            time_frac=time_frac,
            show_clusters=params["show_clusters"],
            cluster_labels=cluster_labels,
            highlight_idx=self.highlight_idx
        )
        
        # Update 2D views
        self.bottom_tabs.view_2d_canvas.update_plot(
            self.pipeline.projected_3d,
            self.pipeline.call_type_ids,
            self.pipeline.species_ids,
            hl_sp=species_filter,
            hl_ct=call_filter,
            highlight_idx=self.highlight_idx
        )
        
        # Update feature distribution
        if self.pipeline.scaled_features is not None:
            self.bottom_tabs.feature_canvas.update_plot(
                self.pipeline.scaled_features,
                self.pipeline.call_type_ids
            )
        
        # Update PCA scree
        var_ratio, cum_var = self.pipeline.get_pca_variance()
        self.bottom_tabs.scree_canvas.update_plot(var_ratio, cum_var)
        
        # Update heatmap
        dist_matrix = self.pipeline.get_call_distances()
        self.bottom_tabs.heatmap_canvas.update_plot(dist_matrix)
        
        # Update correlation
        corr, names = self.pipeline.get_feature_correlation()
        self.bottom_tabs.correlation_canvas.update_plot(corr, names)
        
        # Update stats
        self.info_panel.update_stats(
            n_points=len(self.pipeline.raw_features),
            n_calls=self.pipeline.n_generated_calls,
            n_species=len(set(self.pipeline.species_ids)),
            pca_variance=self.pipeline.get_total_pca_variance(),
            n_clusters=self.pipeline.get_n_clusters() if params["show_clusters"] else -1
        )
    
    def _on_point_selected(self, idx: int):
        """Handle point selection from any canvas."""
        if idx < 0 or idx >= len(self.pipeline.raw_features):
            return
        
        self.highlight_idx = idx
        
        sp_id = self.pipeline.species_ids[idx]
        ct_id = self.pipeline.call_type_ids[idx]
        features = self.pipeline.scaled_features[idx]
        
        # Update info panel
        self.info_panel.show_point_info(idx, sp_id, ct_id, features)
        
        # Update canvas highlights
        self._update_all_views()
    
    def _show_spectrogram(self, sp_idx: int, ct_idx: int):
        """Show spectrogram for selected species/call combination."""
        key = (sp_idx, ct_idx)
        if key in self.pipeline.spectrograms:
            audio, sr = self.pipeline.spectrograms[key]
            title = f"{SPECIES[sp_idx]['name']} – {CALL_LABELS[CALL_TYPES[ct_idx]]}"
            self.bottom_tabs.audio_canvas.update_plot(audio, sr, title)
    
    def _play_selected_audio(self):
        """Play audio for the currently selected point."""
        if self.highlight_idx < 0:
            return
        
        # Find the call type and species for this point
        sp_id = self.pipeline.species_ids[self.highlight_idx]
        ct_id = self.pipeline.call_type_ids[self.highlight_idx]
        
        key = (sp_id, ct_id)
        if key in self.pipeline.spectrograms:
            audio, _ = self.pipeline.spectrograms[key]
            self.audio_engine.play(audio)
    
    def _start_animation(self):
        """Start time animation."""
        self.anim_time = 0
        self.is_animating = True
        self.control_panel.sl_time.setValue(0)
        self.anim_timer.start()
    
    def _stop_animation(self):
        """Stop time animation."""
        self.is_animating = False
        self.anim_timer.stop()
        self.control_panel.sl_time.setValue(100)
        self._update_display()
    
    def _animation_step(self):
        """Advance animation by one step."""
        if not self.is_animating:
            return
        
        speed = self.control_panel.get_params()["anim_speed"]
        self.anim_time += speed * 0.5
        
        if self.anim_time >= 100:
            self._stop_animation()
            return
        
        self.control_panel.sl_time.setValue(int(self.anim_time))
        self._update_display()
    
    def _export(self, export_type: str):
        """Export data in various formats."""
        if self.pipeline.projected_3d is None:
            self.status_bar.showMessage("No data to export")
            return
        
        if export_type == "Save PNG":
            path, _ = QFileDialog.getSaveFileName(
                self, "Save PNG", "manifold.png", "PNG Files (*.png)"
            )
            if path:
                self.manifold_canvas.fig.savefig(path, dpi=150, facecolor=BG)
                self.status_bar.showMessage(f"Saved: {path}")
        
        elif export_type == "Save CSV":
            path, _ = QFileDialog.getSaveFileName(
                self, "Save CSV", "manifold.csv", "CSV Files (*.csv)"
            )
            if path:
                with open(path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    # Header
                    header = ["X", "Y", "Z", "Species", "CallType", "Label"]
                    writer.writerow(header)
                    # Data
                    for i in range(len(self.pipeline.projected_3d)):
                        row = list(self.pipeline.projected_3d[i])
                        row.extend([
                            SPECIES[self.pipeline.species_ids[i]]["name"],
                            CALL_TYPES[self.pipeline.call_type_ids[i]],
                            self.pipeline.labels[i]
                        ])
                        writer.writerow(row)
                self.status_bar.showMessage(f"Saved: {path}")
        
        elif export_type == "Save NPY":
            path, _ = QFileDialog.getSaveFileName(
                self, "Save NPY", "manifold.npy", "NumPy Files (*.npy)"
            )
            if path:
                np.savez(
                    path,
                    coordinates=self.pipeline.projected_3d,
                    species_ids=self.pipeline.species_ids,
                    call_type_ids=self.pipeline.call_type_ids,
                    features=self.pipeline.scaled_features
                )
                self.status_bar.showMessage(f"Saved: {path}")
    
    def closeEvent(self, event):
        """Clean up on close."""
        self._stop_animation()
        self.audio_engine.cleanup()
        super().closeEvent(event)


# ═══════════════════════════════════════════════════════════════
# Entry Point
# ═══════════════════════════════════════════════════════════════
def main():
    """Application entry point."""
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    
    # Set dark palette
    from PySide6.QtGui import QPalette, QColor
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(BG))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(TEXT_C))
    palette.setColor(QPalette.ColorRole.Base, QColor("#12121e"))
    palette.setColor(QPalette.ColorRole.Text, QColor(TEXT_C))
    palette.setColor(QPalette.ColorRole.Button, QColor("#1a1a2e"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT_C))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#6666aa"))
    app.setPalette(palette)
    
    window = MainWindow()
    window.show()
    
    # Connect export buttons after window is fully built
    for btn in window.control_panel.export_group.findChildren(
        type(window.control_panel.btn_play)  # QPushButton
    ):
        if hasattr(btn, 'export_type'):
            btn.clicked.connect(lambda checked, t=btn.export_type: window._export(t))
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()