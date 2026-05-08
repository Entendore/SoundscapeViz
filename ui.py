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
    QScrollArea, QFileDialog, QStatusBar, QSlider, QProgressBar,
    QMessageBox, QInputDialog, QPushButton
)
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut

from config import (
    BG, PANEL_BG, EDGE_C, TEXT_C, DIM_C, SUBTITLE_C,
    CALL_TYPES, CALL_COLORS, CALL_LABELS, CALL_DESC, SPECIES,
    UMAP_PRESETS, SAMPLE_RATE
)

from widgets import SGroupBox, create_slider, create_slider_row, create_styled_button, create_styled_combo_box
from canvases import (ManifoldCanvas, AudioCanvas, FeatureCanvas, 
                      View2DCanvas, ScreeCanvas, HeatmapCanvas, CorrelationCanvas)
from pipeline import AcousticPipeline
from audio_engine import AudioEngine, HAS_AUDIO as AUDIO_AVAILABLE

try:
    from logging_config import setup_logging, get_logger
    logger = setup_logging(log_to_file=True)
except ImportError:
    import logging
    logging.basicConfig(level=logging.DEBUG)
    logger = logging.getLogger(__name__)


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
    volume_changed = Signal(float)
    
    def __init__(self):
        super().__init__()
        logger.debug("Initializing ControlPanel")
        self.setWidgetResizable(True)
        self.setFixedWidth(240)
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
        self._build_audio_controls_section(layout)
        self._build_action_buttons(layout)
        self._build_export_section(layout)
        layout.addStretch()
        
        logger.debug("ControlPanel initialized")
    
    def _build_species_section(self, parent_layout):
        group = SGroupBox("Species")
        group_layout = QVBoxLayout(group)
        
        self.species_checkboxes = []
        for i, species in enumerate(SPECIES):
            cb = QCheckBox(species["name"])
            cb.setChecked(True)
            cb.setStyleSheet(f"color:{TEXT_C};font-size:9px;")
            cb.stateChanged.connect(self._on_species_changed)
            cb.setToolTip(f"{species['latin']}\nBase freq: {species['p']['base_freq']}Hz")
            group_layout.addWidget(cb)
            self.species_checkboxes.append(cb)
            
            latin_label = QLabel(f"  {species['latin']}")
            latin_label.setStyleSheet(f"color:{DIM_C};font-size:7px;font-style:italic;")
            group_layout.addWidget(latin_label)
        
        btn_layout = QHBoxLayout()
        btn_all = create_styled_button("All", DIM_C, small=True)
        btn_all.clicked.connect(lambda: [cb.setChecked(True) for cb in self.species_checkboxes])
        btn_none = create_styled_button("None", DIM_C, small=True)
        btn_none.clicked.connect(lambda: [cb.setChecked(False) for cb in self.species_checkboxes])
        btn_layout.addWidget(btn_all)
        btn_layout.addWidget(btn_none)
        group_layout.addLayout(btn_layout)
        
        parent_layout.addWidget(group)
    
    def _build_call_section(self, parent_layout):
        group = SGroupBox("Call Types")
        group_layout = QVBoxLayout(group)
        
        self.call_checkboxes = []
        for call_type in CALL_TYPES:
            cb = QCheckBox(CALL_LABELS[call_type])
            cb.setChecked(True)
            cb.setStyleSheet(f"color:{CALL_COLORS[call_type]};font-size:9px;font-weight:bold;")
            cb.stateChanged.connect(self._on_call_changed)
            cb.setToolTip(CALL_DESC[call_type])
            group_layout.addWidget(cb)
            self.call_checkboxes.append(cb)
        
        parent_layout.addWidget(group)
    
    def _build_projection_section(self, parent_layout):
        group = SGroupBox("Projection")
        form_layout = QFormLayout(group)
        form_layout.setSpacing(6)
        
        self.preset_combo = create_styled_combo_box()
        self.preset_combo.addItems(list(UMAP_PRESETS.keys()))
        self.preset_combo.currentTextChanged.connect(self._apply_preset)
        self.preset_combo.setToolTip("Load preset UMAP parameters")
        form_layout.addRow("Preset:", self.preset_combo)
        
        self.sl_neighbors, self.lb_neighbors = create_slider(5, 50, 15, "15")
        self.sl_neighbors.setToolTip("Number of nearest neighbors for UMAP")
        form_layout.addRow("Neighbors:", create_slider_row(self.sl_neighbors, self.lb_neighbors))
        self.sl_neighbors.valueChanged.connect(lambda v: (self.lb_neighbors.setText(str(v)), self.params_changed.emit()))
        
        self.sl_min_dist, self.lb_min_dist = create_slider(0, 50, 10, "0.10")
        self.sl_min_dist.setToolTip("Minimum distance between points (0=tight, 0.5=loose)")
        form_layout.addRow("Min Dist:", create_slider_row(self.sl_min_dist, self.lb_min_dist))
        self.sl_min_dist.valueChanged.connect(lambda v: (self.lb_min_dist.setText(f"{v/100:.2f}"), self.params_changed.emit()))
        
        self.sl_pca_dims, self.lb_pca_dims = create_slider(3, 18, 10, "10")
        self.sl_pca_dims.setToolTip("Number of PCA components before UMAP")
        form_layout.addRow("PCA Dims:", create_slider_row(self.sl_pca_dims, self.lb_pca_dims))
        self.sl_pca_dims.valueChanged.connect(lambda v: (self.lb_pca_dims.setText(str(v)), self.params_changed.emit()))
        
        parent_layout.addWidget(group)
    
    def _build_clustering_section(self, parent_layout):
        group = SGroupBox("Clustering (DBSCAN)")
        group_layout = QVBoxLayout(group)
        
        self.cluster_checkbox = QCheckBox("Show clusters")
        self.cluster_checkbox.setStyleSheet(f"color:{TEXT_C};font-size:9px;")
        self.cluster_checkbox.setToolTip("Overlay DBSCAN cluster boundaries")
        self.cluster_checkbox.stateChanged.connect(self.params_changed.emit)
        group_layout.addWidget(self.cluster_checkbox)
        
        h_layout = QHBoxLayout()
        self.sl_eps, self.lb_eps = create_slider(5, 100, 15, "1.5")
        self.sl_eps.setToolTip("Cluster neighborhood radius")
        h_layout.addWidget(self.sl_eps)
        h_layout.addWidget(self.lb_eps)
        group_layout.addLayout(h_layout)
        self.sl_eps.valueChanged.connect(lambda v: (self.lb_eps.setText(f"{v/10:.1f}"), self.params_changed.emit()))
        
        parent_layout.addWidget(group)
    
    def _build_display_section(self, parent_layout):
        group = SGroupBox("Display")
        group_layout = QVBoxLayout(group)
        
        self.path_checkbox = QCheckBox("Show Temporal Paths")
        self.path_checkbox.setChecked(True)
        self.path_checkbox.setStyleSheet(f"color:{TEXT_C};font-size:9px;")
        self.path_checkbox.setToolTip("Draw lines connecting sequential frames")
        group_layout.addWidget(self.path_checkbox)
        
        time_layout = QHBoxLayout()
        time_layout.addWidget(QLabel("Time:"))
        time_layout.addWidget(QLabel("0%"))
        
        self.sl_time = QSlider(Qt.Horizontal)
        self.sl_time.setRange(0, 100)
        self.sl_time.setValue(100)
        self.sl_time.setStyleSheet(f"QSlider::groove:horizontal{{background:#1a1a2e;height:3px;border-radius:1px;}}QSlider::handle:horizontal{{background:#ffaa00;width:10px;height:10px;margin:-3px 0;border-radius:5px;}}")
        self.sl_time.setToolTip("Filter by temporal position (0% = start, 100% = all)")
        time_layout.addWidget(self.sl_time)
        time_layout.addWidget(QLabel("100%"))
        
        self.lb_time = QLabel("100%")
        self.lb_time.setStyleSheet(f"color:{TEXT_C};font-size:9px;min-width:30px;")
        time_layout.addWidget(self.lb_time)
        self.sl_time.valueChanged.connect(lambda v: (self.lb_time.setText(f"{v}%"), self.params_changed.emit()))
        group_layout.addLayout(time_layout)
        
        anim_layout = QHBoxLayout()
        self.btn_play = create_styled_button("▶ Animate", "#ffaa00")
        self.btn_play.setFixedHeight(26)
        self.btn_play.setToolTip("Animate temporal evolution (Space)")
        self.btn_play.clicked.connect(self.play_clicked.emit)
        anim_layout.addWidget(self.btn_play)
        
        self.btn_stop = create_styled_button("■ Stop", "#ff3366")
        self.btn_stop.setFixedHeight(26)
        self.btn_stop.setToolTip("Stop animation (Esc)")
        self.btn_stop.clicked.connect(self.stop_clicked.emit)
        anim_layout.addWidget(self.btn_stop)
        group_layout.addLayout(anim_layout)
        
        speed_layout = QHBoxLayout()
        speed_layout.addWidget(QLabel("Speed:"))
        self.sl_speed, self.lb_speed = create_slider(1, 10, 3, "3")
        speed_layout.addWidget(self.sl_speed)
        speed_layout.addWidget(self.lb_speed)
        self.sl_speed.valueChanged.connect(lambda v: self.lb_speed.setText(str(v)))
        group_layout.addLayout(speed_layout)
        
        parent_layout.addWidget(group)
    
    def _build_audio_controls_section(self, parent_layout):
        group = SGroupBox("Audio Controls")
        group_layout = QVBoxLayout(group)
        
        vol_layout = QHBoxLayout()
        vol_layout.addWidget(QLabel("Volume:"))
        self.sl_volume, self.lb_volume = create_slider(0, 100, 80, "80%")
        self.sl_volume.setToolTip("Audio volume (0-100%)")
        self.sl_volume.valueChanged.connect(lambda v: (self.lb_volume.setText(f"{v}%"), self.volume_changed.emit(v / 100.0)))
        vol_layout.addWidget(self.sl_volume)
        vol_layout.addWidget(self.lb_volume)
        group_layout.addLayout(vol_layout)
        
        self.loop_checkbox = QCheckBox("Loop Playback")
        self.loop_checkbox.setStyleSheet(f"color:{TEXT_C};font-size:9px;")
        self.loop_checkbox.setToolTip("Loop audio continuously")
        group_layout.addWidget(self.loop_checkbox)
        
        self.btn_compare = create_styled_button("⊕ Compare Mode", "#6666aa")
        self.btn_compare.setToolTip("Compare two selected calls (C)")
        group_layout.addWidget(self.btn_compare)
        
        parent_layout.addWidget(group)
    
    def _build_action_buttons(self, parent_layout):
        btn_regen = create_styled_button("⟳  REGENERATE", "#ff3366")
        btn_regen.setToolTip("Generate new dataset with variations (R)")
        btn_regen.clicked.connect(self.regenerate_requested.emit)
        parent_layout.addWidget(btn_regen)
        
        btn_reproj = create_styled_button("◈  REPROJECT", "#00ff88")
        btn_reproj.setToolTip("Recalculate UMAP projection (P)")
        btn_reproj.clicked.connect(self.reproject_requested.emit)
        parent_layout.addWidget(btn_reproj)
    
    def _build_export_section(self, parent_layout):
        group = SGroupBox("Export")
        group_layout = QVBoxLayout(group)
        
        for text, color in [("Save PNG", "#3399ff"), ("Save CSV", "#00ff88"), ("Save NPY", "#ffaa00"), ("Save WAV", "#ff3366")]:
            btn = create_styled_button(text, color, small=True)
            btn.export_type = text
            btn.setToolTip(f"Export as {text.split()[-1]}")
            group_layout.addWidget(btn)
        
        parent_layout.addWidget(group)
        self.export_group = group
    
    def _on_species_changed(self):
        selected = [i for i, cb in enumerate(self.species_checkboxes) if cb.isChecked()]
        logger.debug(f"Species filter: {selected}")
        self.species_changed.emit(selected)
    
    def _on_call_changed(self):
        selected = [i for i, cb in enumerate(self.call_checkboxes) if cb.isChecked()]
        logger.debug(f"Call type filter: {selected}")
        self.call_filter_changed.emit(selected)
    
    def _apply_preset(self, name: str):
        if name in UMAP_PRESETS:
            neighbors, min_dist, pca_dims = UMAP_PRESETS[name]
            self.sl_neighbors.setValue(neighbors)
            self.sl_min_dist.setValue(int(min_dist * 100))
            self.sl_pca_dims.setValue(pca_dims)
            logger.info(f"Applied preset: {name}")
    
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
    pause_requested = Signal()
    clear_comparison_requested = Signal()
    
    def __init__(self):
        super().__init__()
        logger.debug("Initializing InfoPanel")
        self.setWidgetResizable(True)
        self.setFixedWidth(220)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        
        widget = QWidget()
        self.setWidget(widget)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        
        self._build_playback_section(layout)
        self._build_legend_section(layout)
        self._build_selection_section(layout)
        self._build_comparison_section(layout)
        self._build_methodology_section(layout)
        self._build_stats_section(layout)
        self._build_shortcuts_section(layout)
        
        from pipeline import HAS_UMAP
        backend_label = QLabel(f"Projection: {'UMAP' if HAS_UMAP else 't-SNE (fallback)'}")
        backend_label.setStyleSheet(f"color:{DIM_C};font-size:7px;font-style:italic;")
        layout.addWidget(backend_label)
        layout.addStretch()
        logger.debug("InfoPanel initialized")
    
    def _build_playback_section(self, parent_layout):
        group = SGroupBox("Playback")
        group_layout = QVBoxLayout(group)
        
        self.btn_play_audio = create_styled_button("🔊  Play Selected", "#ffaa00")
        self.btn_play_audio.setToolTip("Play audio for selected point (Enter)")
        self.btn_play_audio.clicked.connect(self.play_audio_requested.emit)
        group_layout.addWidget(self.btn_play_audio)
        
        self.btn_pause = create_styled_button("⏸  Pause", "#888888")
        self.btn_pause.setToolTip("Pause/resume playback")
        self.btn_pause.clicked.connect(self.pause_requested.emit)
        group_layout.addWidget(self.btn_pause)
        
        status_text = "✓ ready" if AUDIO_AVAILABLE else "✗ unavailable"
        self.audio_status = QLabel(f"Audio: {status_text}")
        self.audio_status.setStyleSheet(f"color:{DIM_C};font-size:7px;")
        group_layout.addWidget(self.audio_status)
        
        self.playback_indicator = QLabel("")
        self.playback_indicator.setStyleSheet(f"color:#ffaa00;font-size:8px;font-weight:bold;")
        self.playback_indicator.setWordWrap(True)
        group_layout.addWidget(self.playback_indicator)
        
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
    
    def _build_comparison_section(self, parent_layout):
        group = SGroupBox("Comparison")
        group_layout = QVBoxLayout(group)
        self.comparison_info = QLabel("Disabled")
        self.comparison_info.setWordWrap(True)
        self.comparison_info.setStyleSheet(f"color:{DIM_C};font-size:8px;font-style:italic;")
        group_layout.addWidget(self.comparison_info)
        self.btn_clear_comparison = create_styled_button("Clear Comparison", DIM_C, small=True)
        group_layout.addWidget(self.btn_clear_comparison)
        parent_layout.addWidget(group)
        self.btn_clear_comparison.clicked.connect(self.clear_comparison_requested.emit)
    
    def _build_methodology_section(self, parent_layout):
        group = SGroupBox("Methodology")
        group_layout = QVBoxLayout(group)
        for step in ["① Acoustic analysis of song", "② 40-band Mel filterbank", "③ 13 MFCCs + 5 spectral desc.", "④ PCA dimensionality reduction", "⑤ UMAP → 3D manifold", "", "Distances = timbral similarity", "Paths = signal evolution"]:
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
    
    def _build_shortcuts_section(self, parent_layout):
        group = SGroupBox("Shortcuts")
        group_layout = QVBoxLayout(group)
        for s in ["Space: Play/Pause", "Enter: Play selected", "R: Regenerate", "P: Reproject", "C: Toggle compare", "Esc: Stop", "S: Save PNG", "W: Save WAV", "?: This help"]:
            label = QLabel(s)
            label.setStyleSheet(f"color:{DIM_C};font-size:7px;")
            group_layout.addWidget(label)
        parent_layout.addWidget(group)
    
    def update_playback_state(self, is_playing: bool, duration: float = 0) -> None:
        if is_playing:
            self.btn_play_audio.setText("🔊  Playing...")
            self.btn_play_audio.setStyleSheet(f"QPushButton{{background:#ffaa0022;color:#ffaa00;border:1px solid #ffaa00;border-radius:4px;padding:8px;font-size:10px;font-weight:bold;}}")
            self.playback_indicator.setText(f"▶ {duration*1000:.0f}ms")
        else:
            self.btn_play_audio.setText("🔊  Play Selected")
            self.btn_play_audio.setStyleSheet(f"QPushButton{{background:#1a1a2e;color:#ffaa00;border:1px solid #ffaa0044;border-radius:4px;padding:8px;font-size:10px;font-weight:bold;letter-spacing:1px;}}QPushButton:hover{{border-color:#ffaa0088;}}QPushButton:pressed{{background:#ffaa0022;}}")
            self.playback_indicator.setText("■ stopped")
            self.playback_indicator.setStyleSheet(f"color:{DIM_C};font-size:7px;")
    
    def update_stats(self, n_points: int, n_calls: int, n_species: int, pca_variance: float, n_clusters: int = -1):
        text = f"Points: {n_points}\nCalls: {n_calls}\nSpecies: {n_species}\nPCA var: {pca_variance:.1f}%"
        if n_clusters >= 0:
            text += f"\nClusters: {n_clusters}"
        self.stats_label.setText(text)
    
    def show_point_info(self, idx: int, sp_id: int, ct_id: int, features: np.ndarray):
        if idx < 0:
            self.selection_info.setText("Click a point to inspect")
            return
        
        feature_names = ["Centroid", "Spread", "Flux", "Rolloff", "Flatness"] + [f"MFCC-{i}" for i in range(1, 14)]
        color = CALL_COLORS[CALL_TYPES[ct_id]]
        lines = [f"<b style='color:{color}'>{SPECIES[sp_id]['name']}</b>", f"<span style='color:{color}'>{CALL_LABELS[CALL_TYPES[ct_id]]}</span>", f"Point #{idx}", ""]
        for i, name in enumerate(feature_names[:8]):
            if i < len(features):
                lines.append(f"{name}: {features[i]:.2f}")
        if len(features) > 8:
            lines.append(f"… +{len(features) - 8} more")
        self.selection_info.setText("<br>".join(lines))
    
    def set_comparison_info(self, point_a: dict, point_b: dict = None):
        if point_a is None:
            self.comparison_info.setText("Disabled")
            self.comparison_info.setStyleSheet(f"color:{DIM_C};font-size:8px;font-style:italic;")
            return
        self.comparison_info.setStyleSheet(f"color:{TEXT_C};font-size:8px;")
        if point_b is None:
            self.comparison_info.setText(f"<b>A:</b> {point_a['name']}<br><i>Select second point...</i>")
        else:
            self.comparison_info.setText(f"<b>A:</b> {point_a['name']}<br><b>B:</b> {point_b['name']}")


# ═══════════════════════════════════════════════════════════════
# Bottom Tab Panel
# ═══════════════════════════════════════════════════════════════
class BottomTabs(QWidget):
    """Tabbed panel for analysis views."""
    
    spectrogram_requested = Signal(int, int)
    
    def __init__(self):
        super().__init__()
        self.setFixedHeight(260)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(0)
        
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet(f"QTabWidget::pane{{border:1px solid {EDGE_C};background:{BG};border-radius:4px;}}QTabBar::tab{{background:#12121e;color:{DIM_C};padding:5px 12px;border:1px solid {EDGE_C};border-bottom:none;border-radius:4px 4px 0 0;font-size:8px;margin-right:2px;}}QTabBar::tab:selected{{background:{BG};color:{TEXT_C};}}")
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
        view_btn.clicked.connect(lambda: self.spectrogram_requested.emit(self.species_combo.currentIndex(), self.call_combo.currentIndex()))
        selector_layout.addWidget(view_btn)
        selector_layout.addStretch()
        
        tab_layout.addWidget(selector_group, 1)
        self.tabs.addTab(tab_widget, "🎵 Audio")
    
    def _build_features_tab(self):
        self.feature_canvas = FeatureCanvas()
        self.tabs.addTab(self.feature_canvas, "📊 Features")
    
    def _build_2d_views_tab(self):
        self.view_2d_canvas = View2DCanvas()
        self.tabs.addTab(self.view_2d_canvas, "📐 2D Views")
    
    def _build_pca_tab(self):
        self.scree_canvas = ScreeCanvas()
        self.tabs.addTab(self.scree_canvas, "📉 PCA")
    
    def _build_distances_tab(self):
        tab_widget = QWidget()
        tab_layout = QHBoxLayout(tab_widget)
        tab_layout.setContentsMargins(4, 4, 4, 4)
        
        self.heatmap_canvas = HeatmapCanvas()
        tab_layout.addWidget(self.heatmap_canvas, 2)
        
        self.correlation_canvas = CorrelationCanvas()
        tab_layout.addWidget(self.correlation_canvas, 3)
        
        self.tabs.addTab(tab_widget, "🔗 Distances")


# ═══════════════════════════════════════════════════════════════
# Main Window
# ═══════════════════════════════════════════════════════════════
class MainWindow(QMainWindow):
    """Main application window."""
    
    def __init__(self):
        super().__init__()
        logger.info("=" * 60)
        logger.info("ACOUSTIC MANIFOLD EXPLORER v2.0 Starting")
        logger.info("=" * 60)
        
        self.setWindowTitle("Acoustic Manifold Explorer v2.0")
        self.setMinimumSize(1200, 800)
        
        self.pipeline = AcousticPipeline(sr=SAMPLE_RATE)
        self.audio_engine = AudioEngine(sr=SAMPLE_RATE, parent=self)
        
        self.highlight_idx = -1
        self.anim_time = 0
        self.is_animating = False
        self._last_played_key = None
        self._comparison_mode = False
        self._comparison_point_a = None
        self._comparison_point_b = None
        
        self.anim_timer = QTimer()
        self.anim_timer.setInterval(60)
        self.anim_timer.timeout.connect(self._animation_step)
        
        self._build_ui()
        self._apply_style()
        self._connect_signals()
        self._setup_shortcuts()
        
        logger.info("UI initialized, generating initial dataset...")
        QTimer.singleShot(100, self._regenerate)
    
    def _build_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        self._build_header(main_layout)
        
        content_layout = QHBoxLayout()
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)
        
        self.control_panel = ControlPanel()
        content_layout.addWidget(self.control_panel)
        
        center_layout = QVBoxLayout()
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)
        
        self.manifold_canvas = ManifoldCanvas()
        center_layout.addWidget(self.manifold_canvas, 1)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedHeight(3)
        self.progress_bar.setStyleSheet(f"QProgressBar{{background:transparent;border:none;}}QProgressBar::chunk{{background:#ffaa00;}}")
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)
        center_layout.addWidget(self.progress_bar)
        
        self.bottom_tabs = BottomTabs()
        center_layout.addWidget(self.bottom_tabs)
        
        content_layout.addLayout(center_layout, 1)
        
        self.info_panel = InfoPanel()
        content_layout.addWidget(self.info_panel)
        
        main_layout.addLayout(content_layout, 1)
        
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.setStyleSheet(f"color:{DIM_C};font-size:8px;")
    
    def _build_header(self, parent_layout):
        header = QWidget()
        header.setFixedHeight(48)
        header.setStyleSheet(f"background:{PANEL_BG};border-bottom:1px solid {EDGE_C};")
        
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(16, 0, 16, 0)
        
        title = QLabel("ACOUSTIC MANIFOLD EXPLORER")
        title.setStyleSheet(f"color:#ccccee;font-size:14px;font-weight:bold;letter-spacing:3px;")
        header_layout.addWidget(title)
        
        self.header_audio_indicator = QLabel("")
        self.header_audio_indicator.setStyleSheet(f"color:#ffaa00;font-size:10px;")
        header_layout.addWidget(self.header_audio_indicator)
        
        self.header_compare_indicator = QLabel("")
        self.header_compare_indicator.setStyleSheet(f"color:#6666aa;font-size:10px;")
        header_layout.addWidget(self.header_compare_indicator)
        
        subtitle = QLabel("Spatial reconstruction of avian frequency")
        subtitle.setStyleSheet(f"color:{DIM_C};font-size:9px;font-style:italic;")
        header_layout.addStretch()
        header_layout.addWidget(subtitle)
        
        parent_layout.addWidget(header)
    
    def _apply_style(self):
        self.setStyleSheet(f"QMainWindow{{background:{BG};}}QWidget{{background:{BG};}}QScrollArea{{border:none;}}QSlider::groove:horizontal{{background:#1a1a2e;height:4px;border-radius:2px;}}QSlider::handle:horizontal{{background:{SUBTITLE_C};width:12px;height:12px;margin:-4px 0;border-radius:6px;}}QSlider::handle:horizontal:hover{{background:{TEXT_C};}}")
    
    def _setup_shortcuts(self):
        logger.debug("Setting up keyboard shortcuts")
        for key_seq, callback in [(QKeySequence(Qt.Key.Key_Space), self._toggle_play_pause), (QKeySequence(Qt.Key.Key_Return), self._play_selected_audio), (QKeySequence(Qt.Key.Key_R), self._regenerate), (QKeySequence(Qt.Key.Key_P), self._reproject), (QKeySequence(Qt.Key.Key_C), self._toggle_comparison_mode), (QKeySequence(Qt.Key.Key_Escape), self._stop_all), (QKeySequence(Qt.Key.Key_S), lambda: self._export("Save PNG")), (QKeySequence(Qt.Key.Key_W), lambda: self._export_wav()), (QKeySequence(Qt.Key.Key_Question), self._show_help)]:
            shortcut = QShortcut(key_seq, self)
            shortcut.activated.connect(callback)
    
    def _connect_signals(self):
        logger.debug("Connecting signals")
        
        self.control_panel.regenerate_requested.connect(self._regenerate)
        self.control_panel.reproject_requested.connect(self._reproject)
        self.control_panel.params_changed.connect(self._update_display)
        self.control_panel.play_clicked.connect(self._start_animation)
        self.control_panel.stop_clicked.connect(self._stop_animation)
        self.control_panel.volume_changed.connect(lambda v: setattr(self.audio_engine, 'volume', v))
        self.control_panel.loop_checkbox.stateChanged.connect(lambda s: setattr(self.audio_engine, 'loop', bool(s)))
        self.control_panel.btn_compare.clicked.connect(self._toggle_comparison_mode)
        
        self.manifold_canvas.point_selected.connect(self._on_point_selected)
        self.manifold_canvas.pipeline = self.pipeline
        self.bottom_tabs.view_2d_canvas.point_selected.connect(self._on_point_selected)
        self.bottom_tabs.spectrogram_requested.connect(self._show_spectrogram)
        
        self.info_panel.play_audio_requested.connect(self._play_selected_audio)
        self.info_panel.pause_requested.connect(self.audio_engine.toggle_pause)
        self.info_panel.clear_comparison_requested.connect(self._clear_comparison)
        
        self.audio_engine.playback_started.connect(self._on_playback_started)
        self.audio_engine.playback_progress.connect(self._on_playback_progress)
        self.audio_engine.playback_finished.connect(self._on_playback_finished)
        self.audio_engine.playback_state_changed.connect(self._on_playback_state_changed)
        self.audio_engine.audio_level.connect(self._on_audio_level)
        
        self.bottom_tabs.audio_canvas.seek_requested.connect(self.audio_engine.seek)
        
        # Export buttons
        for btn in self.control_panel.export_group.findChildren(QPushButton):
            if hasattr(btn, 'export_type'):
                btn.clicked.connect(lambda checked, t=btn.export_type: self._export(t))
    
    def _toggle_play_pause(self):
        if self.audio_engine.is_playing:
            self.audio_engine.toggle_pause()
        elif self.is_animating:
            self._stop_animation()
        else:
            self._play_selected_audio()
    
    def _toggle_comparison_mode(self):
        self._comparison_mode = not self._comparison_mode
        self._comparison_point_a = None
        self._comparison_point_b = None
        
        if self._comparison_mode:
            logger.info("Comparison mode ENABLED")
            self.header_compare_indicator.setText("⊕ COMPARE MODE")
            self.info_panel.set_comparison_info(None)
            self.status_bar.showMessage("Comparison mode: select first point")
        else:
            logger.info("Comparison mode DISABLED")
            self.header_compare_indicator.setText("")
            self.info_panel.set_comparison_info(None)
            self.bottom_tabs.audio_canvas.clear_comparison()
            self.status_bar.showMessage("Comparison mode disabled")
    
    def _clear_comparison(self):
        self._comparison_point_a = None
        self._comparison_point_b = None
        self.info_panel.set_comparison_info(None)
        self.bottom_tabs.audio_canvas.clear_comparison()
        if self._comparison_mode:
            self.status_bar.showMessage("Comparison mode: select first point")
    
    def _stop_all(self):
        self._stop_animation()
        self.audio_engine.stop()
        if self._comparison_mode:
            self._toggle_comparison_mode()
    
    def _show_help(self):
        help_text = "<h3>Keyboard Shortcuts</h3><table><tr><td><b>Space</b></td><td>Play/Pause audio or toggle animation</td></tr><tr><td><b>Enter</b></td><td>Play audio for selected point</td></tr><tr><td><b>R</b></td><td>Regenerate dataset</td></tr><tr><td><b>P</b></td><td>Reproject (recalculate UMAP)</td></tr><tr><td><b>C</b></td><td>Toggle comparison mode</td></tr><tr><td><b>Esc</b></td><td>Stop all playback/animation</td></tr><tr><td><b>S</b></td><td>Save manifold as PNG</td></tr><tr><td><b>W</b></td><td>Save audio as WAV</td></tr></table>"
        msg = QMessageBox(self)
        msg.setWindowTitle("Help - Keyboard Shortcuts")
        msg.setTextFormat(Qt.TextFormat.RichText)
        msg.setText(help_text)
        msg.setStyleSheet(f"background:{BG};color:{TEXT_C};")
        msg.exec()
    
    def _regenerate(self):
        self.status_bar.showMessage("Generating dataset...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(10)
        QApplication.processEvents()
        
        species_indices = [i for i, cb in enumerate(self.control_panel.species_checkboxes) if cb.isChecked()]
        if not species_indices:
            self.status_bar.showMessage("No species selected")
            self.progress_bar.setVisible(False)
            return
        
        logger.info(f"Regenerating dataset with species: {species_indices}")
        self.progress_bar.setValue(30)
        self.pipeline.generate_dataset(species_indices)
        self.progress_bar.setValue(60)
        self._reproject()
        self.progress_bar.setValue(100)
        self.status_bar.showMessage(f"Generated {self.pipeline.n_generated_calls} calls, {len(self.pipeline.raw_features)} feature vectors")
        logger.info(f"Dataset generated: {self.pipeline.n_generated_calls} calls, {len(self.pipeline.raw_features)} feature vectors")
        QTimer.singleShot(500, lambda: self.progress_bar.setVisible(False))
    
    def _reproject(self):
        if self.pipeline.raw_features is None or len(self.pipeline.raw_features) == 0:
            return
        
        self.status_bar.showMessage("Computing projection...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(20)
        QApplication.processEvents()
        
        params = self.control_panel.get_params()
        logger.info(f"Reprojecting: neighbors={params['n_neighbors']}, min_dist={params['min_dist']:.2f}, pca_dims={params['pca_dims']}")
        self.progress_bar.setValue(50)
        self.pipeline.project(n_neighbors=params["n_neighbors"], min_dist=params["min_dist"], pca_dims=params["pca_dims"])
        self.progress_bar.setValue(90)
        self._update_all_views()
        self.progress_bar.setValue(100)
        self.status_bar.showMessage("Projection complete")
        logger.info("Projection complete")
        QTimer.singleShot(500, lambda: self.progress_bar.setVisible(False))
    
    def _update_display(self):
        self._update_all_views()
    
    def _update_all_views(self):
        if self.pipeline.projected_3d is None:
            return
        
        params = self.control_panel.get_params()
        species_filter = [i for i, cb in enumerate(self.control_panel.species_checkboxes) if cb.isChecked()] or None
        call_filter = [i for i, cb in enumerate(self.control_panel.call_checkboxes) if cb.isChecked()] or None
        time_frac = self.control_panel.get_time_frac()
        
        cluster_labels = None
        if params["show_clusters"]:
            cluster_labels = self.pipeline.compute_clusters(params["cluster_eps"])
        
        self.manifold_canvas.update_plot(self.pipeline.projected_3d, self.pipeline.call_type_ids, self.pipeline.species_ids, paths=self.pipeline.path_indices, show_paths=params["show_paths"], hl_sp=species_filter, hl_ct=call_filter, time_frac=time_frac, show_clusters=params["show_clusters"], cluster_labels=cluster_labels, highlight_idx=self.highlight_idx)
        self.bottom_tabs.view_2d_canvas.update_plot(self.pipeline.projected_3d, self.pipeline.call_type_ids, self.pipeline.species_ids, hl_sp=species_filter, hl_ct=call_filter, highlight_idx=self.highlight_idx)
        
        if self.pipeline.scaled_features is not None:
            self.bottom_tabs.feature_canvas.update_plot(self.pipeline.scaled_features, self.pipeline.call_type_ids)
        
        var_ratio, cum_var = self.pipeline.get_pca_variance()
        self.bottom_tabs.scree_canvas.update_plot(var_ratio, cum_var)
        self.bottom_tabs.heatmap_canvas.update_plot(self.pipeline.get_call_distances())
        corr, names = self.pipeline.get_feature_correlation()
        self.bottom_tabs.correlation_canvas.update_plot(corr, names)
        
        self.info_panel.update_stats(n_points=len(self.pipeline.raw_features), n_calls=self.pipeline.n_generated_calls, n_species=len(set(self.pipeline.species_ids)), pca_variance=self.pipeline.get_total_pca_variance(), n_clusters=self.pipeline.get_n_clusters() if params["show_clusters"] else -1)
    
    def _on_point_selected(self, idx: int):
        if idx < 0 or idx >= len(self.pipeline.raw_features):
            return
        
        self.highlight_idx = idx
        sp_id = self.pipeline.species_ids[idx]
        ct_id = self.pipeline.call_type_ids[idx]
        features = self.pipeline.scaled_features[idx]
        
        point_name = f"{SPECIES[sp_id]['name']} – {CALL_LABELS[CALL_TYPES[ct_id]]}"
        logger.info(f"Selected point #{idx}: {point_name}")
        self.info_panel.show_point_info(idx, sp_id, ct_id, features)
        
        if self._comparison_mode:
            self._handle_comparison_selection(idx, sp_id, ct_id)
        else:
            self._show_spectrogram_for_point(sp_id, ct_id)
        
        self.bottom_tabs.feature_canvas.set_highlight(ct_id)
        self._update_all_views()
        self.status_bar.showMessage(f"Selected: {point_name} (Point #{idx})")
    
    def _handle_comparison_selection(self, idx: int, sp_id: int, ct_id: int):
        point_info = {'idx': idx, 'sp_id': sp_id, 'ct_id': ct_id, 'name': f"{SPECIES[sp_id]['name']} – {CALL_LABELS[CALL_TYPES[ct_id]]}"}
        
        if self._comparison_point_a is None:
            self._comparison_point_a = point_info
            self.info_panel.set_comparison_info(point_a=point_info)
            self.status_bar.showMessage(f"Comparison A: {point_info['name']} - select B")
        elif self._comparison_point_b is None:
            self._comparison_point_b = point_info
            self.info_panel.set_comparison_info(point_a=self._comparison_point_a, point_b=self._comparison_point_b)
            self.status_bar.showMessage(f"Comparing: {self._comparison_point_a['name']} vs {self._comparison_point_b['name']}")
            self._show_comparison()
        else:
            self._comparison_point_a = point_info
            self._comparison_point_b = None
            self.info_panel.set_comparison_info(point_a=point_info)
            self.bottom_tabs.audio_canvas.clear_comparison()
            self.status_bar.showMessage(f"Comparison A: {point_info['name']} - select B")
    
    def _show_comparison(self):
        if self._comparison_point_a is None or self._comparison_point_b is None:
            return
        
        key_a = (self._comparison_point_a['sp_id'], self._comparison_point_a['ct_id'])
        key_b = (self._comparison_point_b['sp_id'], self._comparison_point_b['ct_id'])
        
        if key_a in self.pipeline.spectrograms and key_b in self.pipeline.spectrograms:
            audio_a, sr_a = self.pipeline.spectrograms[key_a]
            audio_b, sr_b = self.pipeline.spectrograms[key_b]
            self.bottom_tabs.audio_canvas.set_comparison(audio_b, sr_b, self._comparison_point_b['name'])
            self.bottom_tabs.audio_canvas.update_plot(audio_a, sr_a, self._comparison_point_a['name'])
            self.bottom_tabs.tabs.setCurrentIndex(0)
    
    def _show_spectrogram_for_point(self, sp_id: int, ct_id: int):
        key = (sp_id, ct_id)
        if key in self.pipeline.spectrograms:
            audio, sr = self.pipeline.spectrograms[key]
            title = f"{SPECIES[sp_id]['name']} – {CALL_LABELS[CALL_TYPES[ct_id]]}"
            self.audio_engine.stop()
            self.bottom_tabs.audio_canvas.update_plot(audio, sr, title)
            self.bottom_tabs.tabs.setCurrentIndex(0)
            self._last_played_key = key
    
    def _show_spectrogram(self, sp_idx: int, ct_idx: int):
        key = (sp_idx, ct_idx)
        if key in self.pipeline.spectrograms:
            audio, sr = self.pipeline.spectrograms[key]
            title = f"{SPECIES[sp_idx]['name']} – {CALL_LABELS[CALL_TYPES[ct_idx]]}"
            self.audio_engine.stop()
            self.bottom_tabs.audio_canvas.update_plot(audio, sr, title)
            self._last_played_key = key
    
    def _play_selected_audio(self):
        if self.highlight_idx < 0:
            self.status_bar.showMessage("No point selected – click on the manifold first")
            return
        
        sp_id = self.pipeline.species_ids[self.highlight_idx]
        ct_id = self.pipeline.call_type_ids[self.highlight_idx]
        key = (sp_id, ct_id)
        
        if key in self.pipeline.spectrograms:
            audio, _ = self.pipeline.spectrograms[key]
            if self._last_played_key != key:
                self._show_spectrogram_for_point(sp_id, ct_id)
            self.audio_engine.play(audio)
    
    def _on_playback_started(self, duration: float):
        self.info_panel.update_playback_state(True, duration)
        self.header_audio_indicator.setText("🔊 PLAYING")
        self.status_bar.showMessage(f"Playing audio ({duration*1000:.0f}ms)")
        self.bottom_tabs.tabs.setCurrentIndex(0)
    
    def _on_playback_progress(self, progress: float):
        self.bottom_tabs.audio_canvas.update_playback_position(progress)
    
    def _on_playback_finished(self):
        self._update_playback_ui_stopped()
    
    def _on_playback_state_changed(self, is_playing: bool):
        if not is_playing:
            self._update_playback_ui_stopped()
    
    def _update_playback_ui_stopped(self):
        self.info_panel.update_playback_state(False)
        self.header_audio_indicator.setText("")
        self.bottom_tabs.audio_canvas.update_playback_position(-1)
    
    def _on_audio_level(self, rms: float, peak: float):
        self.bottom_tabs.audio_canvas.update_level(rms, peak)
    
    def _start_animation(self):
        if self.pipeline.projected_3d is None:
            return
        self.is_animating = True
        self.anim_time = 0
        self.anim_timer.start()
        logger.info("Animation started")
    
    def _stop_animation(self):
        self.is_animating = False
        self.anim_timer.stop()
        self.control_panel.sl_time.setValue(100)
        logger.info("Animation stopped")
    
    def _animation_step(self):
        speed = self.control_panel.get_params()["anim_speed"]
        self.anim_time += speed * 0.01
        if self.anim_time >= 1.0:
            self.anim_time = 0.0
        self.control_panel.sl_time.blockSignals(True)
        self.control_panel.sl_time.setValue(int(self.anim_time * 100))
        self.control_panel.sl_time.blockSignals(False)
        self.control_panel.lb_time.setText(f"{int(self.anim_time * 100)}%")
        self._update_all_views()
    
    def _export(self, export_type: str):
        if export_type == "Save PNG":
            path, _ = QFileDialog.getSaveFileName(self, "Save PNG", "manifold.png", "PNG (*.png)")
            if path:
                self.manifold_canvas.fig.savefig(path, dpi=150, facecolor=BG, edgecolor='none')
                self.status_bar.showMessage(f"Saved: {path}")
        elif export_type == "Save CSV":
            if self.pipeline.projected_3d is not None:
                path, _ = QFileDialog.getSaveFileName(self, "Save CSV", "features.csv", "CSV (*.csv)")
                if path:
                    with open(path, 'w', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow(["x", "y", "z", "species_id", "call_type_id", "label"])
                        for i, (coords, label) in enumerate(zip(self.pipeline.projected_3d, self.pipeline.labels)):
                            writer.writerow([*coords, self.pipeline.species_ids[i], self.pipeline.call_type_ids[i], label])
                    self.status_bar.showMessage(f"Saved: {path}")
        elif export_type == "Save NPY":
            if self.pipeline.projected_3d is not None:
                path, _ = QFileDialog.getSaveFileName(self, "Save NPY", "projection.npy", "NumPy (*.npy)")
                if path:
                    np.save(path, self.pipeline.projected_3d)
                    self.status_bar.showMessage(f"Saved: {path}")
        elif export_type == "Save WAV":
            if self.highlight_idx >= 0:
                sp_id = self.pipeline.species_ids[self.highlight_idx]
                ct_id = self.pipeline.call_type_ids[self.highlight_idx]
                key = (sp_id, ct_id)
                if key in self.pipeline.spectrograms:
                    audio, _ = self.pipeline.spectrograms[key]
                    path, _ = QFileDialog.getSaveFileName(self, "Save WAV", "call.wav", "WAV (*.wav)")
                    if path:
                        with open(path, 'wb') as f:
                            f.write(self.audio_engine.get_audio_as_wav_bytes(audio))
                        self.status_bar.showMessage(f"Saved: {path}")
    
    def _export_wav(self):
        self._export("Save WAV")
    
    def closeEvent(self, event):
        self.audio_engine.cleanup()
        super().closeEvent(event)