#!/usr/bin/env python3
"""
Acoustic Manifold Explorer v2.0
Spatial reconstruction of avian frequency — Methodology after Lucio Arese

Features:
  • Synthetic bird song generation (4 species × 4 call types)
  • 40-band MFCC + spectral feature extraction
  • PCA → UMAP dimensionality reduction
  • Interactive 3D manifold with click-to-inspect + glow
  • Temporal scrubber & animation through manifold paths
  • Audio playback of synthetic calls
  • DBSCAN cluster analysis overlay
  • PCA variance scree plot
  • Inter-type centroid distance heatmap
  • Feature correlation matrix
  • 2D projection views (XY / XZ / YZ) with hover tooltips
  • Spectrogram + waveform display
  • Data export (PNG / CSV / NPY)
  • UMAP parameter presets
"""

import sys, os, csv, io, wave, math
import numpy as np
from scipy import signal as scipy_signal
from scipy.fftpack import dct
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.metrics import pairwise_distances

try:
    from umap import UMAP
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D, proj3d  # noqa: F401
import matplotlib.colors as mcolors

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QFormLayout, QGroupBox, QLabel, QCheckBox, QSlider, QPushButton,
    QComboBox, QStatusBar, QTabWidget, QFileDialog, QScrollArea,
    QSizePolicy, QFrame, QSpacerItem,
)
from PySide6.QtCore import Qt, QTimer, Signal, QByteArray, QIODevice, QBuffer
from PySide6.QtGui import QPalette, QColor

try:
    from PySide6.QtMultimedia import QAudioSink, QAudioFormat, QMediaDevices
    HAS_AUDIO = True
except ImportError:
    HAS_AUDIO = False

# ═══════════════════════════════════════════════════════════════
# Theme Constants
# ═══════════════════════════════════════════════════════════════
BG          = "#0a0a12"
PANEL_BG    = "#0e0e18"
GRID_C      = "#333355"
LABEL_C     = "#666680"
SUBTITLE_C  = "#8888aa"
TEXT_C      = "#aaaacc"
DIM_C       = "#555570"
EDGE_C      = "#1a1a2e"
ACCENT      = "#6666aa"

CALL_TYPES  = ["rattle", "trill", "whistle", "complex"]
CALL_COLORS = {"rattle": "#ff3366", "trill": "#00ff88",
               "whistle": "#3399ff", "complex": "#ffaa00"}
CALL_LABELS = {"rattle": "Rattle", "trill": "Trill",
               "whistle": "Whistle", "complex": "Complex Song"}
CALL_DESC   = {
    "rattle":  "Dense pulses → tight clusters",
    "trill":   "Rapid FM → elongated structures",
    "whistle": "Tone sweeps → smooth arcs",
    "complex": "Combined → bridging paths",
}

SPECIES = [
    {"name": "Song Sparrow", "latin": "Melospiza melodia",
     "p": {"base_freq":3200,"f_start":2800,"f_end":5200,"f_low":2400,
           "f_high":4800,"trill_rate":28,"rattle_rate":45,
           "dist":[.25,.30,.20,.25]}},
    {"name": "Wood Thrush", "latin": "Hylocichla mustelina",
     "p": {"base_freq":2800,"f_start":2200,"f_end":6000,"f_low":2000,
           "f_high":5000,"trill_rate":18,"rattle_rate":35,
           "dist":[.10,.15,.50,.25]}},
    {"name": "Chickadee", "latin": "Poecile atricapillus",
     "p": {"base_freq":4500,"f_start":3500,"f_end":7000,"f_low":3500,
           "f_high":6500,"trill_rate":35,"rattle_rate":50,
           "dist":[.20,.40,.15,.25]}},
    {"name": "Common Raven", "latin": "Corvus corax",
     "p": {"base_freq":1800,"f_start":1200,"f_end":3500,"f_low":1000,
           "f_high":2800,"trill_rate":12,"rattle_rate":25,
           "dist":[.40,.10,.15,.35]}},
]

UMAP_PRESETS = {
    "Default":       (15, 0.10, 10),
    "Tight Clusters":(5,  0.00,  8),
    "Smooth Flow":   (30, 0.30, 12),
    "Fine Structure":(8,  0.05, 10),
    "Global View":   (50, 0.50, 15),
}

# ═══════════════════════════════════════════════════════════════
# Audio Processing
# ═══════════════════════════════════════════════════════════════
def hz_to_mel(h): return 2595.0 * np.log10(1.0 + h / 700.0)
def mel_to_hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

def create_mel_filterbank(n_fft, sr, n_mels=40, fmin=500.0, fmax=None):
    fmax = fmax or sr / 2.0
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    nf = n_fft // 2 + 1
    fb = np.zeros((n_mels, nf))
    for i in range(n_mels):
        l, c, r = max(bins[i], 0), max(bins[i+1], 0), min(bins[i+2], nf-1)
        if c > l:
            for j in range(l, c+1): fb[i, j] = (j - l) / max(c - l, 1)
        if r > c:
            for j in range(c, r+1): fb[i, j] = (r - j) / max(r - c, 1)
    return fb

def compute_frame_features(frame, n_fft, sr, mel_fb, prev_mag=None):
    w = frame * np.hanning(len(frame))
    mag = np.abs(np.fft.rfft(w, n=n_fft))
    pwr = mag ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    total = np.sum(mag) + 1e-10
    centroid = np.sum(mag * freqs) / total
    spread = np.sqrt(np.sum(mag * (freqs - centroid)**2) / total)
    flux = np.sqrt(np.sum((mag - prev_mag)**2)) if prev_mag is not None else 0.0
    cs = np.cumsum(pwr)
    ri = np.searchsorted(cs, 0.85 * cs[-1])
    rolloff = freqs[min(ri, len(freqs)-1)]
    gm = np.exp(np.mean(np.log(pwr + 1e-10)))
    flat = gm / (np.mean(pwr) + 1e-10)
    mel_s = np.log(np.dot(pwr, mel_fb.T) + 1e-10)
    mfccs = dct(mel_s, type=2, axis=0, norm="ortho")[:13].flatten()
    feat = np.concatenate([[centroid, spread, flux, rolloff, flat], mfccs])
    return feat, mag

def extract_features(audio, sr, n_mels=40):
    n_fft, hop = 512, 128
    fb = create_mel_filterbank(n_fft, sr, n_mels, 500, sr/2)
    feats, prev = [], None
    for i in range(0, len(audio) - n_fft, hop):
        f = audio[i:i+n_fft]
        if len(f) < n_fft: f = np.pad(f, (0, n_fft - len(f)))
        feat, prev = compute_frame_features(f, n_fft, sr, fb, prev)
        feats.append(feat)
    return np.array(feats)

# ═══════════════════════════════════════════════════════════════
# Synthetic Bird Song Generation
# ═══════════════════════════════════════════════════════════════
def _env(t, sr, fade_ms=15):
    e = np.ones_like(t); fd = max(1, int(fade_ms*1e-3*sr))
    e[:fd] = np.linspace(0, 1, fd); e[-fd:] = np.linspace(1, 0, fd)
    return e

def gen_rattle(sr, dur, p):
    n = max(1, int(dur * p["rattle_rate"]))
    t = np.linspace(0, dur, int(sr*dur), endpoint=False); o = np.zeros_like(t)
    pl = int(0.008*sr)
    for i in range(n):
        c = int((i+.5)*dur/n*sr); s = max(0,c-pl//2); e = min(len(o),c+pl//2)
        if e > s:
            fr = p["base_freq"] + np.random.randn()*500
            o[s:e] += (.6*np.random.randn(e-s) + .4*np.sin(2*np.pi*fr*np.arange(e-s)/sr))*np.hanning(e-s)
    return o * _env(t, sr, 10) * 0.5

def gen_trill(sr, dur, p):
    t = np.linspace(0, dur, int(sr*dur), endpoint=False)
    m = .5*(1+scipy_signal.sawtooth(2*np.pi*p["trill_rate"]*t, .5))
    fr = p["f_low"] + (p["f_high"]-p["f_low"])*m + np.random.randn(len(t))*30
    ph = 2*np.pi*np.cumsum(fr)/sr
    return (np.sin(ph)+.3*np.sin(2*ph)) * _env(t, sr, 15) * 0.4

def gen_whistle(sr, dur, p):
    t = np.linspace(0, dur, int(sr*dur), endpoint=False)
    fr = np.linspace(p["f_start"], p["f_end"], len(t)) + 30*np.sin(2*np.pi*5*t)
    ph = 2*np.pi*np.cumsum(fr)/sr
    return (np.sin(ph)+.1*np.sin(2*ph)) * _env(t, sr, 20) * 0.5

def gen_complex(sr, dur, p):
    t = np.linspace(0, dur, int(sr*dur), endpoint=False); o = np.zeros_like(t)
    ne = np.random.randint(3, 7); seg = len(t)//ne
    for i in range(ne):
        s, e = i*seg, min((i+1)*seg, len(t)); sl = t[s:e]; slen = e-s
        et = np.random.choice(["whistle","trill","rattle"], p=[.4,.35,.25])
        if et == "whistle":
            f1 = p["f_start"]+np.random.randn()*300; f2 = p["f_end"]+np.random.randn()*300
            y = np.sin(2*np.pi*np.cumsum(np.linspace(f1,f2,slen))/sr)
        elif et == "trill":
            fl = p["f_low"]+np.random.randn()*200; fh = p["f_high"]+np.random.randn()*200
            r = p["trill_rate"]+np.random.randn()*5
            m = .5*(1+scipy_signal.sawtooth(2*np.pi*r*sl, .5))
            y = np.sin(2*np.pi*np.cumsum(fl+(fh-fl)*m)/sr)+.2*np.sin(4*np.pi*np.cumsum(fl+(fh-fl)*m)/sr)
        else:
            y = np.zeros(slen); np_ = max(1,int(slen/(sr*.01)))
            for j in range(np_):
                c = int((j+.5)*slen/np_); a = max(0,c-int(.005*sr)); b = min(slen,c+int(.01*sr))
                if b>a: y[a:b] = np.random.randn(b-a)*np.hanning(b-a)*.3
        ev = np.ones(slen); fd = min(int(.005*sr), slen//4)
        if fd > 0: ev[:fd]=np.linspace(0,1,fd); ev[-fd:]=np.linspace(1,0,fd)
        o[s:e] += y*ev
    return o * _env(t, sr, 10) * 0.35

CALL_GEN = {"rattle": gen_rattle, "trill": gen_trill,
            "whistle": gen_whistle, "complex": gen_complex}

# ═══════════════════════════════════════════════════════════════
# Audio Playback Engine
# ═══════════════════════════════════════════════════════════════
class AudioEngine:
    def __init__(self, sr=22050):
        self.sr = sr; self.sink = None; self.available = False
        self._init()

    def _init(self):
        if not HAS_AUDIO: return
        try:
            fmt = QAudioFormat(); fmt.setSampleRate(self.sr); fmt.setChannelCount(1)
            try: fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
            except AttributeError:
                fmt.setSampleSize(16); fmt.setSampleType(QAudioFormat.SampleType.SignedInt)
                fmt.setByteOrder(QAudioFormat.ByteOrder.LittleEndian); fmt.setCodec("audio/pcm")
            dev = QMediaDevices.defaultAudioOutput()
            if dev is None: return
            self.sink = QAudioSink(dev, fmt); self.available = True
        except Exception:
            self.available = False

    def play(self, audio_np):
        if not self.available or self.sink is None or audio_np is None: return
        try:
            a = audio_np / (np.max(np.abs(audio_np))+1e-10) * 0.8
            s16 = (a * 32767).astype(np.int16)
            buf = QBuffer(); buf.setData(s16.tobytes())
            buf.open(QIODevice.OpenModeFlag.ReadOnly)
            self.sink.stop(); self.sink.start(buf)
        except Exception:
            pass

# ═══════════════════════════════════════════════════════════════
# Data Pipeline
# ═══════════════════════════════════════════════════════════════
class AcousticPipeline:
    def __init__(self, sr=22050):
        self.sr = sr
        self.raw_features = self.scaled_features = self.projected_3d = None
        self.labels = self.species_ids = self.call_type_ids = None
        self.path_indices = []; self.spectrograms = {}
        self.temporal_order = None
        self.cluster_labels = None
        self._pca = None

    def generate_dataset(self, species_indices=None, n_calls=6):
        if species_indices is None: species_indices = list(range(len(SPECIES)))
        af, asp, act, ap = [], [], [], []
        self.spectrograms = {}; offset = 0
        for si in species_indices:
            sp = SPECIES[si]
            for ci, ct in enumerate(CALL_TYPES):
                nc = max(2, int(n_calls * sp["p"]["dist"][ci]))
                for _ in range(nc):
                    dur = np.random.uniform(0.15, 0.6)
                    vp = {k: (v*np.random.uniform(.85,1.15) if isinstance(v,(int,float)) else v)
                          for k, v in sp["p"].items()}
                    audio = CALL_GEN[ct](self.sr, dur, vp)
                    key = (si, ci)
                    if key not in self.spectrograms: self.spectrograms[key] = (audio, self.sr)
                    feats = extract_features(audio, self.sr, 40)
                    if len(feats) > 15:
                        idx = np.linspace(0, len(feats)-1, 15, dtype=int); feats = feats[idx]
                    nf = len(feats)
                    af.append(feats); asp.extend([si]*nf); act.extend([ci]*nf)
                    ap.append(list(range(offset, offset+nf))); offset += nf
        self.raw_features = np.vstack(af)
        self.species_ids = np.array(asp); self.call_type_ids = np.array(act)
        self.path_indices = ap
        self.labels = np.array([f"{SPECIES[s]['name']} – {CALL_LABELS[CALL_TYPES[c]]}"
                                for s, c in zip(asp, act)])
        to = np.zeros(offset)
        for i, path in enumerate(ap): to[path] = np.linspace(i, i+1, len(path))
        mx = to.max() if to.max() > 0 else 1
        self.temporal_order = to / mx
        return self.raw_features

    def project(self, n_neighbors=15, min_dist=0.1, pca_dims=10):
        if self.raw_features is None: return None
        self.scaled_features = StandardScaler().fit_transform(self.raw_features)
        nd = min(pca_dims, self.scaled_features.shape[1])
        self._pca = PCA(n_components=nd)
        pca_data = self._pca.fit_transform(self.scaled_features)
        if HAS_UMAP:
            self.projected_3d = UMAP(n_components=3, n_neighbors=n_neighbors,
                                     min_dist=min_dist, metric="euclidean",
                                     random_state=42).fit_transform(pca_data)
        else:
            from sklearn.manifold import TSNE
            self.projected_3d = TSNE(n_components=3, perplexity=min(n_neighbors,30),
                                     random_state=42).fit_transform(pca_data)
        return self.projected_3d

    def compute_clusters(self, eps=1.5):
        if self.projected_3d is None: return
        self.cluster_labels = DBSCAN(eps=eps, min_samples=5).fit_predict(self.projected_3d)

    def get_call_distances(self):
        if self.projected_3d is None: return None
        d = np.zeros((4, 4))
        for i in range(4):
            for j in range(4):
                pi = self.projected_3d[self.call_type_ids == i]
                pj = self.projected_3d[self.call_type_ids == j]
                if len(pi) and len(pj):
                    d[i, j] = np.mean(pairwise_distances(pi, pj))
        return d

    def get_feature_correlation(self):
        if self.scaled_features is None: return None, None
        c = np.corrcoef(self.scaled_features.T)
        names = ["Centroid","Spread","Flux","Rolloff","Flatness"] + \
                [f"MFCC-{i+1}" for i in range(13)]
        return c, names

    def get_pca_variance(self):
        if self._pca is None: return None, None
        return self._pca.explained_variance_ratio_, np.cumsum(self._pca.explained_variance_ratio_)

# ═══════════════════════════════════════════════════════════════
# Styled Group Box
# ═══════════════════════════════════════════════════════════════
class SGroupBox(QGroupBox):
    SS = (f"QGroupBox{{color:{SUBTITLE_C};border:1px solid {EDGE_C};border-radius:6px;"
          f"margin-top:10px;padding-top:14px;font-size:10px;font-weight:bold;"
          f"letter-spacing:1px;}}QGroupBox::title{{subcontrol-origin:margin;"
          f"left:10px;padding:0 5px;}}")
    def __init__(self, t, parent=None):
        super().__init__(t, parent); self.setStyleSheet(self.SS)

# ═══════════════════════════════════════════════════════════════
# Canvas: 3D Manifold
# ═══════════════════════════════════════════════════════════════
class ManifoldCanvas(FigureCanvas):
    point_selected = Signal(int)

    def __init__(self):
        self.fig = Figure(facecolor=BG)
        super().__init__(self.fig)
        self.ax = self.fig.add_subplot(111, projection="3d", facecolor=BG)
        self._elev, self._azim, self._first = 25, 45, True
        self.coords = self.ct_ids = self.sp_ids = self.paths = None
        self.pipeline = None
        self.highlight_idx = -1
        self._setup()
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)

    def _setup(self):
        ax = self.ax
        for lb, s in [("UMAP-1",ax.set_xlabel),("UMAP-2",ax.set_ylabel),("UMAP-3",ax.set_zlabel)]:
            s(lb, color=LABEL_C, fontsize=8, labelpad=-2)
        ax.tick_params(colors="#444460", labelsize=6)
        for pn in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pn.fill = False; pn.set_edgecolor(EDGE_C)
        ax.grid(True, alpha=0.08, color=GRID_C)

    def _on_click(self, event):
        if event.inaxes != self.ax or self.coords is None or len(self.coords) == 0:
            return
        try:
            M = self.ax.get_proj()
            xs, ys, _ = proj3d.proj_transform(self.coords[:,0], self.coords[:,1],
                                               self.coords[:,2], M)
            dists = (event.xdata - xs)**2 + (event.ydata - ys)**2
            self.point_selected.emit(int(np.argmin(dists)))
        except Exception:
            pass

    def update_plot(self, coords, ct_ids, sp_ids, paths=None, show_paths=True,
                    hl_sp=None, hl_ct=None, time_frac=None, show_clusters=False,
                    cluster_labels=None, highlight_idx=-1):
        self._elev = self.ax.elev; self._azim = self.ax.azim
        self.ax.cla(); self._setup()
        self.coords, self.ct_ids, self.sp_ids, self.paths = coords, ct_ids, sp_ids, paths
        self.highlight_idx = highlight_idx
        if coords is None or len(coords) == 0:
            self.draw(); return

        mask = np.ones(len(coords), dtype=bool)
        if hl_sp is not None:
            mask &= np.isin(sp_ids, hl_sp) if isinstance(hl_sp, list) else (sp_ids == hl_sp)
        if hl_ct is not None:
            mask &= np.isin(ct_ids, hl_ct) if isinstance(hl_ct, list) else (ct_ids == hl_ct)
        if time_frac is not None and self.pipeline is not None:
            mask &= self.pipeline.temporal_order <= time_frac

        fc, fct = coords[mask], ct_ids[mask]

        # Temporal paths
        if show_paths and paths:
            for path in paths:
                if len(path) < 2: continue
                ps, pc = sp_ids[path[0]], ct_ids[path[0]]
                if hl_sp is not None and ps not in (hl_sp if isinstance(hl_sp,list) else [hl_sp]):
                    continue
                if hl_ct is not None and pc not in (hl_ct if isinstance(hl_ct,list) else [hl_ct]):
                    continue
                pp = coords[path]
                if time_frac is not None and self.pipeline is not None:
                    tm = self.pipeline.temporal_order[path]
                    vm = tm <= time_frac
                    if not np.any(vm): continue
                    pp = pp[vm]; tm_v = tm[vm]
                    gaps = np.where(np.diff(tm_v) > 0.01)[0]
                    for g in gaps:
                        self.ax.plot(pp[:g+1,0], pp[:g+1,1], pp[:g+1,2],
                                     color=CALL_COLORS[CALL_TYPES[pc]], alpha=0.15, lw=0.8)
                    self.ax.plot(pp[gaps[-1]+1:,0] if len(gaps) else pp[:,0],
                                 pp[gaps[-1]+1:,1] if len(gaps) else pp[:,1],
                                 pp[gaps[-1]+1:,2] if len(gaps) else pp[:,2],
                                 color=CALL_COLORS[CALL_TYPES[pc]], alpha=0.15, lw=0.8)
                    continue
                self.ax.plot(pp[:,0], pp[:,1], pp[:,2],
                             color=CALL_COLORS[CALL_TYPES[pc]], alpha=0.15, lw=0.8)

        # Cluster edge colors
        if show_clusters and cluster_labels is not None:
            cmap = matplotlib.colormaps["tab20"]
            cl_masked = cluster_labels[mask]
            n_cl = max(cl_masked.max()+1, 1)
            edge_colors = [cmap(c % 20) if c >= 0 else (0.3,0.3,0.3,0.3) for c in cl_masked]
            edge_w = 1.2
        else:
            edge_colors = "none"; edge_w = 0

        # Scatter with glow
        for ci in range(4):
            m = fct == ci
            if not np.any(m): continue
            pts = fc[m]; col = CALL_COLORS[CALL_TYPES[ci]]
            # Glow layer
            self.ax.scatter(pts[:,0], pts[:,1], pts[:,2], c=col,
                            s=50, alpha=0.10, edgecolors="none", depthshade=True)
            # Main layer
            ec = [edge_colors[j] for j in np.where(m)[0]] if show_clusters and cluster_labels is not None else "none"
            self.ax.scatter(pts[:,0], pts[:,1], pts[:,2], c=col,
                            s=np.random.uniform(8,18,len(pts)),
                            alpha=0.85, edgecolors=ec, linewidths=edge_w,
                            depthshade=True)

        # Highlight selected point
        if highlight_idx >= 0 and highlight_idx < len(coords):
            p = coords[highlight_idx]
            self.ax.scatter([p[0]], [p[1]], [p[2]], c="white", s=120, marker="*",
                            edgecolors="white", linewidths=0.5, zorder=100, alpha=0.95)
            self.ax.scatter([p[0]], [p[1]], [p[2]], c=CALL_COLORS[CALL_TYPES[ct_ids[highlight_idx]]],
                            s=250, alpha=0.25, edgecolors="none", zorder=99)

        if len(fc) > 0:
            for i, s in enumerate([self.ax.set_xlim, self.ax.set_ylim, self.ax.set_zlim]):
                v = fc[:,i]; mg = max(0.5, (v.max()-v.min())*0.12)
                s(v.min()-mg, v.max()+mg)

        if self._first: self.ax.view_init(25, 45); self._first = False
        else: self.ax.view_init(self._elev, self._azim)
        title = "Acoustic Manifold"
        if time_frac is not None: title += f"  [t = {time_frac:.0%}]"
        if show_clusters: title += "  [+clusters]"
        self.ax.set_title(title, color=SUBTITLE_C, fontsize=11, pad=5)
        self.fig.tight_layout(pad=0.5); self.draw()

# ═══════════════════════════════════════════════════════════════
# Canvas: Audio Analysis (Spectrogram + Waveform)
# ═══════════════════════════════════════════════════════════════
class AudioCanvas(FigureCanvas):
    def __init__(self):
        self.fig = Figure(figsize=(10, 2.5), facecolor=BG)
        super().__init__(self.fig)
        self.ax_s = self.fig.add_subplot(121, facecolor=BG)
        self.ax_w = self.fig.add_subplot(122, facecolor=BG)

    def update_plot(self, audio, sr, title=""):
        for ax in (self.ax_s, self.ax_w): ax.cla()
        if audio is None:
            for ax, t in [(self.ax_s,"Spectrogram"),(self.ax_w,"Waveform")]:
                ax.text(.5,.5,"No data",transform=ax.transAxes,ha="center",va="center",
                        color=DIM_C,fontsize=10); ax.set_title(t,color=SUBTITLE_C,fontsize=9)
            self.draw(); return
        nps = max(32, min(256, len(audio)//4))
        f, t, Sxx = scipy_signal.spectrogram(audio, sr, nperseg=nps,
                                              noverlap=nps*3//4, window="hann")
        self.ax_s.pcolormesh(t*1000, f, 10*np.log10(Sxx+1e-10),
                             shading="gouraud", cmap="inferno", vmin=-60, vmax=0)
        self.ax_s.set_ylabel("Hz", color=LABEL_C, fontsize=7)
        self.ax_s.set_xlabel("ms", color=LABEL_C, fontsize=7)
        self.ax_s.set_title(f"Spectrogram — {title}", color=SUBTITLE_C, fontsize=9, pad=3)
        self.ax_s.tick_params(colors="#444460", labelsize=6)
        self.ax_s.set_ylim(0, min(sr/2, 8000))
        tw = np.linspace(0, len(audio)/sr, len(audio))
        self.ax_w.plot(tw*1000, audio, color="#00ccff", lw=0.4, alpha=0.8)
        env = np.abs(scipy_signal.hilbert(audio))
        self.ax_w.plot(tw*1000, env, color="#ff3366", lw=0.8, alpha=0.6)
        self.ax_w.fill_between(tw*1000, -env, env, color="#ff3366", alpha=0.08)
        self.ax_w.set_ylabel("Amp", color=LABEL_C, fontsize=7)
        self.ax_w.set_xlabel("ms", color=LABEL_C, fontsize=7)
        self.ax_w.set_title(f"Waveform — {title}", color=SUBTITLE_C, fontsize=9, pad=3)
        self.ax_w.tick_params(colors="#444460", labelsize=6)
        self.fig.tight_layout(pad=0.4); self.draw()

# ═══════════════════════════════════════════════════════════════
# Canvas: Feature Distribution
# ═══════════════════════════════════════════════════════════════
class FeatureCanvas(FigureCanvas):
    def __init__(self):
        self.fig = Figure(figsize=(10, 2.5), facecolor=BG)
        super().__init__(self.fig)
        self.ax = self.fig.add_subplot(111, facecolor=BG)

    def update_plot(self, features, ct_ids):
        self.ax.cla()
        if features is None: self.draw(); return
        names = ["Centroid","Spread","Flux","Rolloff","Flatness",
                 "MFCC-1","MFCC-2","MFCC-3"]
        n = min(len(names), features.shape[1])
        cmx = np.max(np.abs(features[:,:n]), axis=0)+1e-10
        for ci in range(4):
            m = ct_ids == ci
            if not np.any(m): continue
            means = np.mean(features[m,:n], axis=0)/cmx
            stds = np.std(features[m,:n], axis=0)/cmx
            x = np.arange(n)+ci*0.2
            self.ax.bar(x, means, 0.18, color=CALL_COLORS[CALL_TYPES[ci]],
                        alpha=0.8, label=CALL_LABELS[CALL_TYPES[ci]])
            self.ax.errorbar(x, means, yerr=stds, fmt="none",
                             ecolor=CALL_COLORS[CALL_TYPES[ci]], alpha=0.4, capsize=2)
        self.ax.set_xticks(np.arange(n)+0.3)
        self.ax.set_xticklabels(names, rotation=45, ha="right", color=LABEL_C, fontsize=6)
        self.ax.tick_params(colors="#444460", labelsize=6)
        self.ax.set_title("Normalised Feature Means ± σ", color=SUBTITLE_C, fontsize=9, pad=3)
        self.ax.legend(fontsize=6, loc="upper right", facecolor="#12121e",
                       edgecolor=GRID_C, labelcolor=TEXT_C)
        self.fig.tight_layout(pad=0.3); self.draw()

# ═══════════════════════════════════════════════════════════════
# Canvas: 2D Projections
# ═══════════════════════════════════════════════════════════════
class View2DCanvas(FigureCanvas):
    point_selected = Signal(int)

    def __init__(self):
        self.fig = Figure(figsize=(10, 3), facecolor=BG)
        super().__init__(self.fig)
        self.axes = [self.fig.add_subplot(1, 3, i+1, facecolor=BG) for i in range(3)]
        self._titles = [("UMAP-1","UMAP-2"),("UMAP-1","UMAP-3"),("UMAP-2","UMAP-3")]
        self.coords = self.ct_ids = None; self._ann = None
        for ax in self.axes:
            ax.tick_params(colors="#444460", labelsize=5)
            self.fig.canvas.mpl_connect("button_press_event", lambda e, a=ax: self._click(e, a))
            self.fig.canvas.mpl_connect("motion_notify_event", self._hover)

    def _click(self, event, ax):
        if event.inaxes != ax or self.coords is None: return
        idx = int(np.argmin((self.coords[:,self.axes.index(ax)*2]-event.xdata)**2 +
                            (self.coords[:,self.axes.index(ax)*2+1]-event.ydata)**2))
        self.point_selected.emit(idx)

    def _hover(self, event):
        for ax in self.axes:
            if event.inaxes == ax and self.coords is not None:
                ai = self.axes.index(ax); d0, d1 = ai*2, ai*2+1
                idx = int(np.argmin((self.coords[:,d0]-event.xdata)**2 +
                                    (self.coords[:,d1]-event.ydata)**2))
                lbl = f"{CALL_LABELS[CALL_TYPES[self.ct_ids[idx]]}" if self.ct_ids is not None else ""
                if self._ann: self._ann.remove()
                self._ann = ax.annotate(lbl, (event.xdata, event.ydata),
                                        textcoords="offset points", xytext=(8,8),
                                        fontsize=6, color="white",
                                        bbox=dict(boxstyle="round,pad=0.2",
                                                  fc="#1a1a2e", ec=EDGE_C, alpha=0.9))
                self.draw_idle(); return
        if self._ann:
            self._ann.remove(); self._ann = None; self.draw_idle()

    def update_plot(self, coords, ct_ids, sp_ids, hl_sp=None, hl_ct=None, highlight_idx=-1):
        self.coords, self.ct_ids = coords, ct_ids
        mask = np.ones(len(coords), dtype=bool) if coords is not None else None
        if mask is not None:
            if hl_sp is not None:
                mask &= np.isin(sp_ids,hl_sp) if isinstance(hl_sp,list) else (sp_ids==hl_sp)
            if hl_ct is not None:
                mask &= np.isin(ct_ids,hl_ct) if isinstance(hl_ct,list) else (ct_ids==hl_ct)
        for i, ax in enumerate(self.axes):
            ax.cla(); ax.tick_params(colors="#444460", labelsize=5)
            ax.set_title(f"{self._titles[i][0]} vs {self._titles[i][1]}",
                         color=SUBTITLE_C, fontsize=8)
            ax.set_xlabel(self._titles[i][0], color=LABEL_C, fontsize=6)
            ax.set_ylabel(self._titles[i][1], color=LABEL_C, fontsize=6)
            ax.grid(True, alpha=0.06, color=GRID_C)
            if coords is None or mask is None: continue
            fc, fct = coords[mask], ct_ids[mask]
            for ci in range(4):
                m = fct == ci
                if not np.any(m): continue
                pts = fc[m]; d0, d1 = i*2, i*2+1
                ax.scatter(pts[:,d0], pts[:,d1], c=CALL_COLORS[CALL_TYPES[ci]],
                           s=6, alpha=0.7, edgecolors="none")
            if highlight_idx >= 0 and highlight_idx < len(coords):
                p = coords[highlight_idx]; d0, d1 = i*2, i*2+1
                ax.scatter([p[d0]], [p[d1]], c="white", s=80, marker="*", zorder=100)
        self.fig.tight_layout(pad=0.5); self.draw()

# ═══════════════════════════════════════════════════════════════
# Canvas: PCA Scree
# ═══════════════════════════════════════════════════════════════
class ScreeCanvas(FigureCanvas):
    def __init__(self):
        self.fig = Figure(figsize=(10, 2.5), facecolor=BG)
        super().__init__(self.fig)
        self.ax = self.fig.add_subplot(111, facecolor=BG)

    def update_plot(self, var_ratio, cum_var):
        self.ax.cla()
        if var_ratio is None:
            self.ax.text(.5,.5,"No PCA data",transform=self.ax.transAxes,
                         ha="center",color=DIM_C); self.draw(); return
        x = np.arange(1, len(var_ratio)+1)
        self.ax.bar(x, var_ratio*100, color=ACCENT, alpha=0.7, label="Individual")
        self.ax.plot(x, cum_var*100, color="#ff3366", lw=2, marker="o", ms=4,
                     label="Cumulative", zorder=5)
        self.ax.axhline(90, color="#ffaa00", ls="--", lw=1, alpha=0.5)
        self.ax.text(len(var_ratio)*0.7, 91, "90%", color="#ffaa00", fontsize=7)
        self.ax.set_xlabel("Component", color=LABEL_C, fontsize=7)
        self.ax.set_ylabel("Variance %", color=LABEL_C, fontsize=7)
        self.ax.set_title("PCA Explained Variance", color=SUBTITLE_C, fontsize=9, pad=3)
        self.ax.tick_params(colors="#444460", labelsize=6)
        self.ax.legend(fontsize=6, facecolor="#12121e", edgecolor=GRID_C, labelcolor=TEXT_C)
        self.ax.grid(True, alpha=0.08, color=GRID_C)
        self.fig.tight_layout(pad=0.3); self.draw()

# ═══════════════════════════════════════════════════════════════
# Canvas: Distance Heatmap
# ═══════════════════════════════════════════════════════════════
class HeatmapCanvas(FigureCanvas):
    def __init__(self):
        self.fig = Figure(figsize=(5, 3), facecolor=BG)
        super().__init__(self.fig)
        self.ax = self.fig.add_subplot(111, facecolor=BG)

    def update_plot(self, dist_matrix):
        self.ax.cla()
        if dist_matrix is None:
            self.ax.text(.5,.5,"No data",transform=self.ax.transAxes,
                         ha="center",color=DIM_C); self.draw(); return
        labels = list(CALL_LABELS.values())
        im = self.ax.imshow(dist_matrix, cmap="magma", aspect="auto")
        self.ax.set_xticks(range(4)); self.ax.set_yticks(range(4))
        self.ax.set_xticklabels(labels, color=TEXT_C, fontsize=7, rotation=45, ha="right")
        self.ax.set_yticklabels(labels, color=TEXT_C, fontsize=7)
        for i in range(4):
            for j in range(4):
                c = "white" if dist_matrix[i,j] > dist_matrix.max()*0.6 else "#aaaacc"
                self.ax.text(j, i, f"{dist_matrix[i,j]:.1f}", ha="center", va="center",
                             color=c, fontsize=7)
        self.ax.set_title("Mean Pairwise Manifold Distance", color=SUBTITLE_C, fontsize=9, pad=3)
        cb = self.fig.colorbar(im, ax=self.ax, shrink=0.8, pad=0.02)
        cb.ax.tick_params(colors="#444460", labelsize=6)
        cb.set_label("Distance", color=LABEL_C, fontsize=7)
        self.fig.tight_layout(pad=0.3); self.draw()

# ═══════════════════════════════════════════════════════════════
# Canvas: Feature Correlation
# ═══════════════════════════════════════════════════════════════
class CorrelationCanvas(FigureCanvas):
    def __init__(self):
        self.fig = Figure(figsize=(6, 4), facecolor=BG)
        super().__init__(self.fig)
        self.ax = self.fig.add_subplot(111, facecolor=BG)

    def update_plot(self, corr, names):
        self.ax.cla()
        if corr is None:
            self.ax.text(.5,.5,"No data",transform=self.ax.transAxes,
                         ha="center",color=DIM_C); self.draw(); return
        n = len(names)
        im = self.ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        short = [nm.replace("MFCC-","M") for nm in names]
        self.ax.set_xticks(range(n)); self.ax.set_yticks(range(n))
        self.ax.set_xticklabels(short, color=TEXT_C, fontsize=5, rotation=90)
        self.ax.set_yticklabels(short, color=TEXT_C, fontsize=5)
        self.ax.set_title("Feature Correlation Matrix", color=SUBTITLE_C, fontsize=9, pad=3)
        cb = self.fig.colorbar(im, ax=self.ax, shrink=0.8, pad=0.02)
        cb.ax.tick_params(colors="#444460", labelsize=6)
        self.fig.tight_layout(pad=0.3); self.draw()

# ═══════════════════════════════════════════════════════════════
# Control Panel
# ═══════════════════════════════════════════════════════════════
class ControlPanel(QScrollArea):
    species_changed     = Signal(list)
    call_filter_changed = Signal(list)
    regenerate_requested = Signal()
    reproject_requested  = Signal()
    params_changed       = Signal()

    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFixedWidth(230)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        w = QWidget(); self.setWidget(w)
        lay = QVBoxLayout(w); lay.setContentsMargins(8,8,8,8); lay.setSpacing(8)
        self._build_species(lay)
        self._build_calls(lay)
        self._build_projection(lay)
        self._build_clustering(lay)
        self._build_display(lay)
        self._build_buttons(lay)
        lay.addStretch()

    def _build_species(self, lay):
        g = SGroupBox("Species"); gl = QVBoxLayout(g)
        self.sp_cb = []
        for i, sp in enumerate(SPECIES):
            c = QCheckBox(sp["name"]); c.setChecked(True)
            c.setStyleSheet(f"color:{TEXT_C};font-size:9px;")
            c.stateChanged.connect(self._sp); gl.addWidget(c); self.sp_cb.append(c)
            l = QLabel(f"  {sp['latin']}")
            l.setStyleSheet(f"color:{DIM_C};font-size:7px;font-style:italic;"); gl.addWidget(l)
        lay.addWidget(g)

    def _build_calls(self, lay):
        g = SGroupBox("Call Types"); gl = QVBoxLayout(g)
        self.ct_cb = []
        for ct in CALL_TYPES:
            c = QCheckBox(CALL_LABELS[ct]); c.setChecked(True)
            c.setStyleSheet(f"color:{CALL_COLORS[ct]};font-size:9px;font-weight:bold;")
            c.stateChanged.connect(self._ct); gl.addWidget(c); self.ct_cb.append(c)
        lay.addWidget(g)

    def _build_projection(self, lay):
        g = SGroupBox("Projection"); fl = QFormLayout(g); fl.setSpacing(6)
        # Preset
        self.preset_q = QComboBox()
        self.preset_q.addItems(list(UMAP_PRESETS.keys()))
        self.preset_q.setStyleSheet(
            f"QComboBox{{background:#12121e;color:{TEXT_C};border:1px solid {EDGE_C};"
            f"border-radius:3px;padding:4px;font-size:8px;}}"
            f"QComboBox::drop-down{{border:none;}}"
            f"QComboBox QAbstractItemView{{background:#12121e;color:{TEXT_C};"
            f"selection-background-color:#2a2a3e;}}")
        self.preset_q.currentTextChanged.connect(self._apply_preset)
        fl.addRow("Preset:", self.preset_q)
        self.sl_nh, self.lb_nh = self._sl(5,50,15,"15")
        fl.addRow("Neighbors:", self._row(self.sl_nh, self.lb_nh))
        self.sl_md, self.lb_md = self._sl(0,50,10,"0.10")
        fl.addRow("Min Dist:", self._row(self.sl_md, self.lb_md))
        self.sl_pc, self.lb_pc = self._sl(3,18,10,"10")
        fl.addRow("PCA Dims:", self._row(self.sl_pc, self.lb_pc))
        self.sl_nh.valueChanged.connect(lambda v: (self.lb_nh.setText(str(v)), self.params_changed.emit()))
        self.sl_md.valueChanged.connect(lambda v: (self.lb_md.setText(f"{v/100:.2f}"), self.params_changed.emit()))
        self.sl_pc.valueChanged.connect(lambda v: (self.lb_pc.setText(str(v)), self.params_changed.emit()))
        lay.addWidget(g)

    def _build_clustering(self, lay):
        g = SGroupBox("Clustering (DBSCAN)"); cl = QVBoxLayout(g)
        self.cluster_cb = QCheckBox("Show clusters")
        self.cluster_cb.setStyleSheet(f"color:{TEXT_C};font-size:9px;")
        self.cluster_cb.stateChanged.connect(self.params_changed.emit)
        cl.addWidget(self.cluster_cb)
        hl = QHBoxLayout()
        self.sl_eps, self.lb_eps = self._sl(5, 100, 15, "1.5")
        hl.addWidget(self.sl_eps); hl.addWidget(self.lb_eps)
        cl.addLayout(hl)
        self.sl_eps.valueChanged.connect(lambda v: (self.lb_eps.setText(f"{v/10:.1f}"),
                                                     self.params_changed.emit()))
        lay.addWidget(g)

    def _build_display(self, lay):
        g = SGroupBox("Display"); dl = QVBoxLayout(g)
        self.path_cb = QCheckBox("Show Temporal Paths"); self.path_cb.setChecked(True)
        self.path_cb.setStyleSheet(f"color:{TEXT_C};font-size:9px;")
        dl.addWidget(self.path_cb)
        hl = QHBoxLayout(); hl.addWidget(QLabel("Time Filter:"))
        hl.addWidget(QLabel("0%"))
        self.sl_time = QSlider(Qt.Horizontal); self.sl_time.setRange(0,100); self.sl_time.setValue(100)
        self.sl_time.setStyleSheet(f"QSlider::groove:horizontal{{background:#1a1a2e;height:3px;border-radius:1px;}}"
                                   f"QSlider::handle:horizontal{{background:#ffaa00;width:10px;height:10px;"
                                   f"margin:-3px 0;border-radius:5px;}}")
        hl.addWidget(self.sl_time)
        hl.addWidget(QLabel("100%"))
        self.lb_time = QLabel("100%")
        self.lb_time.setStyleSheet(f"color:{TEXT_C};font-size:9px;min-width:30px;")
        hl.addWidget(self.lb_time)
        self.sl_time.valueChanged.connect(lambda v: (self.lb_time.setText(f"{v}%"), self.params_changed.emit()))
        dl.addLayout(hl)
        # Animation
        al = QHBoxLayout()
        self.btn_play = QPushButton("▶ Play")
        self.btn_play.setStyleSheet(self._btn_ss("#ffaa00"))
        self.btn_play.setFixedHeight(26)
        al.addWidget(self.btn_play)
        self.btn_stop = QPushButton("■ Stop")
        self.btn_stop.setStyleSheet(self._btn_ss("#ff3366"))
        self.btn_stop.setFixedHeight(26)
        al.addWidget(self.btn_stop)
        dl.addLayout(al)
        self.sl_speed, self.lb_speed = self._sl(1, 10, 3, "3")
        sh = QHBoxLayout(); sh.addWidget(QLabel("Speed:")); sh.addWidget(self.sl_speed)
        sh.addWidget(self.lb_speed); dl.addLayout(sh)
        self.sl_speed.valueChanged.connect(lambda v: self.lb_speed.setText(str(v)))
        lay.addWidget(g)

    def _build_buttons(self, lay):
        for txt, col, sig in [
            ("⟳  REGENERATE", "#ff3366", self.regenerate_requested),
            ("◈  REPROJECT",   "#00ff88", self.reproject_requested),
        ]:
            b = QPushButton(txt); b.setStyleSheet(self._btn_ss(col))
            b.clicked.connect(sig.emit); lay.addWidget(b)
        # Export
        eg = SGroupBox("Export"); el = QVBoxLayout(eg)
        for txt, col in [("Save PNG","#3399ff"),("Save CSV","#00ff88"),("Save NPY","#ffaa00")]:
            b = QPushButton(txt); b.setStyleSheet(self._btn_ss(col, small=True))
            b.clicked.connect(lambda checked, t=txt: self.parent().parent().parent()._export(t))
            el.addWidget(b)
        lay.addWidget(eg)

    def _sp(self): self.species_changed.emit([i for i,c in enumerate(self.sp_cb) if c.isChecked()])
    def _ct(self): self.call_filter_changed.emit([i for i,c in enumerate(self.ct_cb) if c.isChecked()])
    def _apply_preset(self, name):
        if name in UMAP_PRESETS:
            nh, md, pc = UMAP_PRESETS[name]
            self.sl_nh.setValue(nh); self.sl_md.setValue(int(md*100)); self.sl_pc.setValue(pc)

    def get_time_frac(self):
        v = self.sl_time.value()
        return v / 100.0 if v < 100 else None

    def get_params(self):
        return dict(n_neighbors=self.sl_nh.value(), min_dist=self.sl_md.value()/100.0,
                    pca_dims=self.sl_pc.value(), show_paths=self.path_cb.isChecked(),
                    show_clusters=self.cluster_cb.isChecked(),
                    cluster_eps=self.sl_eps.value()/10.0,
                    anim_speed=self.sl_speed.value())

    @staticmethod
    def _sl(lo, hi, val, txt):
        s = QSlider(Qt.Horizontal); s.setRange(lo, hi); s.setValue(val)
        l = QLabel(txt); l.setStyleSheet(f"color:{TEXT_C};font-size:9px;"); l.setFixedWidth(28)
        return s, l
    @staticmethod
    def _row(s, l):
        h = QHBoxLayout(); h.addWidget(s); h.addWidget(l); return h
    @staticmethod
    def _btn_ss(c, small=False):
        sz = "7px" if small else "10px"; pd = "4px" if small else "8px"
        return (f"QPushButton{{background:#1a1a2e;color:{c};border:1px solid {c}44;"
                f"border-radius:4px;padding:{pd};font-size:{sz};font-weight:bold;"
                f"letter-spacing:1px;}}QPushButton:hover{{border-color:{c}88;}}"
                f"QPushButton:pressed{{background:{c}22;}}")

# ═══════════════════════════════════════════════════════════════
# Info Panel
# ═══════════════════════════════════════════════════════════════
class InfoPanel(QScrollArea):
    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True); self.setFixedWidth(210)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        w = QWidget(); self.setWidget(w)
        lay = QVBoxLayout(w); lay.setContentsMargins(8,8,8,8); lay.setSpacing(8)

        # Playback
        g = SGroupBox("Playback"); pl = QVBoxLayout(g)
        self.btn_play_audio = QPushButton("🔊  Play Selected Call")
        self.btn_play_audio.setStyleSheet(
            f"QPushButton{{background:#1a1a2e;color:#ffaa00;border:1px solid #ffaa0044;"
            f"border-radius:4px;padding:6px;font-size:9px;font-weight:bold;}}"
            f"QPushButton:hover{{border-color:#ffaa0088;}}")
        pl.addWidget(self.btn_play_audio)
        self.audio_status = QLabel("Audio: " + ("✓ ready" if HAS_AUDIO else "✗ unavailable"))
        self.audio_status.setStyleSheet(f"color:{DIM_C};font-size:7px;")
        pl.addWidget(self.audio_status)
        lay.addWidget(g)

        # Legend
        g = SGroupBox("Legend"); gl = QVBoxLayout(g)
        for ct in CALL_TYPES:
            r = QHBoxLayout()
            d = QLabel("●"); d.setStyleSheet(f"color:{CALL_COLORS[ct]};font-size:14px;"); d.setFixedWidth(16)
            l = QLabel(CALL_LABELS[ct]); l.setStyleSheet(f"color:{TEXT_C};font-size:9px;")
            r.addWidget(d); r.addWidget(l); r.addStretch(); gl.addLayout(r)
            desc = QLabel(f"  {CALL_DESC[ct]}")
            desc.setStyleSheet(f"color:{DIM_C};font-size:7px;"); desc.setWordWrap(True); gl.addWidget(desc)
        lay.addWidget(g)

        # Selected point
        g = SGroupBox("Selected Point"); sl = QVBoxLayout(g)
        self.sel_info = QLabel("Click a point to inspect")
        self.sel_info.setWordWrap(True)
        self.sel_info.setStyleSheet(f"color:{TEXT_C};font-size:8px;"); sl.addWidget(self.sel_info)
        lay.addWidget(g)

        # Methodology
        g = SGroupBox("Methodology"); ml = QVBoxLayout(g)
        for t in ["① Acoustic analysis of song","② 40-band Mel filterbank",
                   "③ 13 MFCCs + 5 spectral desc.","④ PCA dimensionality reduction",
                   "⑤ UMAP → 3D manifold","",
                   "Distances = timbral similarity","Paths = signal evolution"]:
            l = QLabel(t); l.setStyleSheet(f"color:{DIM_C};font-size:7px;"); l.setWordWrap(True)
            ml.addWidget(l)
        lay.addWidget(g)

        # Stats
        g = SGroupBox("Statistics"); sl2 = QVBoxLayout(g)
        self.stats_lbl = QLabel("No data"); self.stats_lbl.setWordWrap(True)
        self.stats_lbl.setStyleSheet(f"color:{TEXT_C};font-size:8px;"); sl2.addWidget(self.stats_lbl)
        lay.addWidget(g)

        m = QLabel(f"Projection: {'UMAP' if HAS_UMAP else 't-SNE'}")
        m.setStyleSheet(f"color:{DIM_C};font-size:7px;font-style:italic;"); lay.addWidget(m)
        lay.addStretch()

    def update_stats(self, n_pts, n_calls, n_sp, pca_var, n_clusters=-1):
        t = (f"Points: {n_pts}\nCalls: {n_calls}\nSpecies: {n_sp}\n"
             f"PCA var: {pca_var:.1f}%")
        if n_clusters >= 0:
            t += f"\nClusters: {n_clusters}"
        self.stats_lbl.setText(t)

    def show_point_info(self, idx, sp_id, ct_id, features):
        if idx < 0:
            self.sel_info.setText("Click a point to inspect"); return
        names = ["Centroid","Spread","Flux","Rolloff","Flatness"] + [f"MFCC-{i}" for i in range(1,14)]
        lines = [f"<b style='color:{CALL_COLORS[CALL_TYPES[ct_id]]}'>"
                 f"{SPECIES[sp_id]['name']}</b>",
                 f"<span style='color:{CALL_COLORS[CALL_TYPES[ct_id]]}'>"
                 f"{CALL_LABELS[CALL_TYPES[ct_id]]}</span>",
                 f"Point #{idx}", ""]
        for i, nm in enumerate(names[:8]):
            if i < len(features):
                lines.append(f"{nm}: {features[i]:.2f}")
        if len(features) > 8:
            lines.append(f"… +{len(features)-8} more")
        self.sel_info.setText("<br>".join(lines))

# ═══════════════════════════════════════════════════════════════
# Bottom Tab Panel
# ═══════════════════════════════════════════════════════════════
class BottomTabs(QWidget):
    spectrogram_requested = Signal(int, int)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(240)
        lay = QVBoxLayout(self); lay.setContentsMargins(4,4,4,4); lay.setSpacing(0)

        self.tabs = QTabWidget()
        self.tabs.setStyleSheet(
            f"QTabWidget::pane{{border:1px solid {EDGE_C};background:{BG};border-radius:4px;}}"
            f"QTabBar::tab{{background:#12121e;color:{DIM_C};padding:5px 12px;"
            f"border:1px solid {EDGE_C};border-bottom:none;border-radius:4px 4px 0 0;"
            f"font-size:8px;margin-right:2px;}}"
            f"QTabBar::tab:selected{{background:{BG};color:{TEXT_C};}}")
        lay.addWidget(self.tabs)

        # Tab 1: Audio
        t1 = QWidget(); t1l = QHBoxLayout(t1); t1l.setContentsMargins(4,4,4,4)
        self.audio_cv = AudioCanvas(); t1l.addWidget(self.audio_cv, 4)
        sg = SGroupBox("Select Call"); sgl = QVBoxLayout(sg)
        css = (f"QComboBox{{background:#12121e;color:{TEXT_C};border:1px solid {EDGE_C};"
               f"border-radius:3px;padding:4px;font-size:8px;}}"
               f"QComboBox::drop-down{{border:none;}}"
               f"QComboBox QAbstractItemView{{background:#12121e;color:{TEXT_C};"
               f"selection-background-color:#2a2a3e;}}")
        self.sp_q = QComboBox(); self.sp_q.setStyleSheet(css)
        for sp in SPECIES: self.sp_q.addItem(sp["name"])
        sgl.addWidget(self.sp_q)
        self.ct_q = QComboBox(); self.ct_q.setStyleSheet(css)
        for ct in CALL_TYPES: self.ct_q.addItem(CALL_LABELS[ct])
        sgl.addWidget(self.ct_q)
        b = QPushButton("View"); b.setStyleSheet(
            f"QPushButton{{background:#1a1a2e;color:#3399ff;border:1px solid #3399ff44;"
            f"border-radius:3px;padding:5px;font-size:9px;}}"
            f"QPushButton:hover{{border-color:#3399ff88;}}")
        b.clicked.connect(lambda: self.spectrogram_requested.emit(
            self.sp_q.currentIndex(), self.ct_q.currentIndex()))
        sgl.addWidget(b); sgl.addStretch(); t1l.addWidget(sg, 1)
        self.tabs.addTab(t1, "Audio")

        # Tab 2: Features
        self.feat_cv = FeatureCanvas()
        self.tabs.addTab(self.feat_cv, "Features")

        # Tab 3: 2D Views
        self.view2d_cv = View2DCanvas()
        self.tabs.addTab(self.view2d_cv, "2D Views")

        # Tab 4: PCA
        self.scree_cv = ScreeCanvas()
        self.tabs.addTab(self.scree_cv, "PCA")

        # Tab 5: Heatmap
        hw = QWidget(); hwl = QHBoxLayout(hw); hwl.setContentsMargins(4,4,4,4)
        self.heatmap_cv = HeatmapCanvas(); hwl.addWidget(self.heatmap_cv, 2)
        self.corr_cv = CorrelationCanvas(); hwl.addWidget(self.corr_cv, 3)
        self.tabs.addTab(hw, "Distances")

# ═══════════════════════════════════════════════════════════════
# Main Window
# ═══════════════════════════════════════════════════════════════
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.pipeline = AcousticPipeline(sr=22050)
        self.audio = AudioEngine(sr=22050)
        self.highlight_idx = -1
        self.anim_timer = QTimer(); self.anim_timer.setInterval(60)
        self.anim_timer.timeout.connect(self._anim_step)
        self._build_ui(); self._apply_style(); self._connect()
        QTimer.singleShot(100, self._regenerate)

    def _build_ui(self):
        root = QWidget(); self.setCentralWidget(root)
        rl = QVBoxLayout(root); rl.setContentsMargins(0,0,0,0); rl.setSpacing(0)

        # Header
        hdr = QWidget(); hdr.setFixedHeight(48)
        hdr.setStyleSheet(f"background:{PANEL_BG};border-bottom:1px solid {EDGE_C};")
        hl = QHBoxLayout(hdr); hl.setContentsMargins(16,0,16,0)
        t = QLabel("ACOUSTIC MANIFOLD EXPLORER")
        t.setStyleSheet(f"color:#ccccee;font-size:14px;font-weight:bold;letter-spacing:3px;")
        hl.addWidget(t)
        s = QLabel("Spatial reconstruction of avian frequency — After Lucio Arese")
        s.setStyleSheet(f"color:{DIM_C};font-size:9px;font-style:italic;"); hl.addWidget(s)
        hl.addStretch()
        for txt, c in [(f"{'UMAP' if HAS_UMAP else 't-SNE'} + PCA", ACCENT),
                        ("40-MFCC","#ff3366"),("3D Interactive","#00ff88")]:
            bd = QLabel(txt)
            bd.setStyleSheet(f"background:#1a1a2e;color:{c};border:1px solid {EDGE_C};"
                             f"border-radius:10px;padding:3px 10px;font-size:8px;")
            hl.addWidget(bd)
        rl.addWidget(hdr)

        # Body
        body = QWidget(); bl = QHBoxLayout(body)
        bl.setContentsMargins(0,0,0,0); bl.setSpacing(0)

        self.ctrl = ControlPanel()
        self.ctrl.setStyleSheet(f"background:{PANEL_BG};border-right:1px solid {EDGE_C};")
        bl.addWidget(self.ctrl)

        center = QWidget(); cl = QVBoxLayout(center)
        cl.setContentsMargins(0,0,0,0); cl.setSpacing(0)
        self.mfold = ManifoldCanvas(); self.mfold.pipeline = self.pipeline
        cl.addWidget(self.mfold, 1)
        self.btm = BottomTabs()
        self.btm.setStyleSheet(f"border-top:1px solid {EDGE_C};")
        cl.addWidget(self.btm)
        bl.addWidget(center, 1)

        self.info = InfoPanel()
        self.info.setStyleSheet(f"background:{PANEL_BG};border-left:1px solid {EDGE_C};")
        bl.addWidget(self.info)

        rl.addWidget(body)
        self.statusBar().setStyleSheet(
            f"QStatusBar{{background:#08080e;color:{DIM_C};font-size:8px;"
            f"border-top:1px solid {EDGE_C};}}")

    def _apply_style(self):
        self.setStyleSheet(f"""
            QMainWindow{{background:{BG};}}
            QWidget{{font-family:'Segoe UI','SF Pro','Helvetica Neue',sans-serif;}}
            QSlider::groove:horizontal{{background:#1a1a2e;height:4px;border-radius:2px;}}
            QSlider::handle:horizontal{{background:{ACCENT};width:12px;height:12px;
                margin:-4px 0;border-radius:6px;}}
            QSlider::handle:horizontal:hover{{background:#8888cc;}}
            QCheckBox::indicator{{width:12px;height:12px;border:1px solid #444460;
                border-radius:2px;background:#12121e;}}
            QCheckBox::indicator:checked{{background:{ACCENT};border-color:#8888cc;}}
            QCheckBox{{spacing:6px;}}
            QScrollArea{{border:none;}}
            QScrollBar:vertical{{background:#0a0a12;width:6px;border:none;}}
            QScrollBar::handle:vertical{{background:#333355;border-radius:3px;min-height:20px;}}
            QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical{{height:0;}}
        """)

    def _connect(self):
        self.ctrl.regenerate_requested.connect(self._regenerate)
        self.ctrl.reproject_requested.connect(self._reproject)
        self.ctrl.species_changed.connect(self._on_filter)
        self.ctrl.call_filter_changed.connect(self._on_filter)
        self.ctrl.params_changed.connect(self._on_param_change)
        self.btm.spectrogram_requested.connect(self._show_spectro)
        self.mfold.point_selected.connect(self._on_point_selected)
        self.btm.view2d_cv.point_selected.connect(self._on_point_selected)
        self.info.btn_play_audio.clicked.connect(self._play_selected)
        self.ctrl.btn_play.clicked.connect(self._start_anim)
        self.ctrl.btn_stop.clicked.connect(self._stop_anim)

    # ── Actions ──────────────────────────────────────────────
    def _regenerate(self):
        sp = [i for i,c in enumerate(self.ctrl.sp_cb) if c.isChecked()]
        if not sp: self.statusBar().showMessage("No species selected."); return
        self.statusBar().showMessage("Generating synthetic bird song data…")
        QApplication.processEvents()
        self.pipeline.generate_dataset(sp, n_calls=6)
        self.highlight_idx = -1
        self._reproject()

    def _reproject(self):
        if self.pipeline.raw_features is None: return
        self.statusBar().showMessage("Computing PCA + projection…")
        QApplication.processEvents()
        p = self.ctrl.get_params()
        self.pipeline.project(p["n_neighbors"], p["min_dist"], p["pca_dims"])
        if p["show_clusters"]:
            self.pipeline.compute_clusters(p["cluster_eps"])
        self.statusBar().showMessage("Rendering…"); QApplication.processEvents()
        self._refresh_all()
        m = "UMAP" if HAS_UMAP else "t-SNE"
        self.statusBar().showMessage(
            f"✓ {m} projection — {len(self.pipeline.projected_3d)} points in 3D manifold")

    def _refresh_all(self):
        self._update_manifold()
        self._update_features()
        self._update_2d()
        self._update_scree()
        self._update_heatmap()
        self._update_stats()
        self._show_spectro(0, 2)

    def _on_filter(self):
        if self.pipeline.projected_3d is not None:
            self._update_manifold(); self._update_features(); self._update_2d()

    def _on_param_change(self):
        p = self.ctrl.get_params()
        if p["show_clusters"] and self.pipeline.projected_3d is not None:
            self.pipeline.compute_clusters(p["cluster_eps"])
        if self.pipeline.projected_3d is not None:
            self._update_manifold()

    def _update_manifold(self):
        p = self.ctrl.get_params()
        sp_f = ct_f = None
        sp_sel = [i for i,c in enumerate(self.ctrl.sp_cb) if c.isChecked()]
        ct_sel = [i for i,c in enumerate(self.ctrl.ct_cb) if c.isChecked()]
        if len(sp_sel) < len(SPECIES):
            sp_f = sp_sel if len(sp_sel) > 1 else sp_sel[0]
        if len(ct_sel) < len(CALL_TYPES):
            ct_f = ct_sel if len(ct_sel) > 1 else ct_sel[0]
        self.mfold.update_plot(
            self.pipeline.projected_3d, self.pipeline.call_type_ids,
            self.pipeline.species_ids, paths=self.pipeline.path_indices,
            show_paths=p["show_paths"], hl_sp=sp_f, hl_ct=ct_f,
            time_frac=self.ctrl.get_time_frac(),
            show_clusters=p["show_clusters"],
            cluster_labels=self.pipeline.cluster_labels,
            highlight_idx=self.highlight_idx)

    def _update_features(self):
        self.btm.feat_cv.update_plot(self.pipeline.scaled_features,
                                     self.pipeline.call_type_ids)

    def _update_2d(self):
        sp_sel = [i for i,c in enumerate(self.ctrl.sp_cb) if c.isChecked()]
        ct_sel = [i for i,c in enumerate(self.ctrl.ct_cb) if c.isChecked()]
        sp_f = sp_sel if len(sp_sel) < len(SPECIES) else None
        ct_f = ct_sel if len(ct_sel) < len(CALL_TYPES) else None
        self.btm.view2d_cv.update_plot(
            self.pipeline.projected_3d, self.pipeline.call_type_ids,
            self.pipeline.species_ids, hl_sp=sp_f, hl_ct=ct_f,
            highlight_idx=self.highlight_idx)

    def _update_scree(self):
        vr, cv = self.pipeline.get_pca_variance()
        self.btm.scree_cv.update_plot(vr, cv)

    def _update_heatmap(self):
        self.btm.heatmap_cv.update_plot(self.pipeline.get_call_distances())
        c, n = self.pipeline.get_feature_correlation()
        self.btm.corr_cv.update_plot(c, n)

    def _update_stats(self):
        if self.pipeline.raw_features is None: return
        vr, cv = self.pipeline.get_pca_variance()
        var = cv[-1]*100 if cv is not None else 0
        nc = -1
        if self.pipeline.cluster_labels is not None:
            nc = len(set(self.pipeline.cluster_labels)) - (1 if -1 in self.pipeline.cluster_labels else 0)
        self.info.update_stats(len(self.pipeline.raw_features), len(self.pipeline.path_indices),
                               len(set(self.pipeline.species_ids)), var, nc)

    def _show_spectro(self, si, ci):
        key = (si, ci)
        if key in self.pipeline.spectrograms:
            a, sr = self.pipeline.spectrograms[key]
            self.btm.audio_cv.update_plot(a, sr,
                f"{SPECIES[si]['name']} — {CALL_LABELS[CALL_TYPES[ci]]}")

    def _on_point_selected(self, idx):
        self.highlight_idx = idx
        si = self.pipeline.species_ids[idx]
        ci = self.pipeline.call_type_ids[idx]
        self.info.show_point_info(idx, si, ci, self.pipeline.raw_features[idx])
        # Update audio view
        key = (si, ci)
        if key in self.pipeline.spectrograms:
            a, sr = self.pipeline.spectrograms[key]
            self.btm.audio_cv.update_plot(a, sr,
                f"{SPECIES[si]['name']} — {CALL_LABELS[CALL_TYPES[ci]]}")
        self._update_manifold(); self._update_2d()

    def _play_selected(self):
        if self.highlight_idx < 0: return
        si = self.pipeline.species_ids[self.highlight_idx]
        ci = self.pipeline.call_type_ids[self.highlight_idx]
        key = (si, ci)
        if key in self.pipeline.spectrograms:
            self.audio.play(self.pipeline.spectrograms[key][0])
            self.info.audio_status.setText("Audio: ▶ playing…")
            QTimer.singleShot(1500, lambda: self.info.audio_status.setText(
                "Audio: ✓ ready" if HAS_AUDIO else "Audio: ✗ unavailable"))

    # ── Animation ────────────────────────────────────────────
    def _start_anim(self):
        if self.pipeline.projected_3d is None: return
        self.ctrl.sl_time.setValue(0)
        self.anim_timer.start()

    def _stop_anim(self):
        self.anim_timer.stop()
        self.ctrl.sl_time.setValue(100)

    def _anim_step(self):
        v = self.ctrl.sl_time.value()
        speed = self.ctrl.sl_speed.value()
        if v >= 100:
            self.anim_timer.stop(); return
        self.ctrl.sl_time.setValue(min(v + speed, 100))

    # ── Export ───────────────────────────────────────────────
    def _export(self, kind):
        if self.pipeline.projected_3d is None:
            self.statusBar().showMessage("No data to export."); return
        if kind == "Save PNG":
            path, _ = QFileDialog.getSaveFileName(self, "Save PNG", "manifold.png", "PNG (*.png)")
            if path:
                self.mfold.fig.savefig(path, dpi=200, facecolor=BG, bbox_inches="tight")
                self.statusBar().showMessage(f"Saved: {path}")
        elif kind == "Save CSV":
            path, _ = QFileDialog.getSaveFileName(self, "Save CSV", "manifold.csv", "CSV (*.csv)")
            if path:
                with open(path, "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["x","y","z","species","species_id","call_type","call_type_id","label"])
                    for i in range(len(self.pipeline.projected_3d)):
                        r = self.pipeline.projected_3d[i]
                        w.writerow([f"{r[0]:.4f}",f"{r[1]:.4f}",f"{r[2]:.4f}",
                                    SPECIES[self.pipeline.species_ids[i]]["name"],
                                    self.pipeline.species_ids[i],
                                    CALL_LABELS[CALL_TYPES[self.pipeline.call_type_ids[i]]],
                                    self.pipeline.call_type_ids[i],
                                    self.pipeline.labels[i]])
                self.statusBar().showMessage(f"Saved: {path}")
        elif kind == "Save NPY":
            path, _ = QFileDialog.getSaveFileName(self, "Save NPY", "manifold.npz", "NPZ (*.npz)")
            if path:
                np.savez(path,
                         coords=self.pipeline.projected_3d,
                         species_ids=self.pipeline.species_ids,
                         call_type_ids=self.pipeline.call_type_ids,
                         raw_features=self.pipeline.raw_features,
                         scaled_features=self.pipeline.scaled_features)
                self.statusBar().showMessage(f"Saved: {path}")

# ═══════════════════════════════════════════════════════════════
# Entry Point
# ═══════════════════════════════════════════════════════════════
def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    pal = QPalette()
    for role, color in [
        (QPalette.ColorRole.Window, BG), (QPalette.ColorRole.WindowText, TEXT_C),
        (QPalette.ColorRole.Base, "#12121e"), (QPalette.ColorRole.AlternateBase, BG),
        (QPalette.ColorRole.ToolTipBase, "#1a1a2e"), (QPalette.ColorRole.ToolTipText, TEXT_C),
        (QPalette.ColorRole.Text, TEXT_C), (QPalette.ColorRole.Button, "#1a1a2e"),
        (QPalette.ColorRole.ButtonText, TEXT_C), (QPalette.ColorRole.Highlight, ACCENT),
        (QPalette.ColorRole.HighlightedText, "#ffffff"),
    ]:
        pal.setColor(role, QColor(color))
    app.setPalette(pal)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()