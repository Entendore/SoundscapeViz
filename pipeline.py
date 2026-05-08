"""
Data processing pipeline for acoustic manifold analysis.
Handles dataset generation, feature scaling, PCA, UMAP, and clustering.
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.metrics import pairwise_distances
from config import SAMPLE_RATE, N_MELS, N_CALLS_DEFAULT, CALL_TYPES, CALL_LABELS, SPECIES
from audio_processing import extract_features, resample_features
from synthesis import generate_call, add_variation

try:
    from umap import UMAP
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False


class AcousticPipeline:
    """Complete data pipeline for acoustic feature analysis and manifold learning."""
    
    def __init__(self, sr: int = SAMPLE_RATE):
        self.sr = sr
        self.raw_features = None
        self.scaled_features = None
        self.projected_3d = None
        self.labels = None
        self.species_ids = None
        self.call_type_ids = None
        self.path_indices = []
        self.spectrograms = {}
        self.temporal_order = None
        self.cluster_labels = None
        self._pca = None
        self.n_generated_calls = 0
    
    def generate_dataset(self, species_indices: list = None,
                        n_calls: int = N_CALLS_DEFAULT) -> np.ndarray:
        """Generate synthetic bird call dataset."""
        if species_indices is None:
            species_indices = list(range(len(SPECIES)))
        
        all_features = []
        all_species = []
        all_call_types = []
        all_paths = []
        
        self.spectrograms = {}
        offset = 0
        self.n_generated_calls = 0
        
        for sp_idx in species_indices:
            sp = SPECIES[sp_idx]
            
            for ct_idx, call_type in enumerate(CALL_TYPES):
                dist_weight = sp["p"]["dist"][ct_idx]
                n_this_type = max(2, int(n_calls * dist_weight))
                
                for _ in range(n_this_type):
                    duration = np.random.uniform(0.15, 0.6)
                    varied_params = add_variation(sp["p"], variation=0.15)
                    audio = generate_call(call_type, self.sr, duration, varied_params)
                    
                    key = (sp_idx, ct_idx)
                    if key not in self.spectrograms:
                        self.spectrograms[key] = (audio, self.sr)
                    
                    features = extract_features(audio, self.sr, N_MELS)
                    if len(features) > 15:
                        features = resample_features(features, 15)
                    
                    n_frames = len(features)
                    all_features.append(features)
                    all_species.extend([sp_idx] * n_frames)
                    all_call_types.extend([ct_idx] * n_frames)
                    all_paths.append(list(range(offset, offset + n_frames)))
                    offset += n_frames
                    self.n_generated_calls += 1
        
        if not all_features:
            self.raw_features = np.zeros((0, 18))
            self.species_ids = np.array([], dtype=int)
            self.call_type_ids = np.array([], dtype=int)
            self.path_indices = []
            self.labels = np.array([])
            self.temporal_order = np.array([])
            return self.raw_features
        
        self.raw_features = np.vstack(all_features)
        self.species_ids = np.array(all_species)
        self.call_type_ids = np.array(all_call_types)
        self.path_indices = all_paths
        
        self.labels = np.array([
            f"{SPECIES[s]['name']} – {CALL_LABELS[CALL_TYPES[c]]}"
            for s, c in zip(all_species, all_call_types)
        ])
        
        self.temporal_order = np.zeros(offset)
        for i, path in enumerate(all_paths):
            self.temporal_order[path] = np.linspace(i, i + 1, len(path))
        
        max_val = self.temporal_order.max()
        self.temporal_order = self.temporal_order / max_val if max_val > 0 else np.ones(offset)
        
        return self.raw_features
    
    def project(self, n_neighbors: int = 15, min_dist: float = 0.1,
                pca_dims: int = 10) -> np.ndarray:
        """Project features to 3D using PCA + UMAP (or t-SNE fallback)."""
        if self.raw_features is None or len(self.raw_features) == 0:
            return None
        
        self.scaled_features = StandardScaler().fit_transform(self.raw_features)
        
        n_dims = min(pca_dims, self.scaled_features.shape[1], self.scaled_features.shape[0])
        self._pca = PCA(n_components=n_dims)
        pca_data = self._pca.fit_transform(self.scaled_features)
        
        if HAS_UMAP:
            reducer = UMAP(n_components=3, n_neighbors=n_neighbors,
                          min_dist=min_dist, metric="euclidean", random_state=42)
            self.projected_3d = reducer.fit_transform(pca_data)
        else:
            from sklearn.manifold import TSNE
            perplexity = min(n_neighbors, 30)
            if self.scaled_features.shape[0] > perplexity:
                reducer = TSNE(n_components=3, perplexity=perplexity, random_state=42)
                self.projected_3d = reducer.fit_transform(pca_data)
            else:
                self.projected_3d = pca_data[:, :3]
        
        return self.projected_3d
    
    def compute_clusters(self, eps: float = 1.5) -> np.ndarray:
        """Compute DBSCAN clusters on projected data."""
        if self.projected_3d is None or len(self.projected_3d) == 0:
            self.cluster_labels = None
            return None
        
        min_samples = max(2, min(5, len(self.projected_3d) // 10))
        self.cluster_labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(self.projected_3d)
        return self.cluster_labels
    
    def get_call_distances(self) -> np.ndarray:
        """Compute mean pairwise distances between call type centroids."""
        if self.projected_3d is None or len(self.projected_3d) == 0:
            return None
        
        distances = np.zeros((4, 4))
        for i in range(4):
            for j in range(4):
                pts_i = self.projected_3d[self.call_type_ids == i]
                pts_j = self.projected_3d[self.call_type_ids == j]
                if len(pts_i) > 0 and len(pts_j) > 0:
                    distances[i, j] = np.mean(pairwise_distances(pts_i, pts_j))
        return distances
    
    def get_feature_correlation(self) -> tuple:
        """Compute feature correlation matrix."""
        if self.scaled_features is None or len(self.scaled_features) == 0:
            return None, None
        
        correlation = np.corrcoef(self.scaled_features.T)
        names = ["Centroid", "Spread", "Flux", "Rolloff", "Flatness"]
        names += [f"MFCC-{i + 1}" for i in range(13)]
        return correlation, names
    
    def get_pca_variance(self) -> tuple:
        """Get PCA explained variance ratios."""
        if self._pca is None:
            return None, None
        return self._pca.explained_variance_ratio_, np.cumsum(self._pca.explained_variance_ratio_)
    
    def get_n_clusters(self) -> int:
        """Get number of clusters (excluding noise)."""
        if self.cluster_labels is None:
            return -1
        return len(set(self.cluster_labels)) - (1 if -1 in self.cluster_labels else 0)
    
    def get_total_pca_variance(self) -> float:
        """Get total variance explained by PCA."""
        return self._pca.explained_variance_ratio_.sum() * 100 if self._pca else 0.0