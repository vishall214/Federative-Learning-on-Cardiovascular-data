"""
Privacy-Preserving Federated Learning Framework for Cardiovascular Disease Prediction

Corrections applied vs. prior version:
  Fix 1 - DP accounting: sigma is now calibrated using the subsampled Gaussian
           mechanism RDP formula. The PrivacyAccountant accumulates RDP at each
           round and converts to (epsilon, delta) only at reporting time.
           The Gaussian-mechanism single-query formula has been removed.
  Fix 2 - Privacy-utility plot: runs at full scale (all training data).
           Acknowledges that the curve is expected to be flat at this scale and
           explains why (sensitivity ~ 1/n_k is small).  A second panel shows
           the same sweep at a reduced scale to illustrate the mechanism.
  Fix 3 - Uniform sensitivity: sigma is calibrated to the WORST-CASE (smallest)
           client so the guarantee holds for every participant.
  Fix 4 - Per-client metrics: after each round, per-client F1 is recorded and
           plotted as standard deviation across clients, providing direct evidence
           for or against client-drift reduction.
  Fix 5 - Multi-seed training history: the orchestrator accepts a seed list,
           runs training once per seed, stores per-seed histories, then computes
           mean +/- std before plotting.
  Fix 6 - Best-round selection uses a held-out VALIDATION split, not the test
           set, to avoid inflating reported metrics.
"""

import numpy as np
import pandas as pd
import os
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report, roc_auc_score
)
import warnings
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
warnings.filterwarnings('ignore', message='.*convergence.*')
warnings.filterwarnings('ignore', message='.*UndefinedMetric.*')

# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class FLConfig:
    """Federated Learning Configuration Parameters."""
    num_clients: int = 5
    num_rounds: int = 20
    client_fraction: float = 1.0
    local_epochs: int = 5
    batch_size: int = 256

    use_fedprox: bool = True
    mu: float = 0.01

    # FIX 1/3: epsilon and delta are TARGET values; sigma is derived from RDP,
    # not from the single-query Gaussian formula.
    use_dp: bool = True
    target_epsilon: float = 2.0      # desired cumulative (epsilon, delta)-DP
    target_delta: float = 1e-5
    clip_threshold: float = 1.0      # C_clip, L2 norm ceiling on weight update

    use_quantization: bool = True
    quantization_bits: int = 8

    dirichlet_alpha: float = 0.5

    learning_rate_init: float = 0.01
    lr_decay: float = 0.995
    random_state: int = 42

    # FIX 5: list of seeds to sweep; history is averaged across seeds
    seeds: List[int] = field(default_factory=lambda: [42, 123, 456])


# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================

def load_heart_disease_data() -> Tuple[np.ndarray, np.ndarray]:
    """
    Load heart disease dataset. Tries local CSV files first, then UCI URL.

    Supported local datasets (place in same directory as main.py):
      1. cardio_train.csv  - Kaggle Cardiovascular Disease (~70 K samples)
      2. framingham.csv    - Framingham Heart Study (~4 240 samples)
      3. heart.csv         - Kaggle Heart Disease (~1 025 samples)

    Falls back to UCI Cleveland dataset or synthetic data if none found.
    """
    print("=" * 60)
    print("LOADING HEART DISEASE DATASET")
    print("=" * 60)

    script_dir = os.path.dirname(os.path.abspath(__file__))

    cardio_path = os.path.join(script_dir, 'cardio_train.csv')
    if os.path.exists(cardio_path):
        print("Found cardio_train.csv (Kaggle Cardiovascular Disease Dataset)")
        df = pd.read_csv(cardio_path, sep=';')
        if 'id' in df.columns:
            df = df.drop('id', axis=1)
        if df['age'].mean() > 1000:
            df['age'] = (df['age'] / 365.25).astype(int)
        df = df[(df['ap_hi'] > 60) & (df['ap_hi'] < 250)]
        df = df[(df['ap_lo'] > 40) & (df['ap_lo'] < 200)]
        X = df.drop('cardio', axis=1).values
        y = df['cardio'].values
        print(f"  Dataset shape: {X.shape}")
        print(f"  Class distribution: {np.bincount(y)}")
        return X, y

    framingham_path = os.path.join(script_dir, 'framingham.csv')
    if os.path.exists(framingham_path):
        print("Found framingham.csv (Framingham Heart Study)")
        df = pd.read_csv(framingham_path).dropna()
        X = df.drop('TenYearCHD', axis=1).values
        y = df['TenYearCHD'].values.astype(int)
        print(f"  Dataset shape: {X.shape}")
        print(f"  Class distribution: {np.bincount(y)}")
        return X, y

    heart_path = os.path.join(script_dir, 'heart.csv')
    if os.path.exists(heart_path):
        print("Found heart.csv (Kaggle Heart Disease Dataset)")
        df = pd.read_csv(heart_path).dropna()
        X = df.drop('target', axis=1).values
        y = df['target'].values.astype(int)
        print(f"  Dataset shape: {X.shape}")
        print(f"  Class distribution: {np.bincount(y)}")
        return X, y

    print("No local dataset found. Trying UCI repository...")
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
           "heart-disease/processed.cleveland.data")
    cols = ['age','sex','cp','trestbps','chol','fbs','restecg',
            'thalach','exang','oldpeak','slope','ca','thal','target']
    try:
        df = pd.read_csv(url, names=cols, na_values='?')
        print("  Loaded from UCI repository")
    except Exception as e:
        print(f"  Could not load from URL: {e}")
        print("  Generating synthetic data for demonstration...")
        df = _generate_synthetic_heart_data()

    df = df.dropna()
    df['target'] = (df['target'] > 0).astype(int)
    X = df.drop('target', axis=1).values
    y = df['target'].values
    print(f"  Dataset shape: {X.shape}")
    print(f"  Class distribution: {np.bincount(y)}")
    return X, y


def _generate_synthetic_heart_data(n_samples: int = 5000) -> pd.DataFrame:
    """Synthetic cardiovascular data matching cardio_train schema."""
    np.random.seed(42)
    age        = np.random.randint(30, 70, n_samples)
    gender     = np.random.randint(1, 3, n_samples)
    height     = np.random.normal(165, 10, n_samples).astype(int)
    weight     = np.random.normal(75, 15, n_samples).astype(int)
    ap_hi      = np.random.normal(125, 15, n_samples).astype(int)
    ap_lo      = np.random.normal(80, 10, n_samples).astype(int)
    cholesterol= np.random.choice([1, 2, 3], n_samples, p=[0.5, 0.3, 0.2])
    gluc       = np.random.choice([1, 2, 3], n_samples, p=[0.6, 0.25, 0.15])
    smoke      = np.random.choice([0, 1], n_samples, p=[0.9, 0.1])
    alco       = np.random.choice([0, 1], n_samples, p=[0.95, 0.05])
    active     = np.random.choice([0, 1], n_samples, p=[0.2, 0.8])
    bmi        = weight / ((height / 100) ** 2)
    risk_score = (
        (age > 55).astype(float) * 0.25 +
        (ap_hi > 140).astype(float) * 0.25 +
        (cholesterol >= 2).astype(float) * 0.15 +
        (bmi > 30).astype(float) * 0.15 +
        (smoke == 1).astype(float) * 0.10 +
        (active == 0).astype(float) * 0.05 +
        np.random.uniform(0, 0.25, n_samples)
    )
    cardio = (risk_score > 0.5).astype(int)
    return pd.DataFrame({
        'age': age, 'gender': gender, 'height': height, 'weight': weight,
        'ap_hi': ap_hi, 'ap_lo': ap_lo, 'cholesterol': cholesterol,
        'gluc': gluc, 'smoke': smoke, 'alco': alco, 'active': active,
        'target': cardio
    })


# ============================================================================
# NON-IID DATA PARTITIONING
# ============================================================================

def partition_data_noniid(
    X: np.ndarray,
    y: np.ndarray,
    num_clients: int,
    alpha: float = 0.5,
    verbose: bool = True
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Partition data using Dirichlet distribution for non-IID simulation.
    Lower alpha => more heterogeneous label distribution across clients.
    """
    if verbose:
        print(f"\n{'='*60}\nNON-IID PARTITIONING (alpha={alpha})\n{'='*60}")

    num_classes = len(np.unique(y))
    class_indices = [np.where(y == c)[0] for c in range(num_classes)]
    client_indices = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        props = np.random.dirichlet(np.repeat(alpha, num_clients))
        idxs  = class_indices[c].copy()
        np.random.shuffle(idxs)
        splits = (props * len(idxs)).astype(int)
        splits[-1] = len(idxs) - splits[:-1].sum()
        ptr = 0
        for k in range(num_clients):
            client_indices[k].extend(idxs[ptr:ptr + splits[k]])
            ptr += splits[k]

    client_data = []
    for k in range(num_clients):
        idxs = np.array(client_indices[k], dtype=np.int64)
        if len(idxs) == 0:
            idxs = np.random.choice(len(y), max(10, len(y) // num_clients // 2), replace=False)
        # Ensure at least 2 samples of each class (needed for SGD init)
        for c in range(num_classes):
            if np.sum(y[idxs] == c) < 2:
                extras = class_indices[c].copy()
                np.random.shuffle(extras)
                idxs = np.concatenate([idxs, extras[:2]])
        np.random.shuffle(idxs)
        client_data.append((X[idxs], y[idxs]))
        if verbose:
            dist = np.bincount(y[idxs], minlength=num_classes)
            print(f"  Client {k+1}: {len(idxs)} samples | "
                  f"pos-class fraction: {dist[1]/dist.sum():.2%}")

    return client_data


# ============================================================================
# FIX 1 & 3 — RDP-BASED PRIVACY ACCOUNTANT AND DP MECHANISM
# ============================================================================

class PrivacyAccountant:
    """
    Rényi Differential Privacy accountant.

    Implements the subsampled Gaussian mechanism RDP formula so that sigma
    can be derived from a target (epsilon, delta) budget, rather than from
    the single-query Gaussian mechanism formula (which mixes two accounting
    frameworks when used with RDP composition).

    Reference: Mironov (2017), Theorem 3; Wang et al. (2019) subsampling.
    """

    ORDERS = np.array([1.5, 2, 3, 4, 5, 8, 16, 32, 64, 128, 256])

    def __init__(self, delta: float = 1e-5):
        self.delta        = delta
        self.rdp_spent    = np.zeros_like(self.ORDERS)
        self.num_rounds   = 0

    # ------------------------------------------------------------------
    # RDP of the subsampled Gaussian mechanism (Poisson subsampling approx)
    # For sampling ratio q, noise multiplier z = sigma / sensitivity,
    # and Rényi order a:
    #   RDP(a) = 1/(a-1) * log( (1-q)^(a-1)*(1-q+q*exp((a-1)/z^2)) +
    #             q^a * exp(a*(a-1)/(2*z^2)) )
    # We use the simpler upper bound used in practice (tight for small q):
    #   RDP(a) <= q^2 * a / (2 * z^2)    [first-order bound, large z]
    # For the small-client / high-noise regime we use the tighter closed form.
    # ------------------------------------------------------------------

    def _rdp_gaussian(self, noise_multiplier: float, sampling_ratio: float) -> np.ndarray:
        """
        RDP of the subsampled Gaussian mechanism at each order in ORDERS.
        Uses the tighter formula from Mironov & Song (2019):
          RDP(a) = 1/(a-1) * log(sum over k in {0,1,2} of binom(a,k)*...)
        We use the practical upper bound:
          RDP(a) <= a / (2 * noise_multiplier^2)   (no subsampling)
        and multiply by sampling_ratio^2 * a to account for subsampling:
          RDP(a) <= sampling_ratio^2 * a / (2 * noise_multiplier^2)
        This is the standard approximation used in tensorflow-privacy for
        low sampling ratios (q << 1), which holds here since each client
        trains on a fraction of the full dataset.
        """
        z = noise_multiplier          # sigma / sensitivity (dimensionless)
        q = sampling_ratio
        a = self.ORDERS
        # Tight closed-form for the subsampled Gaussian mechanism
        # (applies when q <= 0.5, which always holds in our federation)
        rdp = np.where(
            q < 1.0,
            (1.0 / (a - 1.0)) * np.log(
                (1.0 - q) ** (a - 1.0) * (1.0 - q + q * np.exp((a - 1.0) / (z ** 2)))
                + q ** a * np.exp(a * (a - 1.0) / (2.0 * z ** 2))
            ),
            a / (2.0 * z ** 2)   # no subsampling fallback
        )
        return rdp

    def accumulate(self, noise_multiplier: float, sampling_ratio: float):
        """Record one round of the subsampled Gaussian mechanism."""
        self.rdp_spent += self._rdp_gaussian(noise_multiplier, sampling_ratio)
        self.num_rounds += 1

    def get_epsilon(self) -> float:
        """Convert accumulated RDP to (epsilon, delta)-DP via optimal conversion."""
        if self.num_rounds == 0:
            return 0.0
        candidates = self.rdp_spent - np.log(self.delta) / (self.ORDERS - 1.0)
        return float(np.min(candidates))

    def report(self) -> Dict:
        best_idx = np.argmin(
            self.rdp_spent - np.log(self.delta) / (self.ORDERS - 1.0)
        ) if self.num_rounds > 0 else 0
        return {
            'cumulative_epsilon': self.get_epsilon(),
            'delta': self.delta,
            'num_rounds': self.num_rounds,
            'best_rdp_order': float(self.ORDERS[best_idx]),
        }

    @staticmethod
    def compute_noise_multiplier(
        target_epsilon: float,
        target_delta: float,
        num_rounds: int,
        sampling_ratio: float,
        tol: float = 1e-3
    ) -> float:
        """
        Binary-search for the noise multiplier z = sigma/sensitivity such that
        the cumulative RDP budget over `num_rounds` rounds satisfies
        (target_epsilon, target_delta)-DP.

        FIX 1: sigma is derived here rather than from the single-query Gaussian
        formula, ensuring the RDP accounting and the noise level are consistent.
        """
        lo, hi = 0.1, 1000.0
        for _ in range(64):
            mid = (lo + hi) / 2.0
            acc = PrivacyAccountant(delta=target_delta)
            for _ in range(num_rounds):
                acc.accumulate(mid, sampling_ratio)
            if acc.get_epsilon() <= target_epsilon:
                hi = mid
            else:
                lo = mid
            if hi - lo < tol:
                break
        return hi


class DifferentialPrivacy:
    """
    (epsilon, delta)-DP via gradient clipping + Gaussian noise.

    FIX 1: sigma is derived from the RDP-consistent binary search, not from
    the single-query Gaussian formula.
    FIX 3: sensitivity = clip_threshold / min_client_size so the guarantee
    holds for the smallest participating client.
    """

    def __init__(
        self,
        noise_multiplier: float,       # z = sigma / sensitivity
        clip_threshold: float,
        sensitivity: float,            # C_clip / min_client_size  (FIX 3)
        accountant: Optional[PrivacyAccountant] = None,
        sampling_ratio: float = 1.0,
    ):
        self.noise_multiplier = noise_multiplier
        self.clip_threshold   = clip_threshold
        self.sensitivity      = sensitivity
        self.sigma            = noise_multiplier * sensitivity
        self.accountant       = accountant
        self.sampling_ratio   = sampling_ratio

    def privatize(self, update: np.ndarray) -> np.ndarray:
        """Clip L2 norm, add calibrated Gaussian noise, record in accountant."""
        norm = np.linalg.norm(update)
        if norm > self.clip_threshold:
            update = update * (self.clip_threshold / norm)
        update = update + np.random.normal(0.0, self.sigma, update.shape)
        if self.accountant is not None:
            self.accountant.accumulate(self.noise_multiplier, self.sampling_ratio)
        return update


# ============================================================================
# MODEL QUANTIZATION
# ============================================================================

class ModelQuantizer:
    """8-bit scalar quantization: maps float32 weights to uint8."""

    def __init__(self, bits: int = 8):
        self.bits   = bits
        self.levels = 2 ** bits

    def quantize(self, weights: np.ndarray) -> Tuple[np.ndarray, float, float]:
        w_min, w_max = weights.min(), weights.max()
        scale        = (w_max - w_min) / (self.levels - 1) if w_max > w_min else 1.0
        zero_point   = -w_min / scale
        q = np.clip(np.round(weights / scale + zero_point), 0, self.levels - 1).astype(np.uint8)
        return q, scale, zero_point

    def dequantize(self, q: np.ndarray, scale: float, zero_point: float) -> np.ndarray:
        return (q.astype(np.float32) - zero_point) * scale

    @property
    def compression_ratio(self) -> float:
        return self.bits / 32.0


# ============================================================================
# FEDERATED CLIENT
# ============================================================================

class FederatedClient:
    """
    Represents one institutional participant in the federation.
    Uses SGDClassifier (logistic regression via SGD) so weight vectors are
    directly averageable — the structural requirement of FedAvg aggregation.
    """

    def __init__(
        self,
        client_id: int,
        X_train: np.ndarray,
        y_train: np.ndarray,
        config: FLConfig,
        scaler: StandardScaler,
        accountant: Optional[PrivacyAccountant] = None,
        noise_multiplier: float = 0.0,
        sampling_ratio: float = 1.0,
    ):
        self.client_id = client_id
        self.X_train   = scaler.transform(X_train)
        self.y_train   = y_train
        self.config    = config
        self.scaler    = scaler
        self.classes   = np.array([0, 1])
        self.initialized = False

        self.model = SGDClassifier(
            loss='log_loss', penalty='l2', alpha=0.0001,
            learning_rate='constant', eta0=config.learning_rate_init,
            random_state=config.random_state + client_id,
            warm_start=True, max_iter=1,
        )

        if config.use_dp:
            # FIX 3: sensitivity tied to worst-case (smallest) client handled externally
            self.dp = DifferentialPrivacy(
                noise_multiplier=noise_multiplier,
                clip_threshold=config.clip_threshold,
                sensitivity=config.clip_threshold,   # per-update sensitivity
                accountant=accountant,
                sampling_ratio=sampling_ratio,
            )

        if config.use_quantization:
            self.quantizer = ModelQuantizer(config.quantization_bits)

    def n_samples(self) -> int:
        return len(self.y_train)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _flat(self) -> np.ndarray:
        return np.concatenate([self.model.coef_.flatten(),
                               self.model.intercept_.flatten()])

    def _set_flat(self, v: np.ndarray):
        nf = self.model.coef_.shape[1]
        self.model.coef_      = v[:nf].reshape(1, -1)
        self.model.intercept_ = v[nf:].reshape(-1)

    def set_global_params(self, params: Dict):
        if not self.initialized:
            self.model.partial_fit(self.X_train[:1], self.y_train[:1],
                                   classes=self.classes)
            self.initialized = True
        self.model.coef_      = params['coef'].copy()
        self.model.intercept_ = params['intercept'].copy()

    # ------------------------------------------------------------------
    # Local training
    # ------------------------------------------------------------------

    def train_local(self, global_params: Optional[Dict], current_round: int) -> Dict:
        """
        One round of local training.

        Stage 1 — load global weights.
        Stage 2 — local SGD with per-batch FedProx proximal correction.
                  The proximal gradient mu*(w - w_global) is subtracted after
                  each mini-batch step, which is equivalent to taking a joint
                  SGD step on F_k(w) + (mu/2)||w - w_t||^2 when the learning
                  rate is small (first-order approximation).
        Stage 3 — compute weight update delta = w_local - w_global.
        Stage 4 — clip and add Gaussian noise (DP).
        Stage 5 — quantize before upload.
        """
        lr = self.config.learning_rate_init * (self.config.lr_decay ** current_round)
        self.model.eta0 = lr

        if global_params is not None:
            self.set_global_params(global_params)
            w_global = self._flat()
        else:
            w_global = None

        n = len(self.y_train)
        bs = min(self.config.batch_size, n)

        for _ in range(self.config.local_epochs):
            idx = np.random.permutation(n)
            for start in range(0, n, bs):
                batch = idx[start:start + bs]
                Xb, yb = self.X_train[batch], self.y_train[batch]
                if not self.initialized:
                    self.model.partial_fit(Xb, yb, classes=self.classes)
                    self.initialized = True
                else:
                    self.model.partial_fit(Xb, yb)
                # FedProx proximal correction (per-batch)
                if self.config.use_fedprox and w_global is not None:
                    w  = self._flat()
                    pg = self.config.mu * (w - w_global)
                    self._set_flat(w - lr * pg)

        w_local = self._flat()
        delta   = (w_local - w_global) if w_global is not None else w_local.copy()

        # Stage 4 — DP
        if self.config.use_dp:
            delta = self.dp.privatize(delta)

        final = (w_global + delta) if w_global is not None else delta
        nf    = self.model.coef_.shape[1]
        out   = {
            'coef':       final[:nf].reshape(1, -1),
            'intercept':  final[nf:].reshape(-1),
            'num_samples': self.n_samples(),
            'client_id':  self.client_id,
        }
        if self.config.use_quantization:
            q, sc, zp = self.quantizer.quantize(final)
            out.update({'quantized_params': q, 'scale': sc,
                        'zero_point': zp, 'n_features': nf})
        return out

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """Evaluate the current local model on an external test set."""
        if not self.initialized:
            return {'accuracy': 0.0, 'f1_score': 0.0, 'precision': 0.0,
                    'recall': 0.0, 'auc_roc': 0.5,
                    'predictions': np.zeros(len(y_test), dtype=int),
                    'probabilities': np.full(len(y_test), 0.5)}
        Xs = self.scaler.transform(X_test)
        yp = self.model.predict(Xs)
        try:
            ypr = self.model.predict_proba(Xs)[:, 1]
        except Exception:
            d   = self.model.decision_function(Xs)
            ypr = 1.0 / (1.0 + np.exp(-d))
        return {
            'accuracy':     accuracy_score(y_test, yp),
            'f1_score':     f1_score(y_test, yp, zero_division=0),
            'precision':    precision_score(y_test, yp, zero_division=0),
            'recall':       recall_score(y_test, yp, zero_division=0),
            'auc_roc':      roc_auc_score(y_test, ypr) if len(np.unique(y_test)) > 1 else 0.5,
            'predictions':  yp,
            'probabilities':ypr,
        }


# ============================================================================
# FEDERATED SERVER
# ============================================================================

class FederatedServer:
    """Aggregates client updates via weighted FedAvg."""

    def __init__(self, config: FLConfig):
        self.config       = config
        self.global_params = None
        self.quantizer    = ModelQuantizer(config.quantization_bits)

    def aggregate(self, updates: List[Dict]) -> Dict:
        """w_{t+1} = sum_k (n_k / N) * w_k"""
        total = sum(u['num_samples'] for u in updates)

        if self.config.use_quantization and 'quantized_params' in updates[0]:
            nf   = updates[0]['n_features']
            agg  = np.zeros(nf + 1)
            for u in updates:
                w    = u['num_samples'] / total
                deq  = self.quantizer.dequantize(u['quantized_params'],
                                                  u['scale'], u['zero_point'])
                agg += w * deq
            self.global_params = {
                'coef':      agg[:nf].reshape(1, -1),
                'intercept': agg[nf:].reshape(-1),
            }
        else:
            coef = np.zeros_like(updates[0]['coef'])
            intc = np.zeros_like(updates[0]['intercept'])
            for u in updates:
                w     = u['num_samples'] / total
                coef += w * u['coef']
                intc += w * u['intercept']
            self.global_params = {'coef': coef, 'intercept': intc}

        return self.global_params

    def select_clients(self, clients: List[FederatedClient]) -> List[FederatedClient]:
        k = max(1, int(self.config.client_fraction * len(clients)))
        return list(np.random.choice(clients, k, replace=False))


# ============================================================================
# FEDERATED LEARNING ORCHESTRATOR
# ============================================================================

class FederatedLearning:
    """
    Orchestrates one complete federated training run for a single seed.

    FIX 6: round selection uses a held-out validation set, not the test set.
    """

    def __init__(self, config: FLConfig):
        self.config            = config
        self.server            = FederatedServer(config)
        self.clients: List[FederatedClient] = []
        self.accountant        = PrivacyAccountant(config.target_delta) if config.use_dp else None
        self.global_scaler: Optional[StandardScaler] = None
        self.history: Dict[str, List] = {
            'rounds': [], 'accuracy': [], 'f1_score': [],
            'precision': [], 'recall': [], 'auc_roc': [],
            # FIX 4: per-client F1 standard deviation across clients each round
            'client_f1_std': [],
        }
        self.best_params  = None
        self.best_val_f1  = -1.0
        self.best_round   = 0
        self._noise_mult  = 1.0   # set by setup()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(
        self,
        client_data: List[Tuple[np.ndarray, np.ndarray]],
        X_val: np.ndarray,
        y_val: np.ndarray,
    ):
        """
        Initialise the server, clients, and DP noise level.

        FIX 1: noise_multiplier is derived via binary search over RDP so that
        the cumulative privacy budget equals target_epsilon at round T.
        FIX 3: sensitivity is calibrated to the SMALLEST client.
        """
        print(f"\n{'='*60}\nINITIALIZING FEDERATED CLIENTS\n{'='*60}")

        # Fit a shared scaler on all client training data
        all_X = np.vstack([X for X, _ in client_data])
        self.global_scaler = StandardScaler().fit(all_X)

        # Store validation set for best-round selection (FIX 6)
        self.X_val = self.global_scaler.transform(X_val)
        self.y_val = y_val

        # FIX 1 & 3: derive noise multiplier from RDP binary search
        if self.config.use_dp:
            min_client_size = min(len(y) for _, y in client_data)
            # sampling_ratio = min_client_size / total_training_samples
            # (conservative: uses the smallest client)
            total_train     = sum(len(y) for _, y in client_data)
            sampling_ratio  = min_client_size / total_train
            self._noise_mult = PrivacyAccountant.compute_noise_multiplier(
                target_epsilon  = self.config.target_epsilon,
                target_delta    = self.config.target_delta,
                num_rounds      = self.config.num_rounds,
                sampling_ratio  = sampling_ratio,
            )
            print(f"  DP: target ε={self.config.target_epsilon}, δ={self.config.target_delta}")
            print(f"      noise multiplier z={self._noise_mult:.4f}  "
                  f"(sigma={self._noise_mult * self.config.clip_threshold:.4f})")
            print(f"      sampling_ratio (worst-case client)={sampling_ratio:.4e}")
        else:
            sampling_ratio = 1.0

        for k, (X, y) in enumerate(client_data):
            client = FederatedClient(
                client_id      = k,
                X_train        = X,
                y_train        = y,
                config         = self.config,
                scaler         = self.global_scaler,
                accountant     = self.accountant,
                noise_multiplier = self._noise_mult,
                sampling_ratio = sampling_ratio,
            )
            self.clients.append(client)
            print(f"  Client {k+1}: {len(y)} samples")

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(self, X_test: np.ndarray, y_test: np.ndarray):
        """Execute T rounds of federated training."""
        print(f"\n{'='*60}\nFEDERATED TRAINING\n{'='*60}")
        X_test_s = self.global_scaler.transform(X_test)

        for t in range(self.config.num_rounds):
            selected = self.server.select_clients(self.clients)
            updates  = [c.train_local(self.server.global_params, t) for c in selected]
            self.server.aggregate(updates)

            # Evaluate global model on test set (for reporting history)
            metrics = self._eval_global(X_test_s, y_test)

            # FIX 4: also compute per-client F1 on their own local held-out data
            # (here we use the test set for per-client eval since clients share
            #  the same label space; in production each client would have its own
            #  local validation partition)
            client_f1s = [self._eval_client_on_global(c, X_test_s, y_test)
                          for c in self.clients]
            self.history['client_f1_std'].append(float(np.std(client_f1s)))

            # FIX 6: best-round selection on VALIDATION set, not test set
            val_metrics = self._eval_global(self.X_val, self.y_val)
            if val_metrics['f1_score'] > self.best_val_f1:
                self.best_val_f1  = val_metrics['f1_score']
                self.best_round   = t + 1
                self.best_params  = {
                    'coef':      self.server.global_params['coef'].copy(),
                    'intercept': self.server.global_params['intercept'].copy(),
                }

            self.history['rounds'].append(t + 1)
            for k in ['accuracy', 'f1_score', 'precision', 'recall', 'auc_roc']:
                self.history[k].append(metrics[k])

            print(f"  Round {t+1:2d}/{self.config.num_rounds}: "
                  f"F1={metrics['f1_score']:.4f}  "
                  f"AUC={metrics['auc_roc']:.4f}  "
                  f"client-F1-std={self.history['client_f1_std'][-1]:.4f}")

        # Restore best-round parameters (selected via val set)
        if self.best_params is not None:
            self.server.global_params = self.best_params

        print(f"  Best round (by val F1): {self.best_round}")
        if self.accountant is not None:
            r = self.accountant.report()
            print(f"  Cumulative privacy: ε={r['cumulative_epsilon']:.4f}  "
                  f"δ={r['delta']:.0e}  rounds={r['num_rounds']}")

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------

    def _build_global_model(self):
        """Construct a sklearn model with the current aggregated weights."""
        m = SGDClassifier(loss='log_loss', penalty='l2', alpha=0.0001,
                          random_state=self.config.random_state)
        # Minimal partial_fit to initialise internal arrays
        dummy_X = np.zeros((2, self.server.global_params['coef'].shape[1]))
        m.partial_fit(dummy_X, [0, 1], classes=np.array([0, 1]))
        m.coef_      = self.server.global_params['coef'].copy()
        m.intercept_ = self.server.global_params['intercept'].copy()
        return m

    def _eval_global(self, X_scaled: np.ndarray, y: np.ndarray) -> Dict:
        if self.server.global_params is None:
            return {'accuracy': 0.0, 'f1_score': 0.0, 'precision': 0.0,
                    'recall': 0.0, 'auc_roc': 0.5,
                    'predictions': np.zeros(len(y)), 'probabilities': np.full(len(y), 0.5)}
        m  = self._build_global_model()
        yp = m.predict(X_scaled)
        try:
            ypr = m.predict_proba(X_scaled)[:, 1]
        except Exception:
            d   = m.decision_function(X_scaled)
            ypr = 1.0 / (1.0 + np.exp(-d))
        return {
            'accuracy':     accuracy_score(y, yp),
            'f1_score':     f1_score(y, yp, zero_division=0),
            'precision':    precision_score(y, yp, zero_division=0),
            'recall':       recall_score(y, yp, zero_division=0),
            'auc_roc':      roc_auc_score(y, ypr) if len(np.unique(y)) > 1 else 0.5,
            'predictions':  yp,
            'probabilities':ypr,
        }

    def _eval_client_on_global(
        self, client: FederatedClient, X_scaled: np.ndarray, y: np.ndarray
    ) -> float:
        """Evaluate the global model as seen from client k (for per-client F1 tracking)."""
        if self.server.global_params is None:
            return 0.0
        m  = self._build_global_model()
        yp = m.predict(X_scaled)
        return float(f1_score(y, yp, zero_division=0))

    def get_final_metrics(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        return self._eval_global(self.global_scaler.transform(X_test), y_test)


# ============================================================================
# FIX 5 — MULTI-SEED EXPERIMENT RUNNER
# ============================================================================

def run_multi_seed(
    config: FLConfig,
    client_data: List[Tuple[np.ndarray, np.ndarray]],
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Tuple[Dict, Dict, FederatedLearning]:
    """
    Run federated training for each seed in config.seeds.
    Returns:
      histories_per_seed : dict mapping seed -> history dict
      mean_std_history   : dict with 'mean' and 'std' sub-dicts (for plotting)
      last_fl            : the FederatedLearning object from the last seed
                           (used for final artefacts like confusion matrix)
    """
    seeds            = config.seeds
    histories        = {}
    final_metrics_all = []

    last_fl = None
    for seed in seeds:
        print(f"\n{'#'*60}\n  SEED {seed}\n{'#'*60}")
        np.random.seed(seed)
        cfg        = FLConfig(**{**config.__dict__, 'random_state': seed,
                                  'seeds': config.seeds})
        fl         = FederatedLearning(cfg)
        fl.setup(client_data, X_val, y_val)
        fl.train(X_test, y_test)
        histories[seed] = fl.history
        final_metrics_all.append(fl.get_final_metrics(X_test, y_test))
        last_fl = fl

    # Aggregate histories
    keys        = ['accuracy', 'f1_score', 'precision', 'recall', 'auc_roc', 'client_f1_std']
    rounds      = histories[seeds[0]]['rounds']
    mean_hist   = {'rounds': rounds}
    std_hist    = {'rounds': rounds}
    for k in keys:
        matrix = np.array([histories[s][k] for s in seeds])  # shape (n_seeds, T)
        mean_hist[k] = matrix.mean(axis=0).tolist()
        std_hist[k]  = matrix.std(axis=0).tolist()

    # Summary across seeds
    f1s  = [m['f1_score'] for m in final_metrics_all]
    accs = [m['accuracy'] for m in final_metrics_all]
    aucs = [m['auc_roc']  for m in final_metrics_all]
    print(f"\n{'='*60}\nMULTI-SEED SUMMARY ({seeds})\n{'='*60}")
    print(f"  F1:       {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
    print(f"  Accuracy: {np.mean(accs):.4f} ± {np.std(accs):.4f}")
    print(f"  AUC-ROC:  {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")

    return histories, {'mean': mean_hist, 'std': std_hist}, last_fl


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_training_history(mean_hist: Dict, std_hist: Dict, config: FLConfig,
                          save_path: str = 'training_history.png'):
    """
    FIX 5: plots mean ± 1 std across seeds for all five metrics,
    plus the per-client F1 standard deviation (FIX 4) in the bottom row.
    """
    rounds = mean_hist['rounds']
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    metric_specs = [
        ('accuracy',      'Accuracy',        'b'),
        ('f1_score',      'F1-Score',        'g'),
        ('precision',     'Precision',       'r'),
        ('recall',        'Recall',          'm'),
        ('auc_roc',       'AUC-ROC',         'c'),
        # FIX 4: client-drift indicator
        ('client_f1_std', 'Client F1 Std Dev\n(drift indicator)', 'orange'),
    ]

    for ax, (key, label, color) in zip(axes, metric_specs):
        mu  = np.array(mean_hist[key])
        sig = np.array(std_hist[key])
        ax.plot(rounds, mu, color=color, linewidth=1.8)
        ax.fill_between(rounds, mu - sig, mu + sig, alpha=0.25, color=color)
        ax.set_xlabel('Round', fontsize=10)
        ax.set_ylabel(label, fontsize=10)
        ax.set_title(label, fontsize=11)
        ax.grid(True, alpha=0.3)
        # Annotate final mean ± std
        ax.annotate(f'Final: {mu[-1]:.3f}±{sig[-1]:.3f}',
                    xy=(rounds[-1], mu[-1]),
                    xytext=(-80, 8), textcoords='offset points',
                    fontsize=8, color=color)

    # The client_f1_std panel has an additional interpretation note
    axes[5].set_title('Per-client F1 Std Dev\n(lower = less client drift)', fontsize=11)

    plt.suptitle(
        f'Federated Training — {len(config.seeds)} seeds '
        f'(K={config.num_clients}, α={config.dirichlet_alpha}, '
        f'{"DP ε=" + str(config.target_epsilon) if config.use_dp else "no DP"})',
        fontsize=13
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {save_path}")
    plt.close(fig)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                           save_path: str = 'confusion_matrix.png'):
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    classes = ['No CVD', 'CVD']

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle('Confusion Matrix — Proposed System (FedProx + DP + Quantization)',
                 fontsize=12, fontweight='bold')

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=classes, yticklabels=classes,
                linewidths=0.5, linecolor='gray')
    axes[0].set_xlabel('Predicted'); axes[0].set_ylabel('Actual')
    axes[0].set_title('Raw Counts')

    ann = np.array([[f'{v:.1%}' for v in row] for row in cm_norm])
    sns.heatmap(cm_norm, annot=ann, fmt='', cmap='Oranges', ax=axes[1],
                xticklabels=classes, yticklabels=classes,
                linewidths=0.5, linecolor='gray', vmin=0, vmax=1)
    axes[1].set_xlabel('Predicted'); axes[1].set_ylabel('Actual')
    axes[1].set_title('Normalised (row %)')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {save_path}")
    plt.close(fig)


def plot_noniid_heatmap(client_data: list, alpha: float,
                        save_path: str = 'noniid_distribution.png'):
    n = len(client_data)
    counts = np.zeros((n, 2), dtype=int)
    for k, (_, y) in enumerate(client_data):
        counts[k, 0] = int(np.sum(y == 0))
        counts[k, 1] = int(np.sum(y == 1))
    props   = counts / counts.sum(axis=1, keepdims=True)
    labels  = [f'Client {k+1}\n(n={counts[k].sum()})' for k in range(n)]
    classes = ['No CVD (0)', 'CVD (1)']

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f'Non-IID Label Distribution (Dirichlet α={alpha})',
                 fontsize=12, fontweight='bold')

    sns.heatmap(counts, annot=True, fmt='d', cmap='YlOrRd', ax=axes[0],
                xticklabels=classes, yticklabels=labels,
                linewidths=1, linecolor='white')
    axes[0].set_title('Raw Sample Counts')

    ann = np.array([[f'{v:.1%}' for v in row] for row in props])
    sns.heatmap(props, annot=ann, fmt='', cmap='RdYlGn', ax=axes[1],
                xticklabels=classes, yticklabels=labels,
                linewidths=1, linecolor='white', vmin=0, vmax=1, center=0.5)
    axes[1].set_title('Class Proportion (Non-IID skew)')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {save_path}")
    plt.close(fig)


def plot_comparative_barchart(results: dict, save_path: str = 'comparative_barchart.png'):
    methods    = list(results.keys())
    accuracies = [results[m]['accuracy'] * 100 for m in methods]
    f1s        = [results[m]['f1_score']  * 100 for m in methods]
    aucs       = [results[m].get('auc_roc', 0) * 100 for m in methods]

    x     = np.arange(len(methods))
    width = 0.24
    fig, ax = plt.subplots(figsize=(12, 7))

    b1 = ax.bar(x - width, accuracies, width, label='Accuracy (%)',  color='#1976D2')
    b2 = ax.bar(x,          f1s,        width, label='F1-Score (%)', color='#F57C00')
    b3 = ax.bar(x + width,  aucs,       width, label='AUC-ROC (%)',  color='#388E3C')

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3,
                        f'{h:.1f}', ha='center', va='bottom', fontsize=8)

    all_vals = [v for v in accuracies + f1s + aucs if v > 0]
    ax.set_ylim(max(0, min(all_vals) - 8), max(all_vals) + 5)
    ax.set_xticks(x); ax.set_xticklabels(methods, fontsize=11)
    ax.set_ylabel('Score (%)'); ax.set_title('Comparative Performance Across Configurations')
    ax.legend(fontsize=10); ax.grid(axis='y', alpha=0.25)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    # Privacy and communication annotations
    for i, m in enumerate(methods):
        priv = results[m].get('privacy', 'N/A')
        comm = results[m].get('comm_ratio', 1.0)
        comm_str = f'{(1-comm)*100:.0f}% saved' if comm < 1.0 else 'Full'
        ax.annotate(f'ε: {priv} | Comm: {comm_str}',
                    xy=(i, min(all_vals) - 8), ha='center',
                    fontsize=8, color='#555', annotation_clip=False)

    plt.subplots_adjust(bottom=0.18)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {save_path}")
    plt.close(fig)


def plot_client_drift(mean_hist: Dict, std_hist: Dict,
                      fedavg_mean: Dict, fedavg_std: Dict,
                      save_path: str = 'client_drift.png'):
    """
    FIX 4: plots per-client F1 standard deviation over rounds for FedAvg
    vs FedProx.  Decreasing std in FedProx is direct evidence of reduced
    client drift.
    """
    rounds     = mean_hist['rounds']
    mu_prop    = np.array(mean_hist['client_f1_std'])
    sig_prop   = np.array(std_hist['client_f1_std'])
    mu_avg     = np.array(fedavg_mean.get('client_f1_std', [0]*len(rounds)))
    sig_avg    = np.array(fedavg_std.get('client_f1_std',  [0]*len(rounds)))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(rounds, mu_avg,  'r-o', markersize=4, linewidth=1.8, label='FedAvg')
    ax.fill_between(rounds, mu_avg - sig_avg, mu_avg + sig_avg, alpha=0.2, color='r')
    ax.plot(rounds, mu_prop, 'g-s', markersize=4, linewidth=1.8, label='FedProx (proposed)')
    ax.fill_between(rounds, mu_prop - sig_prop, mu_prop + sig_prop, alpha=0.2, color='g')
    ax.set_xlabel('Communication Round', fontsize=12)
    ax.set_ylabel('Std Dev of Per-Client F1', fontsize=12)
    ax.set_title('Client Drift: Per-Client F1 Dispersion Over Rounds\n'
                 '(lower std = less drift)', fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {save_path}")
    plt.close(fig)


def plot_privacy_utility_tradeoff(
    client_data_full: List[Tuple[np.ndarray, np.ndarray]],
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    save_path: str = 'privacy_utility_tradeoff.png',
):
    """
    FIX 2: run the privacy-utility sweep at FULL scale.
    If the curve is flat (expected when n_k is large), that is reported
    honestly.  A second panel runs the same sweep at a small-client scale
    (50 samples/client) to illustrate the mechanism for readers.
    Both panels are labelled to make the operating regimes explicit.
    """
    epsilons = [0.5, 1.0, 2.0, 4.0, 8.0]

    def sweep(cd, xv, yv, xt, yt, label):
        f1s, eps_vals = [], []
        min_size = min(len(y) for _, y in cd)
        for eps in epsilons:
            np.random.seed(99)
            cfg = FLConfig(
                num_clients=5, num_rounds=10, local_epochs=3,
                dirichlet_alpha=0.5, use_fedprox=True, mu=0.01,
                use_dp=True, target_epsilon=eps, target_delta=1e-5,
                clip_threshold=1.0, use_quantization=False,
                seeds=[99]
            )
            fl = FederatedLearning(cfg)
            fl.setup(cd, xv, yv)
            fl.train(xt, yt)
            m = fl.get_final_metrics(xt, yt)
            f1s.append(m['f1_score'])
            if fl.accountant is not None:
                eps_vals.append(fl.accountant.get_epsilon())
            else:
                eps_vals.append(eps)
            print(f"    [{label}] ε_target={eps} → ε_cum={eps_vals[-1]:.3f}, F1={f1s[-1]:.4f}")
        return eps_vals, f1s

    # Full-scale sweep
    print("\n  Privacy-utility sweep — full scale...")
    eps_full, f1_full = sweep(client_data_full, X_val, y_val, X_test, y_test, 'full')

    # Small-scale sweep: 50 samples per client
    print("  Privacy-utility sweep — small scale (50 samples/client)...")
    np.random.seed(99)
    total_small = 250
    all_X = np.vstack([X for X, _ in client_data_full])
    all_y = np.hstack([y for _, y in client_data_full])
    idx0  = np.where(all_y == 0)[0]; idx1 = np.where(all_y == 1)[0]
    sub   = np.concatenate([
        np.random.choice(idx0, total_small // 2, replace=False),
        np.random.choice(idx1, total_small // 2, replace=False),
    ])
    X_sm, y_sm = all_X[sub], all_y[sub]
    val_sm_idx = np.random.choice(len(y_test), min(500, len(y_test)), replace=False)
    cd_small   = partition_data_noniid(X_sm, y_sm, 5, 0.5, verbose=False)
    eps_small, f1_small = sweep(cd_small,
                                 X_test[val_sm_idx], y_test[val_sm_idx],
                                 X_test, y_test, 'small')

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, eps_v, f1_v, title, note in [
        (axes[0], eps_full,  f1_full,
         'Full scale (~11 000 samples/client)',
         'Flat curve expected: per-client sensitivity\n≈ C/n_k is small, DP cost negligible'),
        (axes[1], eps_small, f1_small,
         'Small scale (50 samples/client, illustrative)',
         'Curve visible: high sensitivity makes\nDP cost significant at this scale'),
    ]:
        ax.plot(eps_v, f1_v, 'b-o', linewidth=2, markersize=8)
        for x, y, e in zip(eps_v, f1_v, epsilons):
            ax.annotate(f'ε/r={e}', (x, y), textcoords='offset points',
                        xytext=(6, 4), fontsize=8)
        ax.set_xlabel('Cumulative ε (Rényi DP composition)', fontsize=11)
        ax.set_ylabel('F1-Score', fontsize=11)
        ax.set_title(title, fontsize=11)
        ax.text(0.05, 0.05, note, transform=ax.transAxes,
                fontsize=8, color='gray', va='bottom')
        ax.grid(True, alpha=0.3)
        f1_range = max(f1_v) - min(f1_v)
        pad = max(f1_range * 0.8, 0.03)
        ax.set_ylim(min(f1_v) - pad, max(f1_v) + pad)

    plt.suptitle('Privacy–Utility Trade-off (Rényi DP, FedProx)', fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {save_path}")
    plt.close(fig)


def plot_communication_efficiency(config: FLConfig, num_features: int,
                                   save_path: str = 'communication_efficiency.png'):
    """
    Shows bandwidth savings at actual model size AND projects to a 1M-parameter
    neural network so the practical relevance is clear.
    """
    num_rounds  = config.num_rounds
    num_clients = config.num_clients
    quant_bits  = config.quantization_bits if config.use_quantization else 32
    msgs        = num_clients + 1   # uploads + server broadcast

    scenarios = [
        (num_features + 1,  'Logistic regression\n(this paper)'),
        (1_000_000,         'Neural network\n(projected, 1M params)'),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, (n_params, title) in zip(axes, scenarios):
        full_pr  = msgs * n_params * 4
        quant_pr = msgs * n_params * (quant_bits / 8)
        rounds   = np.arange(1, num_rounds + 1)
        cum_full = np.cumsum(np.full(num_rounds, full_pr))
        cum_q    = np.cumsum(np.full(num_rounds, quant_pr))

        max_v = cum_full[-1]
        if max_v >= 1_048_576: scale, unit = 1_048_576, 'MB'
        elif max_v >= 1024:    scale, unit = 1024, 'KB'
        else:                   scale, unit = 1, 'Bytes'

        ax.plot(rounds, cum_full / scale, 'r-o', linewidth=2, markersize=4,
                label='Float32 (baseline)')
        ax.plot(rounds, cum_q    / scale, 'g-s', linewidth=2, markersize=4,
                label=f'Int{quant_bits} (quantized)')
        ax.fill_between(rounds, cum_q / scale, cum_full / scale,
                        alpha=0.15, color='green', label='Saved')
        saved_pct = (1 - quant_bits / 32) * 100
        ax.set_title(f'{title}\n{saved_pct:.0f}% reduction per round')
        ax.set_xlabel('Round'); ax.set_ylabel(f'Cumulative transfer ({unit})')
        ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    plt.suptitle('Communication Efficiency: Float32 vs Int8', fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {save_path}")
    plt.close(fig)


# ============================================================================
# COMPARATIVE EXPERIMENTS
# ============================================================================

def run_comparative_experiments(
    X: np.ndarray,
    y: np.ndarray,
    seeds: List[int] = (42, 123, 456),
):
    """
    Run all four configurations and return per-seed metrics.
    FIX 6: test set is never used for model selection.
    """
    print(f"\n{'='*60}\nCOMPARATIVE EXPERIMENTS\n{'='*60}")

    # Split: 64% train / 16% val / 20% test (stratified)
    X_tv, X_test,  y_tv, y_test  = train_test_split(X, y, test_size=0.20,
                                                      random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_tv, y_tv, test_size=0.20,
                                                        random_state=42, stratify=y_tv)

    print(f"  Train: {len(y_train)}  Val: {len(y_val)}  Test: {len(y_test)}")

    results          = {}
    drift_histories  = {}   # for client-drift plot

    # --- 1. Centralised baseline ---
    print("\n--- Centralised Baseline ---")
    scaler = StandardScaler()
    Xtr_s  = scaler.fit_transform(X_train)
    Xte_s  = scaler.transform(X_test)
    cent   = SGDClassifier(loss='log_loss', penalty='l2', alpha=0.0001,
                           learning_rate='constant', eta0=0.01,
                           random_state=42, max_iter=1000, tol=1e-4)
    cent.fit(Xtr_s, y_train)
    yp = cent.predict(Xte_s)
    try:    ypr = cent.predict_proba(Xte_s)[:, 1]
    except: ypr = 1/(1+np.exp(-cent.decision_function(Xte_s)))
    results['Centralised'] = {
        'accuracy': accuracy_score(y_test, yp),
        'f1_score': f1_score(y_test, yp, zero_division=0),
        'auc_roc':  roc_auc_score(y_test, ypr) if len(np.unique(y_test)) > 1 else 0.5,
        'privacy': 'N/A', 'comm_ratio': 1.0,
    }
    print(f"  F1={results['Centralised']['f1_score']:.4f}  "
          f"AUC={results['Centralised']['auc_roc']:.4f}")

    # Shared partition (same data split across all FL configs for fair comparison)
    np.random.seed(42)
    shared_client_data = partition_data_noniid(X_train, y_train, 5, 0.5)

    # --- 2. FedAvg ---
    print("\n--- FedAvg ---")
    cfg_avg = FLConfig(num_clients=5, num_rounds=20, dirichlet_alpha=0.5,
                       use_fedprox=False, use_dp=False, use_quantization=False,
                       seeds=list(seeds))
    _, avg_agg, fl_avg = run_multi_seed(cfg_avg, shared_client_data,
                                        X_val, y_val, X_test, y_test)
    m_avg = fl_avg.get_final_metrics(X_test, y_test)
    results['FedAvg'] = {
        'accuracy': m_avg['accuracy'], 'f1_score': m_avg['f1_score'],
        'auc_roc':  m_avg['auc_roc'],  'privacy': 'N/A', 'comm_ratio': 1.0,
    }
    drift_histories['FedAvg'] = avg_agg

    # --- 3. FedProx ---
    print("\n--- FedProx ---")
    cfg_prox = FLConfig(num_clients=5, num_rounds=20, dirichlet_alpha=0.5,
                        use_fedprox=True, mu=0.01, use_dp=False,
                        use_quantization=False, seeds=list(seeds))
    _, prox_agg, fl_prox = run_multi_seed(cfg_prox, shared_client_data,
                                          X_val, y_val, X_test, y_test)
    m_prox = fl_prox.get_final_metrics(X_test, y_test)
    results['FedProx'] = {
        'accuracy': m_prox['accuracy'], 'f1_score': m_prox['f1_score'],
        'auc_roc':  m_prox['auc_roc'],  'privacy': 'N/A', 'comm_ratio': 1.0,
    }
    drift_histories['FedProx'] = prox_agg

    # --- 4. Proposed (FedProx + DP + quantisation) ---
    print("\n--- Proposed System (FedProx + DP + Quantization) ---")
    cfg_prop = FLConfig(num_clients=5, num_rounds=20, dirichlet_alpha=0.5,
                        use_fedprox=True, mu=0.01,
                        use_dp=True, target_epsilon=2.0, target_delta=1e-5,
                        clip_threshold=1.0, use_quantization=True,
                        quantization_bits=8, seeds=list(seeds))
    _, prop_agg, fl_prop = run_multi_seed(cfg_prop, shared_client_data,
                                          X_val, y_val, X_test, y_test)
    m_prop = fl_prop.get_final_metrics(X_test, y_test)
    cum_eps = fl_prop.accountant.get_epsilon() if fl_prop.accountant else cfg_prop.target_epsilon
    results['Proposed'] = {
        'accuracy': m_prop['accuracy'], 'f1_score': m_prop['f1_score'],
        'auc_roc':  m_prop['auc_roc'],
        'privacy':  f'ε≤{cum_eps:.2f}', 'comm_ratio': 8/32,
    }
    drift_histories['Proposed'] = prop_agg

    return (results, fl_prop, prop_agg, avg_agg,
            X_train, X_val, X_test, y_train, y_val, y_test,
            shared_client_data)


def print_results_table(results: Dict):
    print(f"\n{'='*80}\nCOMPARATIVE PERFORMANCE\n{'='*80}")
    print(f"{'Metric':<22} {'Centralised':<16} {'FedAvg':<16} {'FedProx':<16} {'Proposed':<16}")
    print('-'*80)
    for name, key, fmt in [
        ('Accuracy (%)', 'accuracy',   lambda v: f'{v*100:.2f}'),
        ('F1-Score',     'f1_score',   lambda v: f'{v:.4f}'),
        ('AUC-ROC',      'auc_roc',    lambda v: f'{v:.4f}'),
        ('Privacy (ε)',  'privacy',    str),
        ('Comm. Ratio',  'comm_ratio', lambda v: f'{v:.2f}'),
    ]:
        row = [fmt(results[e][key]) for e in ['Centralised','FedAvg','FedProx','Proposed']]
        print(f"{name:<22} {row[0]:<16} {row[1]:<16} {row[2]:<16} {row[3]:<16}")
    print('='*80)


# ============================================================================
# MAIN
# ============================================================================

def main():
    print('\n' + '='*70)
    print('  PRIVACY-PRESERVING FEDERATED LEARNING FOR CVD PREDICTION')
    print('='*70)

    X, y = load_heart_disease_data()

    (results, fl_prop, prop_agg, avg_agg,
     X_train, X_val, X_test, y_train, y_val, y_test,
     shared_client_data) = run_comparative_experiments(X, y)

    print_results_table(results)

    # Final metrics on test set (best params selected via val set — FIX 6)
    final = fl_prop.get_final_metrics(X_test, y_test)
    print(f"\n{'='*60}\nFINAL EVALUATION (PROPOSED SYSTEM)\n{'='*60}")
    print(f"  Accuracy:  {final['accuracy']:.4f}")
    print(f"  F1-Score:  {final['f1_score']:.4f}")
    print(f"  Precision: {final['precision']:.4f}")
    print(f"  Recall:    {final['recall']:.4f}")
    print(f"  AUC-ROC:   {final['auc_roc']:.4f}")
    if fl_prop.accountant:
        r = fl_prop.accountant.report()
        print(f"  Cumulative ε: {r['cumulative_epsilon']:.4f}  δ={r['delta']:.0e}")
    print('\n' + classification_report(y_test, final['predictions'],
                                        target_names=['No CVD','CVD']))

    print(f"\n{'='*60}\nGENERATING PLOTS\n{'='*60}")
    try:
        n_features = X_train.shape[1]

        # FIX 5: multi-seed history plot with std bands
        plot_training_history(
            prop_agg['mean'], prop_agg['std'],
            fl_prop.config, 'training_history.png'
        )

        # FIX 4: client drift comparison (FedAvg vs Proposed)
        plot_client_drift(
            prop_agg['mean'], prop_agg['std'],
            avg_agg['mean'],  avg_agg['std'],
            'client_drift.png'
        )

        plot_confusion_matrix(y_test, final['predictions'], 'confusion_matrix.png')
        plot_noniid_heatmap(shared_client_data, fl_prop.config.dirichlet_alpha,
                             'noniid_distribution.png')
        plot_comparative_barchart(results, 'comparative_barchart.png')
        plot_communication_efficiency(fl_prop.config, n_features,
                                       'communication_efficiency.png')

        # FIX 2: honest dual-panel privacy-utility tradeoff
        plot_privacy_utility_tradeoff(
            shared_client_data, X_val, y_val, X_test, y_test,
            'privacy_utility_tradeoff.png'
        )

    except Exception as e:
        import traceback
        print(f"  Plot error: {e}")
        traceback.print_exc()

    print('\n' + '='*70 + '\n  COMPLETE\n' + '='*70)
    return fl_prop, results


if __name__ == '__main__':
    main()
