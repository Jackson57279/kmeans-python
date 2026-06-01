"""
K-Means clustering via Lloyd's algorithm with k-means++ initialisation.

Pure Python standard library only (no numpy / scipy / scikit-learn).

# Math

K-Means partitions n points into k clusters by minimising
within-cluster sum of squared distances to the cluster centroid:

    J = sum_i  || x_i - c_{z_i} ||^2

where z_i in {0, ..., k-1} is the cluster assignment of point i and
c_j is the centroid of cluster j.

The algorithm alternates:
  1. Assignment:  z_i = argmin_j || x_i - c_j ||^2
  2. Update:      c_j = (1 / |S_j|) * sum_{i in S_j} x_i

k-means++ initialisation:
  - Pick the first centroid uniformly at random.
  - For each subsequent centroid, pick a point with probability
    proportional to its squared distance to the nearest already-chosen
    centroid. This spreads the seeds out and dramatically reduces
    empty-cluster / poor-local-optimum issues.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

Vector = List[float]
Matrix = List[List[float]]


def sqdist(a: Vector, b: Vector) -> float:
    return sum((ai - bi) ** 2 for ai, bi in zip(a, b))


def dist(a: Vector, b: Vector) -> float:
    return math.sqrt(sqdist(a, b))


@dataclass
class KMeans:
    """K-Means clustering with k-means++ initialisation.

    Parameters
    ----------
    k : int
        Number of clusters.
    max_iter : int
        Maximum number of Lloyd iterations.
    n_init : int
        Number of random restarts; the run with the lowest final
        within-cluster sum of squares is kept.
    tol : float
        Convergence threshold: stop when centroid movement < tol.
    seed : int | None
        Optional seed for the outer randomness.
    """
    k: int
    max_iter: int = 300
    n_init: int = 10
    tol: float = 1e-6
    seed: int | None = 0
    cluster_centers_: Matrix = field(default_factory=list)
    labels_: List[int] = field(default_factory=list)
    inertia_: float = float("inf")
    n_iter_: int = 0

    def _kmeans_pp(self, X: Matrix, rng: random.Random) -> Matrix:
        n = len(X)
        centers: Matrix = [list(X[rng.randrange(n)])]
        d2 = [float("inf")] * n
        for _ in range(1, self.k):
            for i in range(n):
                d2[i] = min(d2[i], sqdist(X[i], centers[-1]))
            total = sum(d2)
            if total <= 0.0:
                # All remaining points coincide with an existing centroid;
                # pick uniformly.
                centers.append(list(X[rng.randrange(n)]))
                continue
            r = rng.random() * total
            cum = 0.0
            pick = n - 1
            for i, v in enumerate(d2):
                cum += v
                if cum >= r:
                    pick = i
                    break
            centers.append(list(X[pick]))
        return centers

    def _lloyd(self, X: Matrix, centers: Matrix) -> Tuple[Matrix, List[int], float, int]:
        n = len(X)
        d = len(X[0])
        for it in range(1, self.max_iter + 1):
            # 1. Assignment step.
            labels = [0] * n
            for i in range(n):
                best = 0
                best_d = sqdist(X[i], centers[0])
                for j in range(1, self.k):
                    dj = sqdist(X[i], centers[j])
                    if dj < best_d:
                        best_d = dj
                        best = j
                labels[i] = best
            # 2. Update step.
            new_centers: Matrix = [[0.0] * d for _ in range(self.k)]
            counts = [0] * self.k
            for i in range(n):
                j = labels[i]
                counts[j] += 1
                row = new_centers[j]
                for t in range(d):
                    row[t] += X[i][t]
            # Handle empty clusters by reseeding from the farthest point.
            for j in range(self.k):
                if counts[j] == 0:
                    # pick the point with the largest distance to its current centroid
                    far_i = 0
                    far_d = -1.0
                    for i in range(n):
                        d_i = sqdist(X[i], centers[labels[i]])
                        if d_i > far_d:
                            far_d = d_i
                            far_i = i
                    new_centers[j] = list(X[far_i])
                else:
                    for t in range(d):
                        new_centers[j][t] /= counts[j]
            # 3. Convergence check.
            shift = 0.0
            for j in range(self.k):
                shift = max(shift, dist(new_centers[j], centers[j]))
            centers = new_centers
            if shift < self.tol:
                # Final inertia
                inertia = sum(sqdist(X[i], centers[labels[i]]) for i in range(n))
                return centers, labels, inertia, it
        inertia = sum(sqdist(X[i], centers[labels[i]]) for i in range(n))
        return centers, labels, inertia, self.max_iter

    def fit(self, X: Matrix) -> "KMeans":
        n = len(X)
        assert n > 0
        assert 1 <= self.k <= n
        rng = random.Random(self.seed)
        best: Tuple[Matrix, List[int], float, int] | None = None
        for _ in range(self.n_init):
            centers = self._kmeans_pp(X, rng)
            res = self._lloyd(X, centers)
            if best is None or res[2] < best[2]:
                best = res
        assert best is not None
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best
        return self

    def predict(self, X: Matrix) -> List[int]:
        assert self.cluster_centers_, "model has not been fitted yet"
        out = [0] * len(X)
        for i, x in enumerate(X):
            best = 0
            best_d = sqdist(x, self.cluster_centers_[0])
            for j in range(1, self.k):
                dj = sqdist(x, self.cluster_centers_[j])
                if dj < best_d:
                    best_d = dj
                    best = j
            out[i] = best
        return out

    def fit_predict(self, X: Matrix) -> List[int]:
        self.fit(X)
        return self.labels_


# ---- Metrics for clustering evaluation -----------------------------------

def accuracy_from_mapping(true_labels: Sequence[int], pred_labels: Sequence[int]) -> float:
    """Best one-to-one mapping between predicted and true labels (Hungarian
    algorithm omitted; we use a small brute force over permutations of k).

    Works for k up to ~7. Returns the maximum accuracy achievable by
    permuting the predicted cluster IDs.
    """
    from itertools import permutations
    n = len(true_labels)
    k = max(pred_labels) + 1
    assert k <= 7, "k too large for brute-force mapping"
    best = 0
    for perm in permutations(range(k)):
        mapped = [perm[c] for c in pred_labels]
        correct = sum(1 for a, b in zip(true_labels, mapped) if a == b)
        if correct > best:
            best = correct
    return best / n


def silhouette_score(X: Matrix, labels: Sequence[int]) -> float:
    """Mean silhouette coefficient. s(i) = (b(i) - a(i)) / max(a(i), b(i))."""
    n = len(X)
    assert len(labels) == n
    # Cache pairwise squared distances
    d2 = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = sqdist(X[i], X[j])
            d2[i][j] = d
            d2[j][i] = d
    total = 0.0
    for i in range(n):
        own = labels[i]
        # a(i) = mean dist to other points in own cluster
        same = [j for j in range(n) if j != i and labels[j] == own]
        if same:
            a = sum(d2[i][j] for j in same) / len(same)
        else:
            a = 0.0
        # b(i) = min over other clusters of mean dist
        other_clusters = {labels[j] for j in range(n) if labels[j] != own}
        b = float("inf")
        for c in other_clusters:
            members = [j for j in range(n) if j != i and labels[j] == c]
            if not members:
                continue
            mean_c = sum(d2[i][j] for j in members) / len(members)
            if mean_c < b:
                b = mean_c
        if a == 0.0 and b == float("inf"):
            s = 0.0
        elif max(a, b) == 0.0:
            s = 0.0
        else:
            s = (b - a) / max(a, b)
        total += s
    return total / n
