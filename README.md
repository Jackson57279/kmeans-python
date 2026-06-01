# K-Means (Python)

A from-scratch **K-Means** clustering algorithm with **k-means++**
initialisation, multiple restarts, and a numerically stable
**silhouette score** evaluator. Pure Python standard library only —
**no numpy, no scipy, no scikit-learn**.

## The math

K-Means partitions `n` points into `k` clusters by minimising the
**within-cluster sum of squared distances** to the cluster centroid:

```
J = sum_i  || x_i - c_{z_i} ||^2
```

where `z_i in {0, ..., k-1}` is the assignment of point `i` and
`c_j` is the centroid of cluster `j`. The algorithm alternates:

1. **Assignment**:  `z_i = argmin_j  || x_i - c_j ||^2`
2. **Update**:      `c_j = (1 / |S_j|) * sum_{i in S_j} x_i`

**k-means++ initialisation** (Arthur & Vassilvitskii 2007):
- Pick the first centroid uniformly at random.
- For each subsequent centroid, pick a point with probability
  proportional to its squared distance to the nearest already-chosen
  centroid. This spreads the seeds out and dramatically reduces
  empty-cluster / poor-local-optimum issues.

We run `n_init` random restarts and keep the result with the lowest
final inertia. Empty clusters are reseeded with the point farthest
from its current centroid.

## Project layout

| File | Purpose |
|---|---|
| `kmeans.py` | `KMeans` class, `silhouette_score`, `accuracy_from_mapping` |
| `data_loader.py` | Loads the Iris dataset |
| `iris.csv` | 150 x 4 dataset (3 classes) |
| `demo.py` | Clusters Iris and reports inertia / silhouette / accuracy |
| `test_kmeans.py` | 11 unit tests |

## Quick start

```bash
cd kmeans/python
python3 demo.py
```

Expected output:

```
Loaded 150 rows, 4 features, classes = [0, 1, 2]
k=2: inertia = 152.348, silhouette = 0.8504, accuracy (best label perm) = 0.6467, iters = 3
k=3: inertia = 78.851,  silhouette = 0.7357, accuracy (best label perm) = 0.8933, iters = 5
k=4: inertia = 57.228,  silhouette = 0.6714, iters = 6
```

The **silhouette score** peaks at the optimal `k` (here `k=2` is best
on silhouette, but `k=3` recovers the true class structure with 89%
label-mapping accuracy).

## Run the tests

```bash
python3 -m unittest test_kmeans -v
```

The suite covers: three well-separated blobs (perfect recovery), k=1
and k=n edge cases, monotonicity of inertia with k, deterministic
behaviour with a fixed seed, centroid correctness, prediction after
fit, and the silhouette score for both well-separated and interleaved
data.

## Use it like scikit-learn

```python
from kmeans import KMeans, silhouette_score
model = KMeans(k=3, n_init=10, seed=0)
labels = model.fit_predict(X)
print(model.inertia_, silhouette_score(X, labels))
```

## Notes

- `accuracy_from_mapping` uses brute-force permutation search, so it
  is intended for `k <= 7`. For larger `k` use the Hungarian algorithm
  (`scipy.optimize.linear_sum_assignment`) or the normalised
  mutual-information score.
- The silhouette score is `O(n^2)` in both time and memory; the cache
  is built lazily.
- The Iris CSV is loaded from a vendored copy in this repo; no network
  access is required at run time.
