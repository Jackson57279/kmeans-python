"""Unit tests for KMeans and helpers."""
import math
import unittest

from kmeans import KMeans, dist, silhouette_score, sqdist


class TestKMeans(unittest.TestCase):
    def test_trivial_three_blobs(self):
        # Three well-separated 1D blobs
        X = [[float(x)] for x in (-5, -4, -6, 5, 6, 4, 100, 101, 99)]
        y = [0, 0, 0, 1, 1, 1, 2, 2, 2]
        m = KMeans(k=3, n_init=10, seed=0)
        labels = m.fit_predict(X)
        # Convert from cluster IDs back to blob IDs via the mapping
        from kmeans import accuracy_from_mapping
        acc = accuracy_from_mapping(y, labels)
        self.assertEqual(acc, 1.0)

    def test_k_equals_one(self):
        X = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        m = KMeans(k=1, n_init=1, seed=0).fit(X)
        self.assertEqual(m.labels_, [0, 0, 0])
        # Centroid is the mean
        self.assertAlmostEqual(m.cluster_centers_[0][0], 3.0)
        self.assertAlmostEqual(m.cluster_centers_[0][1], 4.0)

    def test_k_equals_n(self):
        X = [[1.0], [2.0], [3.0]]
        m = KMeans(k=3, n_init=1, seed=0, max_iter=1).fit(X)
        self.assertEqual(sorted(m.labels_), [0, 1, 2])
        # Each centroid should be one of the input points
        centers_sorted = sorted(c[0] for c in m.cluster_centers_)
        self.assertEqual(centers_sorted, [1.0, 2.0, 3.0])

    def test_inertia_decreases_with_k(self):
        # More clusters should yield lower or equal within-cluster sum of squares
        X = [[float(x), 0.0] for x in range(20)]
        m2 = KMeans(k=2, n_init=20, seed=42).fit(X)
        m4 = KMeans(k=4, n_init=20, seed=42).fit(X)
        self.assertLessEqual(m4.inertia_, m2.inertia_ + 1e-6)

    def test_predict_assigns_correctly(self):
        X = [[0.0, 0.0], [0.1, 0.0], [10.0, 10.0], [10.1, 10.0]]
        m = KMeans(k=2, n_init=5, seed=0).fit(X)
        out = m.predict([[0.05, 0.0], [10.05, 10.0]])
        # Predictions should match the two training clusters
        same0 = m.predict([[0.0, 0.0]])[0]
        same1 = m.predict([[10.0, 10.0]])[0]
        self.assertEqual(out[0], same0)
        self.assertEqual(out[1], same1)
        self.assertNotEqual(same0, same1)

    def test_predict_before_fit_raises(self):
        m = KMeans(k=2)
        with self.assertRaises(AssertionError):
            m.predict([[0.0, 0.0]])

    def test_deterministic_with_seed(self):
        X = [[float(i) % 7, float(i) % 5] for i in range(30)]
        m1 = KMeans(k=3, n_init=5, seed=123).fit(X)
        m2 = KMeans(k=3, n_init=5, seed=123).fit(X)
        self.assertEqual(m1.labels_, m2.labels_)

    def test_centroids_close_to_cluster_means(self):
        X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0],
             [10.0, 10.0], [10.0, 11.0], [11.0, 10.0], [11.0, 11.0]]
        m = KMeans(k=2, n_init=20, seed=0).fit(X)
        # Centroids should be ~ (0.5, 0.5) and ~ (10.5, 10.5)
        cs = sorted(m.cluster_centers_, key=lambda c: c[0])
        self.assertAlmostEqual(cs[0][0], 0.5, places=6)
        self.assertAlmostEqual(cs[0][1], 0.5, places=6)
        self.assertAlmostEqual(cs[1][0], 10.5, places=6)
        self.assertAlmostEqual(cs[1][1], 10.5, places=6)


class TestMetrics(unittest.TestCase):
    def test_silhouette_perfect_clusters(self):
        # Two well-separated clusters: silhouette should be close to 1
        X = [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [0.1, 0.1],
             [10.0, 10.0], [10.1, 10.0], [10.0, 10.1], [10.1, 10.1]]
        labels = [0, 0, 0, 0, 1, 1, 1, 1]
        s = silhouette_score(X, labels)
        self.assertGreater(s, 0.95)

    def test_silhouette_bad_clustering(self):
        # Interleaved labels: silhouette should be near 0 or negative
        X = [[0.0], [1.0], [2.0], [3.0]]
        labels = [0, 1, 0, 1]
        s = silhouette_score(X, labels)
        self.assertLess(s, 0.5)

    def test_sqdist_dist(self):
        a = [1.0, 2.0]
        b = [4.0, 6.0]
        self.assertAlmostEqual(sqdist(a, b), 25.0)
        self.assertAlmostEqual(dist(a, b), 5.0)


if __name__ == "__main__":
    unittest.main()
