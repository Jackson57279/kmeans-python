"""Cluster the Iris dataset with KMeans and report metrics."""
from data_loader import load
from kmeans import KMeans, accuracy_from_mapping, silhouette_score


def main() -> None:
    X, y = load()
    print(f"Loaded {len(X)} rows, {len(X[0])} features, classes = {sorted(set(y))}")

    for k in (2, 3, 4):
        model = KMeans(k=k, n_init=20, seed=42)
        labels = model.fit_predict(X)
        sil = silhouette_score(X, labels)
        if k <= 3:  # only compute mapping accuracy when the cluster count matches class count
            acc = accuracy_from_mapping(y, labels)
            print(f"k={k}: inertia = {model.inertia_:.3f}, silhouette = {sil:.4f}, "
                  f"accuracy (best label perm) = {acc:.4f}, iters = {model.n_iter_}")
        else:
            print(f"k={k}: inertia = {model.inertia_:.3f}, silhouette = {sil:.4f}, "
                  f"iters = {model.n_iter_}")


if __name__ == "__main__":
    main()
