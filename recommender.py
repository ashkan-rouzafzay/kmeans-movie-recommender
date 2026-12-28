"""
K-means movie recommender: the machine-learning part.

The Streamlit app (app.py) only draws what these functions return, so you can
also import this file in a notebook and run each step yourself.

Pipeline
--------
1. load_movies()        clean the CSV and add helper columns
2. build_features()     turn each movie into a numeric vector
                        (genres as 0/1 columns + standardised numbers)
3. k_scores()           elbow (inertia) and silhouette score for several K
4. fit_kmeans()         run K-means, keeping the state after every iteration
5. explain_assignment() which centroid is closest to your movie, and why
6. recommend()          the closest movies inside that same cluster
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, kmeans_plusplus
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

# Display name -> column created in load_movies()
NUMERIC_FEATURES = {
    "Rating": "vote_average",
    "Votes (log)": "log_votes",
    "Popularity (log)": "log_popularity",
    "Release year": "year",
    "Runtime": "runtime_clipped",
}

SEED = 42


# --------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------
def load_movies(source) -> pd.DataFrame:
    """Read the CSV (a path or raw bytes) and keep the rows we can use."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    df = pd.read_csv(source)

    if "adult" in df.columns:
        df = df[df["adult"] != True]  # not "~adult": the column may hold strings
    df = df.dropna(subset=["title", "genres", "release_date"])
    df = df[df["runtime"] > 0]

    df["year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year
    df = df.dropna(subset=["year"]).copy()
    df["year"] = df["year"].astype(int)

    # Votes and popularity are very skewed (a few blockbusters, many small
    # films), so we use log values; runtime is clipped so a 9-hour box set
    # doesn't stretch the scale for everyone else.
    df["log_votes"] = np.log1p(df["vote_count"])
    df["log_popularity"] = np.log1p(df["popularity"])
    df["runtime_clipped"] = df["runtime"].clip(60, 200)

    df["label"] = df["title"] + " (" + df["year"].astype(str) + ")"
    dup = df["label"].duplicated(keep=False)
    df.loc[dup, "label"] = df.loc[dup, "label"] + " #" + df.loc[dup, "id"].astype(str)

    # Most-voted first, so the movie picker starts with well-known titles
    df = df.sort_values("vote_count", ascending=False).reset_index(drop=True)
    return df


def split_genres(genres: pd.Series) -> list[list[str]]:
    return [[g.strip() for g in s.split(",") if g.strip()] for s in genres]


# --------------------------------------------------------------------------
# 2. Features
# --------------------------------------------------------------------------
def build_features(
    df: pd.DataFrame,
    numeric: list[str],
    use_genres: bool = True,
    genre_weight: float = 2.0,
) -> pd.DataFrame:
    """
    One row per movie, one column per feature.

    * Genres  -> one 0/1 column per genre, multiplied by `genre_weight`.
    * Numbers -> standardised (mean 0, std 1) so that "year" (~2000) does not
                 outweigh "rating" (~7) just because its numbers are bigger.
    K-means uses Euclidean distance, so the scale of each column is
    effectively its importance.
    """
    parts = []
    if use_genres:
        mlb = MultiLabelBinarizer()
        g = mlb.fit_transform(split_genres(df["genres"])) * genre_weight
        parts.append(pd.DataFrame(g, columns=[f"Genre: {c}" for c in mlb.classes_]))
    if numeric:
        cols = [NUMERIC_FEATURES[n] for n in numeric]
        z = StandardScaler().fit_transform(df[cols].astype(float))
        parts.append(pd.DataFrame(z, columns=list(numeric)))
    if not parts:
        raise ValueError("Pick at least one feature.")
    X = pd.concat(parts, axis=1)
    X.index = df.index
    return X


# --------------------------------------------------------------------------
# 3. Choosing K
# --------------------------------------------------------------------------
def k_scores(X: np.ndarray, k_values=range(2, 16), sample: int = 3000) -> pd.DataFrame:
    """Inertia (for the elbow plot) and silhouette score for each K."""
    rng = np.random.RandomState(SEED)
    idx = rng.choice(len(X), size=min(sample, len(X)), replace=False)
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=3, random_state=SEED).fit(X)
        sil = silhouette_score(X[idx], km.labels_[idx])
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 4. K-means, step by step
# --------------------------------------------------------------------------
@dataclass
class KMeansResult:
    labels: np.ndarray            # final cluster of every movie
    centers: np.ndarray           # final centroids (k x n_features)
    n_iter: int                   # iterations until convergence
    history_labels: list          # labels after iteration 1, 2, ...
    history_centers: list         # centroids after iteration 1, 2, ...
    history_inertia: list         # total within-cluster distance after each iteration
    init_centers: np.ndarray      # starting centroids (k-means++)
    init_labels: np.ndarray       # assignment to the starting centroids (iteration 0)

    def moved(self, i: int) -> int:
        """How many movies changed cluster during iteration i (1-based)."""
        before = self.init_labels if i == 1 else self.history_labels[i - 2]
        return int((self.history_labels[i - 1] != before).sum())


def fit_kmeans(X: np.ndarray, k: int, max_history: int = 40) -> KMeansResult:
    """
    Run K-means from one fixed k-means++ start, and also record the
    clustering after each of the first iterations so the app can replay it.
    """
    init, _ = kmeans_plusplus(X, n_clusters=k, random_state=SEED)
    final = KMeans(n_clusters=k, init=init, n_init=1, max_iter=300).fit(X)

    h_labels, h_centers, h_inertia = [], [], []
    for i in range(1, min(final.n_iter_, max_history) + 1):
        km = KMeans(n_clusters=k, init=init, n_init=1, max_iter=i).fit(X)
        h_labels.append(km.labels_)
        h_centers.append(km.cluster_centers_)
        h_inertia.append(km.inertia_)

    return KMeansResult(
        labels=final.labels_,
        centers=final.cluster_centers_,
        n_iter=final.n_iter_,
        history_labels=h_labels,
        history_centers=h_centers,
        history_inertia=h_inertia,
        init_centers=init,
        init_labels=nearest_center(X, init),
    )


def nearest_center(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """The K-means assignment rule: each point goes to its closest centroid."""
    d = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return d.argmin(axis=1)


class _OneFeature:
    """Stand-in for PCA when only one feature is selected: x = that feature, y = random jitter."""
    explained_variance_ratio_ = (1.0, 0.0)

    def transform(self, A):
        A = np.asarray(A, dtype=float)
        jitter = np.random.RandomState(SEED).uniform(-0.5, 0.5, len(A)) if len(A) > 50 else np.zeros(len(A))
        return np.c_[A[:, 0], jitter]


def pca_2d(X: np.ndarray):
    """2-D projection used only for drawing. Clustering uses all features."""
    if X.shape[1] < 2:
        proj = _OneFeature()
        return proj, proj.transform(X)
    pca = PCA(n_components=2, random_state=SEED).fit(X)
    return pca, pca.transform(X)


TRAIT_WORDS = {  # column: (word if above average, word if below average)
    "vote_average": ("well-rated", "low-rated"),
    "log_votes": ("widely seen", "niche"),
    "log_popularity": ("popular", "less popular"),
    "year": ("recent", "older"),
    "runtime_clipped": ("long", "short"),
}


def cluster_profiles(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """A readable summary of every cluster, with an automatic name."""
    genres = split_genres(df["genres"])
    cols = list(TRAIT_WORDS)
    z = (df[cols] - df[cols].mean()) / df[cols].std()
    rows = []
    for c in sorted(np.unique(labels)):
        mask = labels == c
        sub = df[mask]
        counts = pd.Series([g for i in np.flatnonzero(mask) for g in genres[i]]).value_counts()
        share = (counts / mask.sum()).head(3)
        # Name = the two most common genres + the numeric trait that stands out most
        name = " / ".join(share.index[:2]) if len(share) else "-"
        zc = z[mask].mean()
        trait = zc.abs().idxmax()
        if abs(zc[trait]) > 0.4:
            name += " · " + TRAIT_WORDS[trait][0 if zc[trait] > 0 else 1]
        rows.append({
            "cluster": int(c),
            "name": name,
            "movies": int(mask.sum()),
            "top genres": ", ".join(f"{g} {p:.0%}" for g, p in share.items()),
            "avg rating": round(sub["vote_average"].mean(), 2),
            "median year": int(sub["year"].median()),
            "examples": ", ".join(sub["title"].head(3)),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 5. The decision: which cluster does my movie belong to?
# --------------------------------------------------------------------------
def explain_assignment(X: pd.DataFrame, centers: np.ndarray, movie_idx: int):
    """
    Distance from the movie to every centroid (the smallest one wins), plus a
    per-feature breakdown comparing the winning centroid with the runner-up.

    Squared Euclidean distance is a sum over features, so each row of the
    breakdown shows how much that feature pushed the movie towards or away
    from each cluster.
    """
    x = X.iloc[movie_idx].to_numpy()
    dists = np.linalg.norm(centers - x, axis=1)
    order = np.argsort(dists)
    best, second = int(order[0]), int(order[1])

    breakdown = pd.DataFrame({
        "feature": X.columns,
        "your movie": x,
        f"centroid {best}": centers[best],
        f"centroid {second}": centers[second],
        f"gap² to {best}": (x - centers[best]) ** 2,
        f"gap² to {second}": (x - centers[second]) ** 2,
    })
    breakdown["favours"] = np.where(
        breakdown[f"gap² to {best}"] < breakdown[f"gap² to {second}"],
        f"cluster {best}", f"cluster {second}",
    )
    breakdown["difference"] = (breakdown[f"gap² to {second}"] - breakdown[f"gap² to {best}"]).abs()
    breakdown = breakdown.sort_values("difference", ascending=False).drop(columns="difference")

    dist_table = pd.DataFrame({"cluster": np.arange(len(centers)), "distance": dists})
    return best, second, dist_table, breakdown.reset_index(drop=True)


# --------------------------------------------------------------------------
# 6. Recommendations
# --------------------------------------------------------------------------
def recommend(df: pd.DataFrame, X: pd.DataFrame, labels: np.ndarray, movie_idx: int, n: int = 10) -> pd.DataFrame:
    """The n movies in the same cluster that are closest to the chosen movie."""
    cluster = labels[movie_idx]
    members = np.flatnonzero((labels == cluster) & (np.arange(len(df)) != movie_idx))
    x = X.iloc[movie_idx].to_numpy()
    d = np.linalg.norm(X.to_numpy()[members] - x, axis=1)
    top = members[np.argsort(d)[:n]]

    mine = set(split_genres(df["genres"].iloc[[movie_idx]])[0])
    out = df.loc[top, ["title", "year", "genres", "vote_average", "vote_count", "overview"]].copy()
    out.insert(0, "distance", np.sort(d)[:n].round(3))
    out["shared genres"] = [", ".join(sorted(mine & set(g))) or "-" for g in split_genres(out["genres"])]
    out = out.rename(columns={"vote_average": "rating", "vote_count": "votes"})
    out.index = top
    return out


def typical_distance(X: pd.DataFrame, labels: np.ndarray, movie_idx: int) -> float:
    """Median distance from the movie to the other movies in its cluster (a reference point)."""
    members = np.flatnonzero((labels == labels[movie_idx]) & (np.arange(len(X)) != movie_idx))
    x = X.iloc[movie_idx].to_numpy()
    return float(np.median(np.linalg.norm(X.to_numpy()[members] - x, axis=1)))
