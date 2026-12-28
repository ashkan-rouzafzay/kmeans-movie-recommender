"""
🎬 K-Means Movie Recommender (Streamlit)

Run:   streamlit run app.py
Data:  movie_dataset.csv in the same folder (or upload it in the sidebar)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import charts
import recommender as rec

st.set_page_config(page_title="K-Means Movie Recommender", page_icon="🎬", layout="wide")

DATA_PATH = Path(__file__).parent / "movie_dataset.csv"


# --------------------------------------------------------------------------
# Cached steps (each one reruns only when its inputs change)
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading movies…")
def load_data(source):
    return rec.load_movies(source)


@st.cache_data(show_spinner="Building feature vectors…")
def get_features(_df, data_key, numeric, use_genres, genre_weight):
    return rec.build_features(_df, list(numeric), use_genres, genre_weight)


@st.cache_data(show_spinner="Trying K = 2 … 15 (elbow + silhouette)…")
def get_k_scores(_X, feature_key):
    return rec.k_scores(_X.to_numpy())


@st.cache_data(show_spinner="Running K-means…")
def get_kmeans(_X, feature_key, k):
    return rec.fit_kmeans(_X.to_numpy(), k)


@st.cache_data(show_spinner="Projecting to 2-D for the plots…")
def get_pca(_X, feature_key):
    return rec.pca_2d(_X.to_numpy())


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def decision(text):
    st.success(f"**Decision:** {text}")


# --------------------------------------------------------------------------
# Sidebar: data + settings
# --------------------------------------------------------------------------
st.sidebar.header("⚙️ Settings")

if DATA_PATH.exists():
    source, data_key = str(DATA_PATH), f"{DATA_PATH}:{DATA_PATH.stat().st_mtime}"
    st.sidebar.caption(f"Data: `{DATA_PATH.name}`")
else:
    upload = st.sidebar.file_uploader("Upload movie_dataset.csv", type="csv")
    if upload is None:
        st.title("🎬 K-Means Movie Recommender")
        st.info("Put **movie_dataset.csv** next to app.py, or upload it in the sidebar.")
        st.stop()
    source, data_key = upload.getvalue(), f"upload:{upload.name}:{upload.size}"

st.sidebar.subheader("Features")
use_genres = st.sidebar.checkbox("Genres", value=True)
genre_weight = st.sidebar.slider(
    "Genre weight", 0.5, 4.0, 2.0, 0.5, disabled=not use_genres,
    help="Each genre is a 0/1 column multiplied by this number. Higher = genre matters more than the numbers.",
)
numeric = st.sidebar.multiselect(
    "Numeric features (standardised)", list(rec.NUMERIC_FEATURES), default=list(rec.NUMERIC_FEATURES),
)
st.sidebar.subheader("K-means")
k = st.sidebar.slider("Number of clusters (K)", 2, 12, 8)
st.sidebar.subheader("Recommendations")
n_recs = st.sidebar.slider("How many movies to recommend", 5, 20, 10)
st.sidebar.caption("Random seed is fixed (42), so results are reproducible.")

if not use_genres and not numeric:
    st.warning("Pick at least one feature in the sidebar.")
    st.stop()

# --------------------------------------------------------------------------
# Data and model
# --------------------------------------------------------------------------
df = load_data(source)
feature_key = (data_key, tuple(numeric), use_genres, genre_weight if use_genres else 0)
X = get_features(df, data_key, tuple(numeric), use_genres, genre_weight)
scores = get_k_scores(X, feature_key)
km = get_kmeans(X, feature_key, k)
pca, coords = get_pca(X, feature_key)
profiles = rec.cluster_profiles(df, km.labels)
names = dict(zip(profiles["cluster"], profiles["name"]))
if X.shape[1] > 1:
    ev = pca.explained_variance_ratio_
    axis_names = (f"PCA 1 ({ev[0]:.0%} of variance)", f"PCA 2 ({ev[1]:.0%} of variance)")
else:  # one feature: plot it on x, spread points vertically so they are visible
    axis_names = (f"{X.columns[0]} (standardised)", "random jitter (only to spread the points)")

# --------------------------------------------------------------------------
# Header + movie picker
# --------------------------------------------------------------------------
st.title("🎬 K-Means Movie Recommender")
st.caption(
    f"Pick a movie you watched. {len(df):,} movies are grouped with K-means, and the app recommends "
    "the closest movies from your movie's cluster. Every step below shows what the algorithm decided."
)

labels = df["label"].tolist()
default = labels.index("Inception (2010)") if "Inception (2010)" in labels else 0
choice = st.selectbox("🎞️ A movie you watched (type to search)", labels, index=default)
idx = labels.index(choice)
movie = df.iloc[idx]

# ==========================================================================
# STEP 1: the input
# ==========================================================================
st.header("Step 1 · Your movie")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rating", f"{movie['vote_average']:.1f} / 10")
c2.metric("Votes", f"{movie['vote_count']:,}")
c3.metric("Year", int(movie["year"]))
c4.metric("Runtime", f"{int(movie['runtime'])} min")
st.markdown(f"**Genres:** {movie['genres']}")
if isinstance(movie.get("overview"), str):
    st.caption(movie["overview"])

# ==========================================================================
# STEP 2: features
# ==========================================================================
st.header("Step 2 · Turn every movie into numbers")
left, right = st.columns([1, 1])
with left:
    st.markdown(
        f"""
K-means only understands numbers, so every movie becomes a vector of **{X.shape[1]} features**:

* **Genres** become one 0/1 column each (×{genre_weight if use_genres else 0} weight).
* **Numbers** (rating, votes, popularity, year, runtime) are **standardised**
  to mean 0 and std 1, so that *year ≈ 2000* doesn't outweigh *rating ≈ 7*.
* Votes and popularity are log-transformed first because a few blockbusters
  have huge values.
"""
    )
    decision(
        f"each of the {len(df):,} movies is now a point in a {X.shape[1]}-dimensional space. "
        "Movies that are close in this space are similar."
    )
with right:
    original = {
        "Rating": f"{movie['vote_average']:.2f}",
        "Votes (log)": f"{movie['vote_count']:,} votes",
        "Popularity (log)": f"{movie['popularity']:.1f}",
        "Release year": str(int(movie["year"])),
        "Runtime": f"{int(movie['runtime'])} min",
    }
    vec = X.iloc[idx]
    vec = vec[(vec != 0) | ~vec.index.str.startswith("Genre:")]
    shown = pd.DataFrame({
        "feature": vec.index,
        "original value": [original.get(f, "yes") for f in vec.index],
        "value K-means uses": vec.round(3).to_numpy(),
    })
    st.markdown(f"**{movie['title']} as a feature vector** (genres it doesn't have are 0 and hidden)")
    st.dataframe(shown, hide_index=True)

# ==========================================================================
# STEP 3: choose K
# ==========================================================================
st.header("Step 3 · How many clusters? (choosing K)")
best_k = int(scores.loc[scores["silhouette"].idxmax(), "k"])
a, b = st.columns(2)
with a:
    show(charts.elbow_chart(scores, k))
with b:
    show(charts.silhouette_chart(scores, k))
st.markdown(
    "* **Elbow:** inertia always drops as K grows; look for the bend where adding clusters stops helping much.\n"
    "* **Silhouette:** how much closer each movie is to its own cluster than to the next one (−1 … 1)."
)
sil_k = float(scores.loc[scores["k"] == k, "silhouette"].iloc[0]) if k in scores["k"].values else float("nan")
decision(
    f"you chose **K = {k}** (silhouette {sil_k:.3f}). The highest silhouette is at K = {best_k}. "
    "Change K in the sidebar and watch the clusters below change."
)
with st.expander("Scores table"):
    st.dataframe(scores.round(4), hide_index=True)

# ==========================================================================
# STEP 4: K-means iterations
# ==========================================================================
st.header("Step 4 · Watch K-means build the clusters")
st.markdown(
    "K-means repeats two steps until nothing changes: **(1) assign** every movie to its nearest centroid, "
    "**(2) update** each centroid to the average of its movies. Move the slider to replay each iteration."
)
n_hist = len(km.history_labels)
it = st.slider("Iteration", 1, n_hist, n_hist) if n_hist > 1 else 1
a, b = st.columns([2, 1])
with a:
    show(charts.cluster_scatter(
        coords, km.history_labels[it - 1], pca.transform(km.history_centers[it - 1]),
        f"Clusters after iteration {it} of {km.n_iter}", axis_names=axis_names,
    ))
with b:
    show(charts.inertia_by_iteration(km.history_inertia, it))
    st.metric("Movies that switched cluster in this iteration", f"{km.moved(it):,}")
    st.caption("Plots use PCA to squeeze the features into 2-D. K-means itself uses all of them.")
    if n_hist < km.n_iter:
        st.caption(f"The replay shows the first {n_hist} of {km.n_iter} iterations; the final result is below.")
decision(
    f"K-means converged after **{km.n_iter} iterations**: the centroids barely move any more "
    "(the change fell below scikit-learn's tolerance), so every movie now has a final cluster."
)

st.subheader("The final clusters")
show(charts.cluster_scatter(
    coords, km.labels, pca.transform(km.centers), f"Final K-means clusters (K = {k})",
    names=names, movie_xy=coords[idx], movie_title=movie["title"], axis_names=axis_names,
))
st.dataframe(profiles, hide_index=True)

# ==========================================================================
# STEP 5: the decision for your movie
# ==========================================================================
st.header("Step 5 · Which cluster does your movie belong to?")
best, second, dist_table, breakdown = rec.explain_assignment(X, km.centers, idx)
d_best = dist_table.loc[best, "distance"]
d_second = dist_table.loc[second, "distance"]
a, b = st.columns(2)
with a:
    show(charts.distance_bars(dist_table, names, best))
with b:
    show(charts.feature_pull(breakdown, best, second))
decision(
    f"**{movie['title']}** goes to **cluster {best} ({names[best]})**, because its centroid is the closest "
    f"(distance {d_best:.2f}). The runner-up is cluster {second} ({names[second]}) at {d_second:.2f}."
)
with st.expander("Feature-by-feature breakdown (squared gaps add up to the squared distance)"):
    st.dataframe(breakdown.round(3), hide_index=True)

# ==========================================================================
# STEP 6: recommendations
# ==========================================================================
st.header("Step 6 · Recommendations")
recs = rec.recommend(df, X, km.labels, idx, n_recs)
st.markdown(
    f"Within cluster {best} ({int((km.labels == best).sum()):,} movies), we rank every movie by its "
    f"distance to **{movie['title']}** and keep the {len(recs)} closest."
)
table = recs.drop(columns="overview").reset_index(drop=True)
table.insert(0, "#", range(1, len(table) + 1))
st.dataframe(
    table, hide_index=True,
    column_config={
        "rating": st.column_config.NumberColumn(format="%.1f"),
        "distance": st.column_config.NumberColumn(help="Smaller = more similar"),
    },
)
typical = rec.typical_distance(X, km.labels, idx)
show(charts.recommendation_distances(recs, best, typical))
decision(
    f"recommend **{recs['title'].iloc[0]}** first: it is the nearest movie to {movie['title']} "
    f"inside cluster {best} (distance {recs['distance'].iloc[0]:.2f}, versus {typical:.2f} for a typical "
    "movie in the same cluster)."
)
with st.expander("What are these movies about?"):
    for rank, (_, r) in enumerate(recs.iterrows(), start=1):
        st.markdown(f"**{rank}. {r['title']} ({r['year']})** · {r['genres']} · ⭐ {r['rating']:.1f}")
        if isinstance(r["overview"], str):
            st.caption(r["overview"])
