"""Tests on a small made-up dataset, so they run without the real movie file."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import recommender as rec


@pytest.fixture
def movies(tmp_path):
    rng = np.random.default_rng(0)
    genres = ["Action, Adventure", "Romance, Drama", "Horror"]
    n = 90
    data = pd.DataFrame({
        "id": range(n),
        "title": [f"Movie {i}" for i in range(n)],
        "genres": [genres[i % 3] for i in range(n)],
        "overview": "A test movie.",
        "release_date": [f"{1980 + i % 40}-01-01" for i in range(n)],
        "runtime": rng.integers(80, 160, n),
        "vote_average": rng.uniform(4, 9, n).round(1),
        "vote_count": rng.integers(10, 5000, n),
        "popularity": rng.uniform(1, 50, n),
    })
    data.loc[0, "runtime"] = 0  # must be removed by load_movies
    path = tmp_path / "movies.csv"
    data.to_csv(path, index=False)
    return rec.load_movies(path)


def test_load_movies_removes_rows_without_runtime(movies):
    assert len(movies) == 89
    assert (movies["runtime"] > 0).all()


def test_recommendations_come_from_the_same_cluster(movies):
    X = rec.build_features(movies, list(rec.NUMERIC_FEATURES), use_genres=True, genre_weight=4)
    result = rec.fit_kmeans(X.to_numpy(), k=3)
    recs = rec.recommend(movies, X, result.labels, movie_idx=0, n=5)

    assert len(recs) == 5
    assert 0 not in recs.index  # never recommend the movie itself
    assert (result.labels[recs.index] == result.labels[0]).all()
    assert recs["distance"].is_monotonic_increasing


def test_movie_is_assigned_to_the_nearest_centroid(movies):
    X = rec.build_features(movies, list(rec.NUMERIC_FEATURES))
    result = rec.fit_kmeans(X.to_numpy(), k=4)
    best, *_ = rec.explain_assignment(X, result.centers, movie_idx=10)
    assert best == result.labels[10]
