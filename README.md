# K-Means Movie Recommender

[![tests](https://github.com/ashkan-rouzafzay/kmeans-movie-recommender/actions/workflows/tests.yml/badge.svg)](https://github.com/ashkan-rouzafzay/kmeans-movie-recommender/actions/workflows/tests.yml)

Pick a movie you watched. The app groups ~18,000 movies with **K-means** and
recommends the closest movies from the same cluster. Each step of the
algorithm is shown on screen, along with what it decided.

Individual university project. The goal is not only to recommend a movie, but to make every decision of the algorithm visible.

![App](images/app.png)

## Run it

Put these files in the same folder as `movie_dataset.csv`, then:

```bash
pip install -r requirements.txt
streamlit run app.py
```

(No CSV next to `app.py`? The app asks you to upload it in the sidebar.)

## Files

| File | What it does |
|---|---|
| `app.py` | The Streamlit page: sidebar settings and steps 1–6 |
| `recommender.py` | The ML part: cleaning, features, K-means, decisions, recommendations |
| `charts.py` | The matplotlib charts |

## The six steps in the app

1. **Your movie**: the input (rating, votes, year, runtime, genres).
2. **Features**: every movie becomes a vector. Genres are 0/1 columns
   (× a weight), and the numeric columns are standardised. Votes and popularity are log-transformed first.
3. **Choose K**: elbow plot (inertia) and silhouette score for K = 2…15.
4. **Run K-means**: replay every iteration (assign → update centroids) and
   see how many movies switch cluster each time. Then the final clusters with
   automatic names (e.g. *Action / Adventure · popular*).
5. **Decision**: the distance from your movie to every centroid (nearest
   wins), plus which features pulled it toward the winner and which toward the runner-up.
6. **Recommendations**: the movies in the same cluster closest to yours,
   ranked by Euclidean distance.

## Things to try in the sidebar

* Change **K** and see how the clusters and recommendations change.
* Set the **genre weight** to 0.5, then 4: is the system recommending by genre or by popularity?
* Turn genres off and keep only *Release year*: K-means on a single feature.

Using it from a notebook works too:

```python
import recommender as rec
df = rec.load_movies("movie_dataset.csv")
X = rec.build_features(df, list(rec.NUMERIC_FEATURES), use_genres=True, genre_weight=2)
km = rec.fit_kmeans(X.to_numpy(), k=8)
idx = df.index[df.label == "Inception (2010)"][0]
print(rec.recommend(df, X, km.labels, idx, n=10))
```

## Data

The dataset is not included. The app needs a CSV of movies with these columns from The Movie Database (TMDB): `id`, `title`, `genres`, `overview`, `release_date`, `runtime`, `vote_average`, `vote_count` and `popularity`.

## Limits

- The recommendations use movie features only, not what other users liked.
- K-means puts every movie in exactly one cluster, so a good match just outside the cluster is missed.

## Tools

Python, pandas, scikit-learn, matplotlib, Streamlit

## Tests

```bash
pip install pytest
pytest
```
