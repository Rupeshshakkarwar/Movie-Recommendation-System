"""
CineMatch AI - Advanced Movie Recommendation Engine
Self-contained ML engine using TF-IDF + Cosine Similarity.
"""

import pickle
from collections import Counter
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_VERSION = "cinematch-ai-v2"
MODEL_PATH = Path("model.pkl")

MOVIES_DATA = [
    {"movieId": 1,  "title": "The Dark Knight",             "genres": "Action Crime Drama Thriller",         "year": 2008, "rating": 9.0, "votes": 2800000, "poster": "🦇"},
    {"movieId": 2,  "title": "Inception",                   "genres": "Action Adventure SciFi Thriller",     "year": 2010, "rating": 8.8, "votes": 2300000, "poster": "🌀"},
    {"movieId": 3,  "title": "Interstellar",                "genres": "Adventure Drama SciFi",               "year": 2014, "rating": 8.7, "votes": 1900000, "poster": "🚀"},
    {"movieId": 4,  "title": "The Godfather",               "genres": "Crime Drama",                         "year": 1972, "rating": 9.2, "votes": 1900000, "poster": "🎩"},
    {"movieId": 5,  "title": "Pulp Fiction",                "genres": "Crime Drama Thriller",                "year": 1994, "rating": 8.9, "votes": 2100000, "poster": "💼"},
    {"movieId": 6,  "title": "The Shawshank Redemption",    "genres": "Drama",                               "year": 1994, "rating": 9.3, "votes": 2700000, "poster": "⛓️"},
    {"movieId": 7,  "title": "Forrest Gump",                "genres": "Comedy Drama Romance",                "year": 1994, "rating": 8.8, "votes": 2100000, "poster": "🏃"},
    {"movieId": 8,  "title": "The Matrix",                  "genres": "Action SciFi",                        "year": 1999, "rating": 8.7, "votes": 1900000, "poster": "💊"},
    {"movieId": 9,  "title": "Goodfellas",                  "genres": "Biography Crime Drama",               "year": 1990, "rating": 8.7, "votes": 1100000, "poster": "🔫"},
    {"movieId": 10, "title": "Fight Club",                  "genres": "Drama Mystery Thriller",              "year": 1999, "rating": 8.8, "votes": 2100000, "poster": "👊"},
    {"movieId": 11, "title": "The Silence of the Lambs",    "genres": "Crime Horror Thriller",               "year": 1991, "rating": 8.6, "votes": 1400000, "poster": "🦋"},
    {"movieId": 12, "title": "Schindler's List",            "genres": "Biography Drama History War",         "year": 1993, "rating": 9.0, "votes": 1400000, "poster": "📜"},
    {"movieId": 13, "title": "The Lord of the Rings",       "genres": "Adventure Fantasy",                   "year": 2001, "rating": 8.8, "votes": 1800000, "poster": "💍"},
    {"movieId": 14, "title": "Star Wars: A New Hope",       "genres": "Action Adventure Fantasy SciFi",     "year": 1977, "rating": 8.6, "votes": 1400000, "poster": "⚔️"},
    {"movieId": 15, "title": "Avengers: Endgame",           "genres": "Action Adventure SciFi",             "year": 2019, "rating": 8.4, "votes": 1200000, "poster": "🦸"},
    {"movieId": 16, "title": "Iron Man",                    "genres": "Action Adventure SciFi",             "year": 2008, "rating": 7.9, "votes": 950000,  "poster": "🤖"},
    {"movieId": 17, "title": "Spider-Man: No Way Home",     "genres": "Action Adventure SciFi",             "year": 2021, "rating": 8.2, "votes": 820000,  "poster": "🕷️"},
    {"movieId": 18, "title": "Black Panther",               "genres": "Action Adventure SciFi",             "year": 2018, "rating": 7.3, "votes": 700000,  "poster": "🐾"},
    {"movieId": 19, "title": "Doctor Strange",              "genres": "Action Adventure Fantasy SciFi",     "year": 2016, "rating": 7.5, "votes": 690000,  "poster": "🔮"},
    {"movieId": 20, "title": "Thor: Ragnarok",              "genres": "Action Adventure Comedy SciFi",      "year": 2017, "rating": 7.9, "votes": 780000,  "poster": "⚡"},
    {"movieId": 21, "title": "Guardians of the Galaxy",     "genres": "Action Adventure Comedy SciFi",      "year": 2014, "rating": 8.0, "votes": 1000000, "poster": "🌌"},
    {"movieId": 22, "title": "Deadpool",                    "genres": "Action Adventure Comedy SciFi",      "year": 2016, "rating": 8.0, "votes": 920000,  "poster": "🗡️"},
    {"movieId": 23, "title": "Joker",                       "genres": "Crime Drama Thriller",               "year": 2019, "rating": 8.4, "votes": 1300000, "poster": "🃏"},
    {"movieId": 24, "title": "Batman Begins",               "genres": "Action Crime Drama",                 "year": 2005, "rating": 8.2, "votes": 1400000, "poster": "🌃"},
    {"movieId": 25, "title": "The Dark Knight Rises",       "genres": "Action Crime Drama Thriller",        "year": 2012, "rating": 8.4, "votes": 1600000, "poster": "🌆"},
    {"movieId": 26, "title": "Titanic",                     "genres": "Drama Romance",                      "year": 1997, "rating": 7.9, "votes": 1200000, "poster": "🚢"},
    {"movieId": 27, "title": "Avatar",                      "genres": "Action Adventure Fantasy SciFi",     "year": 2009, "rating": 7.9, "votes": 1300000, "poster": "🌿"},
    {"movieId": 28, "title": "Jurassic Park",               "genres": "Adventure SciFi Thriller",           "year": 1993, "rating": 8.2, "votes": 950000,  "poster": "🦕"},
    {"movieId": 29, "title": "The Lion King",               "genres": "Animation Adventure Drama",          "year": 1994, "rating": 8.5, "votes": 1000000, "poster": "🦁"},
    {"movieId": 30, "title": "Toy Story",                   "genres": "Animation Adventure Comedy Family",  "year": 1995, "rating": 8.3, "votes": 1000000, "poster": "🤠"},
    {"movieId": 31, "title": "Finding Nemo",                "genres": "Animation Adventure Comedy Family",  "year": 2003, "rating": 8.2, "votes": 1000000, "poster": "🐠"},
    {"movieId": 32, "title": "Up",                          "genres": "Animation Adventure Comedy Drama",   "year": 2009, "rating": 8.3, "votes": 1100000, "poster": "🎈"},
    {"movieId": 33, "title": "WALL-E",                      "genres": "Animation Adventure Family Romance SciFi", "year": 2008, "rating": 8.4, "votes": 1100000, "poster": "🤖"},
    {"movieId": 34, "title": "Inside Out",                  "genres": "Animation Adventure Comedy Drama",   "year": 2015, "rating": 8.2, "votes": 780000,  "poster": "😊"},
    {"movieId": 35, "title": "Coco",                        "genres": "Animation Adventure Comedy Drama",   "year": 2017, "rating": 8.4, "votes": 560000,  "poster": "💀"},
    {"movieId": 36, "title": "Parasite",                    "genres": "Comedy Drama Mystery Thriller",      "year": 2019, "rating": 8.5, "votes": 780000,  "poster": "🏠"},
    {"movieId": 37, "title": "Knives Out",                  "genres": "Comedy Crime Drama Mystery Thriller","year": 2019, "rating": 7.9, "votes": 560000,  "poster": "🔪"},
    {"movieId": 38, "title": "Gone Girl",                   "genres": "Drama Mystery Thriller",             "year": 2014, "rating": 8.1, "votes": 870000,  "poster": "👁️"},
    {"movieId": 39, "title": "Se7en",                       "genres": "Crime Drama Mystery Thriller",       "year": 1995, "rating": 8.6, "votes": 1600000, "poster": "📦"},
    {"movieId": 40, "title": "Zodiac",                      "genres": "Crime Drama Mystery Thriller",       "year": 2007, "rating": 7.7, "votes": 460000,  "poster": "♓"},
    {"movieId": 41, "title": "Prisoners",                   "genres": "Crime Drama Mystery Thriller",       "year": 2013, "rating": 8.1, "votes": 680000,  "poster": "🔒"},
    {"movieId": 42, "title": "Memento",                     "genres": "Mystery Thriller",                   "year": 2000, "rating": 8.4, "votes": 1200000, "poster": "📸"},
    {"movieId": 43, "title": "Shutter Island",              "genres": "Mystery Thriller",                   "year": 2010, "rating": 8.1, "votes": 1200000, "poster": "🏝️"},
    {"movieId": 44, "title": "The Prestige",                "genres": "Drama Mystery SciFi Thriller",       "year": 2006, "rating": 8.5, "votes": 1300000, "poster": "🎩"},
    {"movieId": 45, "title": "Whiplash",                    "genres": "Drama Music",                        "year": 2014, "rating": 8.5, "votes": 780000,  "poster": "🥁"},
    {"movieId": 46, "title": "La La Land",                  "genres": "Comedy Drama Music Romance",         "year": 2016, "rating": 8.0, "votes": 560000,  "poster": "🌃"},
    {"movieId": 47, "title": "Bohemian Rhapsody",           "genres": "Biography Drama Music",              "year": 2018, "rating": 7.9, "votes": 560000,  "poster": "🎸"},
    {"movieId": 48, "title": "The Imitation Game",          "genres": "Biography Drama Mystery Thriller War","year": 2014,"rating": 8.0, "votes": 750000,  "poster": "🧩"},
    {"movieId": 49, "title": "The Social Network",          "genres": "Biography Drama",                    "year": 2010, "rating": 7.8, "votes": 670000,  "poster": "💻"},
    {"movieId": 50, "title": "The Wolf of Wall Street",     "genres": "Biography Comedy Crime Drama",       "year": 2013, "rating": 8.2, "votes": 1300000, "poster": "💰"},
    {"movieId": 51, "title": "Catch Me If You Can",         "genres": "Biography Crime Drama Thriller",     "year": 2002, "rating": 8.1, "votes": 870000,  "poster": "✈️"},
    {"movieId": 52, "title": "Saving Private Ryan",         "genres": "Drama War",                          "year": 1998, "rating": 8.6, "votes": 1300000, "poster": "🎖️"},
    {"movieId": 53, "title": "Hacksaw Ridge",               "genres": "Biography Drama History War",        "year": 2016, "rating": 8.1, "votes": 560000,  "poster": "🏥"},
    {"movieId": 54, "title": "1917",                        "genres": "Drama History War",                  "year": 2019, "rating": 8.3, "votes": 560000,  "poster": "🪖"},
    {"movieId": 55, "title": "Dunkirk",                     "genres": "Action Drama History Thriller War",  "year": 2017, "rating": 7.9, "votes": 560000,  "poster": "⛵"},
    {"movieId": 56, "title": "Mad Max: Fury Road",          "genres": "Action Adventure SciFi Thriller",   "year": 2015, "rating": 8.1, "votes": 1000000, "poster": "🚗"},
    {"movieId": 57, "title": "John Wick",                   "genres": "Action Crime Thriller",              "year": 2014, "rating": 7.4, "votes": 670000,  "poster": "🐕"},
    {"movieId": 58, "title": "Mission Impossible",          "genres": "Action Adventure Thriller",          "year": 1996, "rating": 7.1, "votes": 360000,  "poster": "🕵️"},
    {"movieId": 59, "title": "The Bourne Identity",         "genres": "Action Adventure Mystery Thriller",  "year": 2002, "rating": 7.9, "votes": 670000,  "poster": "🗺️"},
    {"movieId": 60, "title": "Casino Royale",               "genres": "Action Adventure Thriller",          "year": 2006, "rating": 8.0, "votes": 780000,  "poster": "🃏"},
    {"movieId": 61, "title": "Blade Runner 2049",           "genres": "Drama Mystery SciFi Thriller",       "year": 2017, "rating": 8.0, "votes": 560000,  "poster": "🌧️"},
    {"movieId": 62, "title": "Gravity",                     "genres": "Adventure Drama SciFi Thriller",     "year": 2013, "rating": 7.7, "votes": 670000,  "poster": "🌍"},
    {"movieId": 63, "title": "The Martian",                 "genres": "Adventure Drama SciFi",              "year": 2015, "rating": 8.0, "votes": 780000,  "poster": "🔴"},
    {"movieId": 64, "title": "Ex Machina",                  "genres": "Drama Mystery SciFi Thriller",       "year": 2014, "rating": 7.7, "votes": 560000,  "poster": "🤖"},
    {"movieId": 65, "title": "Her",                         "genres": "Drama Romance SciFi",                "year": 2013, "rating": 8.0, "votes": 670000,  "poster": "❤️"},
    {"movieId": 66, "title": "Get Out",                     "genres": "Horror Mystery Thriller",            "year": 2017, "rating": 7.7, "votes": 560000,  "poster": "😨"},
    {"movieId": 67, "title": "A Quiet Place",               "genres": "Drama Horror SciFi Thriller",        "year": 2018, "rating": 7.5, "votes": 470000,  "poster": "🤫"},
    {"movieId": 68, "title": "It",                          "genres": "Horror Mystery Thriller",            "year": 2017, "rating": 7.3, "votes": 460000,  "poster": "🎈"},
    {"movieId": 69, "title": "The Conjuring",               "genres": "Horror Mystery Thriller",            "year": 2013, "rating": 7.5, "votes": 460000,  "poster": "👻"},
    {"movieId": 70, "title": "Alien",                       "genres": "Horror SciFi Thriller",              "year": 1979, "rating": 8.5, "votes": 870000,  "poster": "👾"},
    {"movieId": 71, "title": "Terminator 2",                "genres": "Action SciFi Thriller",              "year": 1991, "rating": 8.6, "votes": 1100000, "poster": "🤖"},
    {"movieId": 72, "title": "Back to the Future",          "genres": "Adventure Comedy SciFi",             "year": 1985, "rating": 8.5, "votes": 1200000, "poster": "⏰"},
    {"movieId": 73, "title": "Harry Potter Sorcerer's Stone","genres": "Adventure Family Fantasy",           "year": 2001, "rating": 7.6, "votes": 680000,  "poster": "⚡"},
    {"movieId": 74, "title": "Harry Potter Deathly Hallows","genres": "Adventure Drama Fantasy",             "year": 2011, "rating": 8.1, "votes": 680000,  "poster": "🪄"},
    {"movieId": 75, "title": "The Hobbit",                  "genres": "Adventure Fantasy",                  "year": 2012, "rating": 7.8, "votes": 780000,  "poster": "🧙"},
    {"movieId": 76, "title": "Pirates of the Caribbean",    "genres": "Action Adventure Comedy Fantasy",    "year": 2003, "rating": 8.1, "votes": 1000000, "poster": "🏴‍☠️"},
    {"movieId": 77, "title": "Logan",                       "genres": "Action Drama SciFi",                 "year": 2017, "rating": 8.1, "votes": 670000,  "poster": "🐺"},
    {"movieId": 78, "title": "No Country for Old Men",      "genres": "Crime Drama Thriller",               "year": 2007, "rating": 8.2, "votes": 960000,  "poster": "🤠"},
    {"movieId": 79, "title": "12 Angry Men",                "genres": "Crime Drama",                        "year": 1957, "rating": 9.0, "votes": 800000,  "poster": "👨"},
    {"movieId": 80, "title": "Leon: The Professional",      "genres": "Action Crime Drama Thriller",        "year": 1994, "rating": 8.5, "votes": 1100000, "poster": "🌱"},
]

TRAILER_LINKS = {
    "The Dark Knight": "https://www.youtube.com/results?search_query=The+Dark+Knight+official+trailer",
    "Inception": "https://www.youtube.com/results?search_query=Inception+official+trailer",
    "Interstellar": "https://www.youtube.com/results?search_query=Interstellar+official+trailer",
    "The Godfather": "https://www.youtube.com/results?search_query=The+Godfather+official+trailer",
    "Avengers: Endgame": "https://www.youtube.com/results?search_query=Avengers+Endgame+official+trailer",
}

MOOD_TO_GENRES = {
    "Any Mood": [],
    "Action Night": ["Action", "Thriller", "Adventure"],
    "Feel Good": ["Comedy", "Animation", "Family", "Romance"],
    "Mind Bending": ["SciFi", "Mystery", "Thriller"],
    "Emotional Drama": ["Drama", "Romance", "Biography"],
    "Horror Mode": ["Horror", "Thriller", "Mystery"],
    "War & History": ["War", "History", "Biography"],
}


def _rating_bucket(rating: float) -> str:
    if rating >= 8.8:
        return "masterpiece elite classic"
    if rating >= 8.2:
        return "high rated popular blockbuster"
    if rating >= 7.6:
        return "good entertaining mainstream"
    return "watchable niche"


def _decade(year: int) -> str:
    return f"{int(year)//10*10}s"


def prepare_dataframe() -> pd.DataFrame:
    df = pd.DataFrame(MOVIES_DATA).drop_duplicates(subset="title").reset_index(drop=True)
    df["decade"] = df["year"].apply(_decade)
    df["rating_bucket"] = df["rating"].apply(_rating_bucket)
    df["search_text"] = (
        df["title"].str.replace(":", " ", regex=False) + " " +
        df["genres"] + " " +
        df["decade"] + " " +
        df["rating_bucket"]
    )
    df["trailer"] = df["title"].map(TRAILER_LINKS).fillna(
        "https://www.youtube.com/results?search_query=" + df["title"].str.replace(" ", "+") + "+official+trailer"
    )
    return df


def build_model(force: bool = False):
    df = prepare_dataframe()
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(df["search_text"])
    cosine_sim = cosine_similarity(tfidf_matrix)
    model = {
        "version": MODEL_VERSION,
        "movies": df,
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "cosine_sim": cosine_sim,
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    return model


def load_or_build_model():
    if MODEL_PATH.exists():
        try:
            with open(MODEL_PATH, "rb") as f:
                model = pickle.load(f)
            if model.get("version") == MODEL_VERSION:
                return model
        except Exception:
            pass
    return build_model(force=True)


def get_recommendations(title: str, n: int, data, mood: str = "Any Mood", min_rating: float = 0.0, year_range=(1900, 2030)):
    df = data["movies"]
    sim = data["cosine_sim"]
    matches = df[df["title"] == title]
    if matches.empty:
        return []
    idx = matches.index[0]
    scores = sorted(enumerate(sim[idx]), key=lambda x: x[1], reverse=True)
    mood_genres = MOOD_TO_GENRES.get(mood, [])
    results = []
    for i, score in scores:
        if i == idx:
            continue
        row = df.iloc[i]
        if row["rating"] < min_rating:
            continue
        if not (year_range[0] <= row["year"] <= year_range[1]):
            continue
        if mood_genres and not any(g in row["genres"].split() for g in mood_genres):
            continue
        genre_overlap = len(set(matches.iloc[0]["genres"].split()) & set(row["genres"].split()))
        adjusted_score = min(0.99, float(score) + (0.03 * genre_overlap) + (0.02 if row["rating"] >= 8.5 else 0))
        results.append({
            "title": row["title"],
            "genres": row["genres"].replace(" ", " · "),
            "year": int(row["year"]),
            "rating": float(row["rating"]),
            "votes": int(row["votes"]),
            "poster": row["poster"],
            "score": adjusted_score,
            "trailer": row["trailer"],
            "decade": row["decade"],
        })
        if len(results) >= n:
            break
    return results


def get_top_rated(data, n=8):
    return data["movies"].nlargest(n, "rating")[["title", "rating", "poster", "year", "genres", "trailer"]].to_dict("records")


def get_trending(data, n=8):
    df = data["movies"].copy()
    df["trend_score"] = df["rating"] * np.log10(df["votes"] + 1)
    return df.nlargest(n, "trend_score")[["title", "rating", "poster", "year", "genres", "trailer"]].to_dict("records")


def get_genre_stats(data):
    all_genres = []
    for g in data["movies"]["genres"]:
        all_genres.extend(g.split())
    return Counter(all_genres)


def search_movies(query: str, data, limit=10):
    df = data["movies"]
    if not query:
        return []
    mask = df["title"].str.contains(query, case=False, na=False) | df["genres"].str.contains(query, case=False, na=False)
    return df[mask].head(limit)[["title", "year", "rating", "poster", "genres"]].to_dict("records")
