
"""
🎬 CineMatch AI — Advanced Personalized Movie Recommendation Platform
Run: streamlit run app.py
"""

from datetime import datetime
import pandas as pd
import streamlit as st

from recommender import (
    load_or_build_model,
    get_recommendations,
    get_top_rated,
    get_trending,
    get_genre_stats,
    search_movies,
    MOOD_TO_GENRES,
)

st.set_page_config(
    page_title="CineMatch AI · Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800;900&display=swap');
* {font-family: 'Inter', sans-serif;}
.stApp {background: radial-gradient(circle at top left, #24113d 0%, #09090f 45%, #050507 100%); color: white;}
.block-container {padding-top: 1.4rem;}
.hero {border:1px solid #ffffff18; border-radius:30px; padding:42px; margin-bottom:24px; background:linear-gradient(135deg,#210b3c 0%,#101833 45%,#0b0b11 100%); box-shadow:0 20px 60px rgba(0,0,0,.35); position:relative; overflow:hidden;}
.hero:after {content:''; position:absolute; width:280px; height:280px; border-radius:50%; background:#e5091444; filter:blur(55px); right:-80px; top:-90px;}
.hero-title {font-size:4.2rem; line-height:1; font-weight:900; margin:0; background:linear-gradient(90deg,#fff,#ff6b6b,#ffd166); -webkit-background-clip:text; -webkit-text-fill-color:transparent;}
.hero-sub {color:#aab1c5; letter-spacing:2px; text-transform:uppercase; font-weight:700; margin-top:12px;}
.pill {display:inline-block; padding:7px 12px; border-radius:999px; background:#ffffff12; border:1px solid #ffffff20; margin:5px; color:#e5e7eb; font-size:.82rem;}
.card {background:linear-gradient(145deg,#181827,#0e1220); border:1px solid #ffffff14; border-radius:22px; padding:18px; margin:8px 0; box-shadow:0 12px 35px rgba(0,0,0,.28); transition:.25s; min-height:215px; position:relative; overflow:hidden;}
.card:hover {transform:translateY(-4px); border-color:#e5091470; box-shadow:0 18px 48px rgba(229,9,20,.12);}
.poster {font-size:3.2rem; width:72px; height:92px; display:flex; align-items:center; justify-content:center; border-radius:16px; background:linear-gradient(160deg,#e50914,#47206b); margin-bottom:12px;}
.title {font-weight:900; font-size:1.05rem; color:#fff; margin:0; padding-right:48px;}
.meta {color:#9aa3b5; font-size:.82rem; margin:4px 0 8px 0;}
.badge {display:inline-block; background:#f5c518; color:#0b0b0b; font-weight:900; border-radius:7px; padding:3px 8px; font-size:.75rem; margin-right:6px;}
.match {position:absolute; top:14px; right:14px; background:#22c55e22; color:#4ade80; border:1px solid #22c55e50; padding:5px 9px; border-radius:999px; font-size:.78rem; font-weight:900;}
.genre {display:inline-block; background:#ffffff12; color:#cbd5e1; border:1px solid #ffffff10; padding:3px 8px; border-radius:999px; font-size:.72rem; margin:2px;}
.stat {background:linear-gradient(145deg,#19192b,#101827); border:1px solid #ffffff12; border-radius:18px; padding:18px; text-align:center;}
.stat-num {font-size:2rem; font-weight:900; color:#ff4757;}
.stat-label {font-size:.82rem; color:#9aa3b5;}
.section {font-size:1.45rem; font-weight:900; margin:24px 0 12px 0;}
.flow {background:#050816; border:1px solid #ffffff12; border-radius:18px; padding:18px; font-family:monospace; color:#a7f3d0;}
.sidebar-note {font-size:.78rem; color:#94a3b8;}
.stButton>button {border-radius:14px!important; border:0!important; font-weight:900!important; background:linear-gradient(135deg,#e50914,#ff4757)!important; color:#fff!important; padding:12px 18px!important;}
.stDownloadButton>button {border-radius:14px!important; font-weight:800!important;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def model():
    return load_or_build_model()

data = model()
df = data["movies"]

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = "Guest"
if "history" not in st.session_state:
    st.session_state.history = []
if "watchlist" not in st.session_state:
    st.session_state.watchlist = []

# Login screen
if not st.session_state.logged_in:
    st.markdown("""
    <div class="hero">
        <p class="hero-title">🎬 CineMatch AI</p>
        <p class="hero-sub">Netflix-style personalized movie recommendation platform</p>
        <span class="pill">TF-IDF</span><span class="pill">Cosine Similarity</span><span class="pill">Content-Based Filtering</span><span class="pill">Streamlit UI</span>
    </div>
    """, unsafe_allow_html=True)
    c1, c2 = st.columns([1.1, .9])
    with c1:
        st.markdown("### 🚀 Advanced Features Added")
        st.markdown("""
        - Login / Guest mode  
        - Netflix-style dark UI  
        - Mood-based recommendations  
        - Genre, rating and year filters  
        - Trending and top-rated sections  
        - Search with instant results  
        - Trailer buttons  
        - Watchlist and recommendation history  
        - Dataset insights and ML explanation  
        """)
    with c2:
        st.markdown("### 🔐 Login")
        name = st.text_input("Enter your name", placeholder="Rupesh")
        colA, colB = st.columns(2)
        with colA:
            if st.button("Login", use_container_width=True):
                st.session_state.username = name.strip() or "Movie Fan"
                st.session_state.logged_in = True
                st.rerun()
        with colB:
            if st.button("Continue as Guest", use_container_width=True):
                st.session_state.username = "Guest"
                st.session_state.logged_in = True
                st.rerun()
    st.stop()

# Sidebar
with st.sidebar:
    st.markdown(f"### 🎬 CineMatch AI")
    st.markdown(f"<p class='sidebar-note'>Welcome, <b>{st.session_state.username}</b></p>", unsafe_allow_html=True)
    st.markdown("---")
    n_recs = st.slider("Number of recommendations", 4, 12, 6)
    mood = st.selectbox("Mood mode", list(MOOD_TO_GENRES.keys()))
    min_rating = st.slider("Minimum IMDb rating", 0.0, 9.5, 0.0, 0.1)
    year_range = st.slider("Release year range", int(df.year.min()), int(df.year.max()), (1990, int(df.year.max())))
    selected_genre = st.selectbox("Genre filter", ["All"] + sorted(get_genre_stats(data).keys()))
    st.markdown("---")
    st.markdown("### 🧠 ML Algorithm")
    st.markdown("<p class='sidebar-note'>Content-Based Filtering using TF-IDF vectors and Cosine Similarity.</p>", unsafe_allow_html=True)
    if st.button("Logout", use_container_width=True):
        st.session_state.logged_in = False
        st.rerun()

# Hero
st.markdown(f"""
<div class="hero">
    <p class="hero-title">🎬 CineMatch AI</p>
    <p class="hero-sub">Advanced AI-powered movie recommendation system</p>
    <span class="pill">Hi {st.session_state.username}</span>
    <span class="pill">{len(df)} Movies</span>
    <span class="pill">{df['genres'].str.split().explode().nunique()} Genres</span>
    <span class="pill">TF-IDF + Cosine Similarity</span>
</div>
""", unsafe_allow_html=True)

# Stats
c1, c2, c3, c4 = st.columns(4)
with c1: st.markdown(f"<div class='stat'><div class='stat-num'>{len(df)}</div><div class='stat-label'>Movies</div></div>", unsafe_allow_html=True)
with c2: st.markdown(f"<div class='stat'><div class='stat-num'>{df['genres'].str.split().explode().nunique()}</div><div class='stat-label'>Genres</div></div>", unsafe_allow_html=True)
with c3: st.markdown(f"<div class='stat'><div class='stat-num'>{df.rating.mean():.1f}⭐</div><div class='stat-label'>Average Rating</div></div>", unsafe_allow_html=True)
with c4: st.markdown(f"<div class='stat'><div class='stat-num'>{df.votes.sum()//1000000}M</div><div class='stat-label'>Total Votes</div></div>", unsafe_allow_html=True)

# Search
st.markdown("<div class='section'>🔍 Smart Movie Search</div>", unsafe_allow_html=True)
q = st.text_input("Search by movie name or genre", placeholder="Try: Batman, SciFi, Comedy, Thriller...")
if q:
    results = search_movies(q, data, limit=8)
    if results:
        cols = st.columns(4)
        for i, m in enumerate(results):
            with cols[i % 4]:
                st.markdown(f"<div class='card'><div class='poster'>{m['poster']}</div><p class='title'>{m['title']}</p><p class='meta'>{m['year']} · ⭐ {m['rating']}</p><p class='meta'>{m['genres']}</p></div>", unsafe_allow_html=True)
    else:
        st.info("No movie found. Try another keyword.")

# Trending and top rated tabs
st.markdown("<div class='section'>🔥 Explore Movies</div>", unsafe_allow_html=True)
tab1, tab2, tab3 = st.tabs(["Trending", "Top Rated", "Genre Insights"])

def mini_cards(items, cols_count=4):
    cols = st.columns(cols_count)
    for i, m in enumerate(items):
        with cols[i % cols_count]:
            st.markdown(f"""
            <div class='card'>
                <div class='poster'>{m['poster']}</div>
                <p class='title'>{m['title']}</p>
                <p class='meta'>{m['year']} · <span class='badge'>IMDb {m['rating']}</span></p>
                <a href='{m['trailer']}' target='_blank'>▶ Watch trailer</a>
            </div>
            """, unsafe_allow_html=True)

with tab1:
    mini_cards(get_trending(data, 8))
with tab2:
    mini_cards(get_top_rated(data, 8))
with tab3:
    stats = pd.DataFrame(get_genre_stats(data).items(), columns=["Genre", "Count"]).sort_values("Count", ascending=False)
    st.bar_chart(stats.set_index("Genre"))
    st.dataframe(stats, use_container_width=True, hide_index=True)

# Recommendation area
st.markdown("<div class='section'>✨ Personalized Recommendation Engine</div>", unsafe_allow_html=True)
working = df.copy()
if selected_genre != "All":
    working = working[working["genres"].str.contains(selected_genre)]
movie_titles = sorted(working["title"].tolist()) or sorted(df["title"].tolist())
default = movie_titles.index("The Dark Knight") if "The Dark Knight" in movie_titles else 0
col1, col2 = st.columns([3, 1])
with col1:
    selected_movie = st.selectbox("Choose a movie you like", movie_titles, index=default)
with col2:
    st.write("")
    st.write("")
    recommend = st.button("✨ Recommend", use_container_width=True)

if recommend:
    recs = get_recommendations(selected_movie, n_recs, data, mood=mood, min_rating=min_rating, year_range=year_range)
    st.session_state.history.insert(0, {"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "movie": selected_movie, "mood": mood})
    selected = df[df.title == selected_movie].iloc[0]
    st.markdown(f"""
    <div class='card' style='min-height:120px; border-color:#e5091470;'>
      <div class='match'>Selected</div>
      <div class='poster'>{selected.poster}</div>
      <p class='title'>{selected.title} ({selected.year})</p>
      <p class='meta'><span class='badge'>IMDb {selected.rating}</span> {selected.votes:,} votes</p>
      <p>{''.join([f'<span class="genre">{g}</span>' for g in selected.genres.split()])}</p>
      <a href='{selected.trailer}' target='_blank'>▶ Watch trailer</a>
    </div>
    """, unsafe_allow_html=True)

    if not recs:
        st.warning("No result for these filters. Reduce rating/year/mood filters and try again.")
    else:
        st.markdown(f"<div class='section'>🍿 Because you liked {selected_movie}</div>", unsafe_allow_html=True)
        cols = st.columns(3)
        for i, rec in enumerate(recs):
            with cols[i % 3]:
                pct = int(rec["score"] * 100)
                st.markdown(f"""
                <div class='card'>
                    <div class='match'>{pct}% Match</div>
                    <div class='poster'>{rec['poster']}</div>
                    <p class='title'>#{i+1} {rec['title']}</p>
                    <p class='meta'>{rec['year']} · <span class='badge'>IMDb {rec['rating']}</span></p>
                    <p>{''.join([f'<span class="genre">{g}</span>' for g in rec['genres'].split(' · ')])}</p>
                    <p class='meta'>{rec['votes']:,} votes</p>
                    <a href='{rec['trailer']}' target='_blank'>▶ Watch trailer</a>
                </div>
                """, unsafe_allow_html=True)
                if st.button(f"+ Watchlist", key=f"watch_{rec['title']}"):
                    if rec["title"] not in st.session_state.watchlist:
                        st.session_state.watchlist.append(rec["title"])
                        st.success("Added to watchlist")

# Watchlist and history
st.markdown("<div class='section'>🧾 My Activity</div>", unsafe_allow_html=True)
activity1, activity2 = st.columns(2)
with activity1:
    st.markdown("#### ❤️ Watchlist")
    if st.session_state.watchlist:
        for item in st.session_state.watchlist:
            st.markdown(f"- {item}")
    else:
        st.caption("No movies added yet.")
with activity2:
    st.markdown("#### 🕘 Recommendation History")
    if st.session_state.history:
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True, hide_index=True)
        st.download_button("Download History CSV", hist_df.to_csv(index=False), "cinematch_history.csv", "text/csv")
    else:
        st.caption("No searches yet.")

# ML explanation
st.markdown("<div class='section'>🧠 How the ML Works</div>", unsafe_allow_html=True)
a, b, c = st.columns(3)
with a: st.markdown("<div class='card'><h3>1️⃣ Feature Extraction</h3><p class='meta'>Movie title, genres, decade and rating bucket are combined into text features.</p></div>", unsafe_allow_html=True)
with b: st.markdown("<div class='card'><h3>2️⃣ TF-IDF Vectorization</h3><p class='meta'>Text features are converted into numerical vectors for machine learning.</p></div>", unsafe_allow_html=True)
with c: st.markdown("<div class='card'><h3>3️⃣ Cosine Similarity</h3><p class='meta'>Movies with similar vectors are ranked and recommended to the user.</p></div>", unsafe_allow_html=True)
st.markdown("<div class='flow'>User selects movie → Feature extraction → TF-IDF vectors → Cosine similarity → Filter by mood/rating/year → Top recommendations ✅</div>", unsafe_allow_html=True)
