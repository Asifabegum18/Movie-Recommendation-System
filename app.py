import streamlit as st
import pandas as pd
import ast

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Netflix AI",
    page_icon="🎬",
    layout="wide"
)

# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_data():

    movies = pd.read_csv(
        "tmdb_5000_movies.csv"
    )

    credits = pd.read_csv(
        "tmdb_5000_credits.csv"
    )

    movies = movies.merge(
        credits,
        on="title"
    )

    movies = movies[[
        'movie_id',
        'title',
        'overview',
        'genres',
        'keywords',
        'cast',
        'crew'
    ]]

    movies.dropna(inplace=True)

    return movies

movies = load_data()

# =========================================================
# CONVERT FUNCTIONS
# =========================================================

def convert(text):

    L = []

    for i in ast.literal_eval(text):
        L.append(i['name'])

    return L

def convert_cast(text):

    L = []

    counter = 0

    for i in ast.literal_eval(text):

        if counter != 3:

            L.append(i['name'])

            counter += 1

        else:
            break

    return L

def fetch_director(text):

    L = []

    for i in ast.literal_eval(text):

        if i['job'] == 'Director':

            L.append(i['name'])

    return L

# =========================================================
# FEATURE ENGINEERING
# =========================================================

movies['genres'] = movies['genres'].apply(
    convert
)

movies['keywords'] = movies['keywords'].apply(
    convert
)

movies['cast'] = movies['cast'].apply(
    convert_cast
)

movies['crew'] = movies['crew'].apply(
    fetch_director
)

movies['overview'] = movies['overview'].apply(
    lambda x: x.split()
)

movies['genres'] = movies['genres'].apply(
    lambda x:[i.replace(" ","") for i in x]
)

movies['keywords'] = movies['keywords'].apply(
    lambda x:[i.replace(" ","") for i in x]
)

movies['cast'] = movies['cast'].apply(
    lambda x:[i.replace(" ","") for i in x]
)

movies['crew'] = movies['crew'].apply(
    lambda x:[i.replace(" ","") for i in x]
)

movies['tags'] = (
    movies['overview']
    + movies['genres']
    + movies['keywords']
    + movies['cast']
    + movies['crew']
)

new_df = movies[[
    'movie_id',
    'title',
    'tags'
]]

new_df['tags'] = new_df['tags'].apply(
    lambda x: " ".join(x)
)

# =========================================================
# ML MODEL
# =========================================================

cv = CountVectorizer(
    max_features=5000,
    stop_words='english'
)

vectors = cv.fit_transform(
    new_df['tags']
).toarray()

similarity = cosine_similarity(vectors)

# =========================================================
# POSTERS
# =========================================================

# =========================================================
# RECOMMEND FUNCTION
# =========================================================

def recommend(movie):

    movie_index = new_df[
        new_df['title'] == movie
    ].index[0]

    distances = similarity[movie_index]

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x:x[1]
    )[1:9]

    recommended_movies = []

    for i in movie_list:

        recommended_movies.append(
            new_df.iloc[i[0]]
        )

    return recommended_movies

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

.stApp {
    background-color: #111111;
    color: white;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header {
    visibility: hidden;
}

/* LOGO */

.logo {
    color: #E50914;
    font-size: 55px;
    font-weight: bold;
    letter-spacing: 2px;
}

/* HERO */

.hero {
    background-image:
    linear-gradient(
        to right,
        rgba(0,0,0,1),
        rgba(0,0,0,0.3)
    ),
    url("https://images.unsplash.com/photo-1489599849927-2ee91cede3ba?q=80&w=1600");

    background-size: cover;
    background-position: center;

    padding: 150px 70px;

    border-radius: 20px;

    margin-top: 20px;
    margin-bottom: 40px;
}

.hero-title {
    font-size: 75px;
    font-weight: 900;
    width: 50%;
}

.hero-subtitle {
    font-size: 22px;
    width: 50%;
    color: #d1d1d1;
}

.section-title {
    font-size: 32px;
    font-weight: bold;
    margin-top: 30px;
    margin-bottom: 20px;
}

.movie-title {
    font-size: 17px;
    font-weight: bold;
    margin-top: 8px;
}

/* IMAGE */

img {
    border-radius: 12px;
    transition: 0.3s;
}

img:hover {
    transform: scale(1.05);
    box-shadow: 0px 0px 20px rgba(229,9,20,0.7);
}

/* BUTTON */

.stButton > button {
    background-color: #E50914;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: bold;
    width: 100%;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="logo">NETFLIX</div>',
    unsafe_allow_html=True
)

# =========================================================
# HERO SECTION
# =========================================================

st.markdown("""
<div class="hero">

<div class="hero-title">
Unlimited movies,<br>
TV shows and AI recommendations.
</div>

<div class="hero-subtitle">
Watch trending thrillers, sci-fi,
anime, romance and action films
powered by Artificial Intelligence.
</div>

</div>
""", unsafe_allow_html=True)

# =========================================================
# SEARCH
# =========================================================

movie_list = new_df['title'].values

selected_movie = st.selectbox(
    "🎥 Select Movie",
    movie_list
)

# =========================================================
# RECOMMEND
# =========================================================

if st.button("🚀 Recommend Movies"):

    recommendations = recommend(
        selected_movie
    )

    st.markdown(
        '<div class="section-title">🔥 Recommended For You</div>',
        unsafe_allow_html=True
    )

    cols = st.columns(4)

    for idx, movie in enumerate(
        recommendations
    ):

        with cols[idx % 4]:
            st.markdown(f"""
<div style="
background-color:#1e1e1e;
padding:20px;
border-radius:12px;
margin-bottom:15px;
height:180px;
">

<h3 style="color:white;">
🎬 {movie["title"]}
</h3>

<p style="color:#bbbbbb;">
AI Recommended Movie
</p>

</div>
""", unsafe_allow_html=True)
            st.markdown(
                f'<div class="movie-title">{movie["title"]}</div>',
                unsafe_allow_html=True
            )