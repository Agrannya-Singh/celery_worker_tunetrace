# celery_worker.py

import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy.orm import Session
from celery import Celery
from dotenv import load_dotenv

import spotify_client
from models import SessionLocal, Song

# Load environment variables from .env file (for local development)
load_dotenv()

# Configure Celery to use the Redis URL from your environment variables
celery_app = Celery(
    "tasks",
    broker=os.getenv("REDIS_URL"),
    backend=os.getenv("REDIS_URL")
)

# Optional: Set a time limit for tasks to prevent them from running forever
celery_app.conf.task_time_limit = 300  # 5 minutes

@celery_app.task
def generate_recommendations_task(user_id: str, song_names: list[str]):
    """
    The main background task to fetch song data, calculate, and find recommendations.
    """
    db: Session = SessionLocal()
    print(f"INFO: [Task ID: {generate_recommendations_task.request.id}] Starting for user: {user_id}")

    liked_song_features = []
    
    # --- Step 1: Get features for all liked songs ---
    # Fetch from Spotify if a song is not already in our database
    for song_name in song_names:
        # Use .ilike() for case-insensitive search
        db_song = db.query(Song).filter(Song.name.ilike(f"%{song_name}%")).first()
        
        if not db_song:
            print(f"INFO: [Task ID: {generate_recommendations_task.request.id}] '{song_name}' not in DB. Searching Spotify...")
            spotify_song = spotify_client.search_for_song(song_name)
            
            if spotify_song:
                features = spotify_client.get_audio_features(spotify_song["spotify_id"])
                if features:
                    db_song = Song(
                        spotify_id=spotify_song["spotify_id"],
                        name=spotify_song["name"],
                        artist=spotify_song["artist"],
                        **features
                    )
                    db.add(db_song)
                    db.commit()
                    db.refresh(db_song)
                    print(f"INFO: [Task ID: {generate_recommendations_task.request.id}] Saved '{db_song.name}' to DB.")
        
        if db_song and db_song.danceability is not None:
            liked_song_features.append([
                db_song.danceability, db_song.energy, db_song.valence, db_song.tempo
            ])

    if not liked_song_features:
        print(f"ERROR: [Task ID: {generate_recommendations_task.request.id}] Could not find features for any liked songs.")
        db.close()
        return {"status": "FAILED", "reason": "No features found for the input songs."}

    # --- Step 2: Create the user's "taste profile" vector ---
    # We average the features of their liked songs
    taste_profile = np.mean(np.array(liked_song_features), axis=0).reshape(1, -1)
    
    # --- Step 3: Find candidate songs for recommendation ---
    # A simple approach: use all songs in our DB that the user hasn't explicitly liked
    liked_song_db_names = [s.lower() for s in song_names]
    candidates = db.query(Song).filter(Song.name.notin_(liked_song_db_names)).limit(200).all()
    
    if not candidates:
        print(f"WARN: [Task ID: {generate_recommendations_task.request.id}] No other songs in DB to use as candidates.")
        db.close()
        return {"status": "FAILED", "reason": "Not enough songs in the database to make a recommendation."}

    candidate_features = []
    valid_candidates = []
    for c in candidates:
        if all([c.danceability, c.energy, c.valence, c.tempo]):
            candidate_features.append([c.danceability, c.energy, c.valence, c.tempo])
            valid_candidates.append(c)

    # --- Step 4: Calculate similarity and find top matches ---
    # Use cosine similarity to find songs "closest" to the user's taste profile
    sim_scores = cosine_similarity(taste_profile, np.array(candidate_features))[0]
    
    # Get the indices of the top 5 most similar songs
    top_indices = np.argsort(sim_scores)[::-1][:5] 
    
    recommendations = []
    for i in top_indices:
        song = valid_candidates[i]
        score = sim_scores[i]
        recommendations.append({
            "name": song.name,
            "artist": song.artist,
            "score": float(score) # Ensure score is a standard float
        })
    
    print(f"SUCCESS: [Task ID: {generate_recommendations_task.request.id}] Found recommendations for {user_id}: {recommendations}")
    db.close()
    
    return {"status": "SUCCESS", "recommendations": recommendations}
