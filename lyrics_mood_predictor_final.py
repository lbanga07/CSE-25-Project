import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss


FILENAME = "/Users/Josh/Desktop/aiproject/songs_dataset.csv"


def clean_artist_name(artist):
    artist = artist.lower().strip()

    if artist.startswith("the "):
        artist = artist[4:]

    artist_corrections = {
        "the weeknd": "weeknd",
        "weeknd": "weeknd",
        "the weekend": "weeknd",
        "weekend": "weeknd",
        "future": "future",
        "sza": "sza",
        "kanye": "kanye west",
        "kanye west": "kanye west",
        "ye": "kanye west",
        "dua": "dua lipa",
        "dua lipa": "dua lipa",
        "billie": "billie eilish",
        "billie eilish": "billie eilish",
        "travis": "travis scott",
        "travis scott": "travis scott",
        "carti": "playboi carti",
        "playboi carti": "playboi carti",
        "brent": "brent faiyaz",
        "brent faiyaz": "brent faiyaz",
        "bryson": "bryson tiller",
        "bryson tiller": "bryson tiller",
        "daniel caesar": "daniel caesar"
    }

    return artist_corrections.get(artist, artist)


def clean_genre(genre):
    genre = genre.lower().strip()

    genre_corrections = {
        "rnb": "r&b",
        "r and b": "r&b",
        "r&b": "r&b",
        "rap": "rap",
        "hip hop": "rap",
        "hip-hop": "rap",
        "pop": "pop",
        "house": "house",
        "edm": "house",
        "dance": "house"
    }

    return genre_corrections.get(genre, genre)


def convert_bpm_to_speed(user_input):
    user_input = user_input.lower().strip()

    if user_input in ["slow", "medium", "fast"]:
        return user_input

    bpm = float(user_input)

    if bpm < 90:
        return "slow"
    elif bpm <= 125:
        return "medium"
    else:
        return "fast"


def load_dataset(filename):
    dataset = pd.read_csv(filename)

    dataset["artist"] = dataset["artist"].apply(clean_artist_name)
    dataset["genre"] = dataset["genre"].apply(clean_genre)
    dataset["speed"] = dataset["speed"].str.lower().str.strip()

    return dataset


def train_one_model(dataset, target_column):
    X = dataset[["lyrics", "artist", "genre", "speed"]]
    y = dataset[target_column]

    preprocessor = ColumnTransformer(
        transformers=[
            ("lyrics_text", TfidfVectorizer(), "lyrics"),
            ("artist_category", OneHotEncoder(handle_unknown="ignore"), ["artist"]),
            ("genre_category", OneHotEncoder(handle_unknown="ignore"), ["genre"]),
            ("speed_category", OneHotEncoder(handle_unknown="ignore"), ["speed"])
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000))
        ]
    )

    model.fit(X, y)

    y_pred = model.predict(X)
    accuracy = accuracy_score(y, y_pred)

    y_prob = model.predict_proba(X)
    loss = log_loss(y, y_prob, labels=model.classes_)

    return model, accuracy, loss


def train_all_models(dataset):
    mood_model, mood_acc, mood_loss = train_one_model(dataset, "mood")
    energy_model, energy_acc, energy_loss = train_one_model(dataset, "energy_level")
    playlist_model, playlist_acc, playlist_loss = train_one_model(dataset, "playlist")

    print("\nModel training complete.")

    print("\nMood model:")
    print("Accuracy:", mood_acc)
    print("Cross entropy loss:", mood_loss)

    print("\nEnergy model:")
    print("Accuracy:", energy_acc)
    print("Cross entropy loss:", energy_loss)

    print("\nPlaylist model:")
    print("Accuracy:", playlist_acc)
    print("Cross entropy loss:", playlist_loss)

    return mood_model, energy_model, playlist_model


def predict_song(mood_model, energy_model, playlist_model, lyrics, artist, genre, speed):
    new_song = pd.DataFrame([{
        "lyrics": lyrics,
        "artist": clean_artist_name(artist),
        "genre": clean_genre(genre),
        "speed": speed
    }])

    predicted_mood = mood_model.predict(new_song)[0]
    predicted_energy = energy_model.predict(new_song)[0]
    predicted_playlist = playlist_model.predict(new_song)[0]

    return predicted_mood, predicted_energy, predicted_playlist


def add_feedback_to_dataset(filename, dataset, lyrics, artist, genre, speed,
                            correct_mood, correct_energy, correct_playlist):

    new_row = {
        "lyrics": lyrics,
        "artist": clean_artist_name(artist),
        "genre": clean_genre(genre),
        "speed": speed,
        "mood": correct_mood.lower().strip(),
        "energy_level": correct_energy.lower().strip(),
        "playlist": correct_playlist.lower().strip()
    }

    dataset = pd.concat([dataset, pd.DataFrame([new_row])], ignore_index=True)
    dataset.to_csv(filename, index=False)

    return dataset


dataset = load_dataset(FILENAME)

mood_model, energy_model, playlist_model = train_all_models(dataset)

reward_score = 0

while True:
    print("\nEnter song info, or type quit for lyrics to stop.")

    lyrics = input("Lyrics: ")

    if lyrics.lower() == "quit":
        break

    artist = input("Artist: ")
    genre = input("Genre: ")
    speed_input = input("Speed or BPM. Type slow, medium, fast, or exact BPM: ")

    speed = convert_bpm_to_speed(speed_input)

    predicted_mood, predicted_energy, predicted_playlist = predict_song(
        mood_model,
        energy_model,
        playlist_model,
        lyrics,
        artist,
        genre,
        speed
    )

    print("\nPrediction:")
    print("Mood:", predicted_mood)
    print("Energy level:", predicted_energy)
    print("Playlist/occasion:", predicted_playlist)

    feedback = input("\nWas this correct? yes/no: ")

    if feedback.lower() == "yes":
        reward_score += 1
        print("Reward given.")
        print("Current reward score:", reward_score)

    elif feedback.lower() == "no":
        reward_score -= 1
        print("Penalty given.")
        print("Current reward score:", reward_score)

        correct_mood = input("Correct mood: ")
        correct_energy = input("Correct energy level: ")
        correct_playlist = input("Correct playlist/occasion: ")

        dataset = add_feedback_to_dataset(
            FILENAME,
            dataset,
            lyrics,
            artist,
            genre,
            speed,
            correct_mood,
            correct_energy,
            correct_playlist
        )

        print("\nNew example added to dataset.")

        mood_model, energy_model, playlist_model = train_all_models(dataset)

        print("Models retrained with feedback.")

    else:
        print("Please type yes or no.")
