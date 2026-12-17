"""
song_database.py
----------------
Curated song recommendations mapped to each FER2013 emotion.
Returns a shuffled selection so the list feels fresh on every detection.
"""

import random

# ──────────────────────────────────────────────────────────────────────────────
# Song Database  (emotion → list of dicts with title, artist, genre, vibe)
# ──────────────────────────────────────────────────────────────────────────────
SONG_DB = {
    "happy": [
        {"title": "Happy",                   "artist": "Pharrell Williams",    "genre": "Pop",      "vibe": "Feel-good anthem"},
        {"title": "Uptown Funk",             "artist": "Mark Ronson ft. Bruno Mars", "genre": "Funk", "vibe": "Party starter"},
        {"title": "Can't Stop the Feeling", "artist": "Justin Timberlake",    "genre": "Pop",      "vibe": "Dance floor energy"},
        {"title": "Good as Hell",            "artist": "Lizzo",                "genre": "Pop/R&B",  "vibe": "Self-love anthem"},
        {"title": "Shake It Off",            "artist": "Taylor Swift",         "genre": "Pop",      "vibe": "Carefree joy"},
        {"title": "Dancing Queen",           "artist": "ABBA",                 "genre": "Disco",    "vibe": "Classic euphoria"},
        {"title": "On Top of the World",     "artist": "Imagine Dragons",      "genre": "Pop Rock", "vibe": "Triumphant"},
        {"title": "Blinding Lights",         "artist": "The Weeknd",           "genre": "Synth-pop","vibe": "High-energy drive"},
        {"title": "I Gotta Feeling",         "artist": "The Black Eyed Peas",  "genre": "Pop",      "vibe": "Night out banger"},
        {"title": "Walking on Sunshine",     "artist": "Katrina & The Waves",  "genre": "Pop Rock", "vibe": "Pure happiness"},
        {"title": "Levitating",              "artist": "Dua Lipa",             "genre": "Pop",      "vibe": "Floaty delight"},
        {"title": "Sunny",                   "artist": "Bobby Hebb",           "genre": "Soul",     "vibe": "Warm classic"},
    ],

    "sad": [
        {"title": "The Night We Met",        "artist": "Lord Huron",           "genre": "Indie Folk","vibe": "Melancholic longing"},
        {"title": "Fix You",                 "artist": "Coldplay",             "genre": "Rock",     "vibe": "Comforting sadness"},
        {"title": "Someone Like You",        "artist": "Adele",                "genre": "Soul/Pop", "vibe": "Heartbreak ballad"},
        {"title": "Skinny Love",             "artist": "Bon Iver",             "genre": "Indie Folk","vibe": "Raw emotion"},
        {"title": "Hurt",                    "artist": "Johnny Cash",          "genre": "Country",  "vibe": "Deep sorrow"},
        {"title": "Tears in Heaven",         "artist": "Eric Clapton",         "genre": "Soft Rock","vibe": "Grief & healing"},
        {"title": "When the Party's Over",   "artist": "Billie Eilish",        "genre": "Pop",      "vibe": "Quiet heartache"},
        {"title": "Let Her Go",              "artist": "Passenger",            "genre": "Folk Pop", "vibe": "Bittersweet loss"},
        {"title": "Everybody Hurts",         "artist": "R.E.M.",               "genre": "Rock",     "vibe": "Universal pain"},
        {"title": "Blue",                    "artist": "A Perfect Circle",     "genre": "Alt Rock", "vibe": "Introspective sorrow"},
        {"title": "Say Something",           "artist": "A Great Big World",    "genre": "Pop",      "vibe": "Quiet defeat"},
        {"title": "Liability",               "artist": "Lorde",                "genre": "Indie Pop","vibe": "Isolation & ache"},
    ],

    "angry": [
        {"title": "Break Stuff",             "artist": "Limp Bizkit",          "genre": "Nu-Metal", "vibe": "Rage release"},
        {"title": "Killing in the Name",     "artist": "Rage Against the Machine","genre":"Metal", "vibe": "Defiant fury"},
        {"title": "Given Up",                "artist": "Linkin Park",          "genre": "Rock",     "vibe": "Explosive frustration"},
        {"title": "Bodies",                  "artist": "Drowning Pool",        "genre": "Metal",    "vibe": "Intense anger"},
        {"title": "Bulls on Parade",         "artist": "Rage Against the Machine","genre":"Metal", "vibe": "Political fury"},
        {"title": "Numb",                    "artist": "Linkin Park",          "genre": "Rock",     "vibe": "Simmering resentment"},
        {"title": "Stinkfist",               "artist": "Tool",                 "genre": "Progressive Metal","vibe":"Dark intensity"},
        {"title": "Last Resort",             "artist": "Papa Roach",           "genre": "Nu-Metal", "vibe": "Desperate anger"},
        {"title": "Du Hast",                 "artist": "Rammstein",            "genre": "Industrial Metal","vibe":"Aggressive power"},
        {"title": "Chop Suey!",              "artist": "System of a Down",     "genre": "Metal",    "vibe": "Chaotic energy"},
        {"title": "Celebrity Skin",          "artist": "Hole",                 "genre": "Alt Rock", "vibe": "Seething cynicism"},
        {"title": "99 Problems",             "artist": "Jay-Z",                "genre": "Hip-Hop",  "vibe": "Street defiance"},
    ],

    "neutral": [
        {"title": "Waves",                   "artist": "Mr. Probz",            "genre": "Pop",      "vibe": "Calm background"},
        {"title": "Comptine d'un autre été", "artist": "Yann Tiersen",         "genre": "Classical","vibe": "Peaceful piano"},
        {"title": "Breathe (2 AM)",          "artist": "Anna Nalick",          "genre": "Indie Pop","vibe": "Reflective stillness"},
        {"title": "Lo-Fi Study Beat",        "artist": "Various Artists",      "genre": "Lo-Fi Hip-Hop","vibe":"Focus & calm"},
        {"title": "Experience",              "artist": "Ludovico Einaudi",     "genre": "Neo-Classical","vibe":"Serene focus"},
        {"title": "Holocene",                "artist": "Bon Iver",             "genre": "Indie Folk","vibe":"Contemplative drift"},
        {"title": "A Sky Full of Stars",     "artist": "Coldplay",             "genre": "Rock/EDM", "vibe": "Steady wonder"},
        {"title": "Mad World",               "artist": "Gary Jules",           "genre": "Indie",    "vibe": "Quiet introspection"},
        {"title": "Yellow",                  "artist": "Coldplay",             "genre": "Rock",     "vibe": "Soft & grounded"},
        {"title": "Bloom",                   "artist": "The Paper Kites",      "genre": "Indie Folk","vibe":"Gentle & still"},
        {"title": "Fade Into You",           "artist": "Mazzy Star",           "genre": "Dream Pop","vibe":"Dreamy neutrality"},
        {"title": "Coffee",                  "artist": "beabadoobee",          "genre": "Indie Pop","vibe":"Cozy drift"},
    ],

    "surprise": [
        {"title": "Bohemian Rhapsody",       "artist": "Queen",                "genre": "Rock",     "vibe": "Wild, unexpected"},
        {"title": "Wow.",                    "artist": "Post Malone",          "genre": "Rap",      "vibe": "Hyped surprise"},
        {"title": "Jump Around",             "artist": "House of Pain",        "genre": "Hip-Hop",  "vibe": "Explosive energy"},
        {"title": "Thunderstruck",           "artist": "AC/DC",                "genre": "Hard Rock","vibe": "Sudden rush"},
        {"title": "Pump It",                 "artist": "Black Eyed Peas",      "genre": "Pop",      "vibe": "Surge of energy"},
        {"title": "Smells Like Teen Spirit", "artist": "Nirvana",              "genre": "Grunge",   "vibe": "Sudden intensity"},
        {"title": "Holiday",                 "artist": "Green Day",            "genre": "Punk Rock","vibe":"Unexpected chaos"},
        {"title": "Mr. Brightside",          "artist": "The Killers",          "genre": "Indie Rock","vibe":"Electrifying tension"},
        {"title": "Take On Me",              "artist": "A-ha",                 "genre": "Synth-pop","vibe":"Exhilarating surprise"},
        {"title": "Levels",                  "artist": "Avicii",               "genre": "EDM",      "vibe": "Build-up & drop"},
        {"title": "Jump",                    "artist": "Van Halen",            "genre": "Rock",     "vibe": "Spontaneous rush"},
        {"title": "Gasolina",                "artist": "Daddy Yankee",         "genre": "Reggaeton","vibe":"Party shock"},
    ],

    "fear": [
        {"title": "Weightless",              "artist": "Marconi Union",        "genre": "Ambient",  "vibe": "Proven anxiety reducer"},
        {"title": "Clair de Lune",           "artist": "Claude Debussy",       "genre": "Classical","vibe": "Gentle, calming"},
        {"title": "Safe & Sound",            "artist": "Taylor Swift ft. Civil Wars","genre":"Folk Pop","vibe":"Soothing comfort"},
        {"title": "Watermark",               "artist": "Enya",                 "genre": "New Age",  "vibe": "Ethereal calm"},
        {"title": "Pure Shores",             "artist": "All Saints",           "genre": "Pop",      "vibe": "Peaceful escape"},
        {"title": "You Are the Best Thing",  "artist": "Ray LaMontagne",       "genre": "Folk",     "vibe": "Warm reassurance"},
        {"title": "Breathe",                 "artist": "Pink Floyd",           "genre": "Rock",     "vibe": "Slow, grounding"},
        {"title": "Only Time",               "artist": "Enya",                 "genre": "New Age",  "vibe": "Gently soothing"},
        {"title": "Gymnopedie No.1",         "artist": "Erik Satie",           "genre": "Classical","vibe": "Delicate serenity"},
        {"title": "River",                   "artist": "Leon Bridges",         "genre": "R&B/Soul", "vibe": "Slow, comforting"},
        {"title": "To Build a Home",         "artist": "The Cinematic Orchestra","genre":"Neo-Classical","vibe":"Tender safety"},
        {"title": "Holocene",                "artist": "Bon Iver",             "genre": "Indie Folk","vibe":"Calming vastness"},
    ],

    "disgust": [
        {"title": "Creep",                   "artist": "Radiohead",            "genre": "Alt Rock",  "vibe": "Dark self-reflection"},
        {"title": "Lithium",                 "artist": "Nirvana",              "genre": "Grunge",    "vibe": "Numb disillusionment"},
        {"title": "Welcome to the Machine",  "artist": "Pink Floyd",           "genre": "Prog Rock", "vibe": "Cynical alienation"},
        {"title": "Fake Plastic Trees",      "artist": "Radiohead",            "genre": "Alt Rock",  "vibe": "Quiet disgust"},
        {"title": "Black",                   "artist": "Pearl Jam",            "genre": "Grunge",    "vibe": "Raw disenchantment"},
        {"title": "Bullet with Butterfly Wings","artist":"Smashing Pumpkins",  "genre": "Alt Rock",  "vibe": "Frustrated cynicism"},
        {"title": "Losing My Religion",      "artist": "R.E.M.",               "genre": "Alt Rock",  "vibe": "Betrayal & disbelief"},
        {"title": "Down in a Hole",          "artist": "Alice in Chains",      "genre": "Grunge",    "vibe": "Dark heaviness"},
        {"title": "Crawling",                "artist": "Linkin Park",          "genre": "Nu-Metal",  "vibe": "Inner revulsion"},
        {"title": "Basket Case",             "artist": "Green Day",            "genre": "Punk Rock", "vibe": "Anxious disgust"},
        {"title": "1979",                    "artist": "Smashing Pumpkins",    "genre": "Alt Rock",  "vibe": "Disillusioned drifting"},
        {"title": "Everything in Its Right Place","artist":"Radiohead",        "genre": "Electronic","vibe":"Unsettling calm"},
    ],
}

# Emoji mapping for display
EMOTION_EMOJI = {
    "happy":    "😊",
    "sad":      "😢",
    "angry":    "😠",
    "neutral":  "😐",
    "surprise": "😲",
    "fear":     "😨",
    "disgust":  "🤢",
}

# Color mapping for UI (hex)
EMOTION_COLOR = {
    "happy":    "#FFD700",   # Gold
    "sad":      "#4A90D9",   # Steel Blue
    "angry":    "#E74C3C",   # Red
    "neutral":  "#95A5A6",   # Silver
    "surprise": "#F39C12",   # Orange
    "fear":     "#9B59B6",   # Purple
    "disgust":  "#27AE60",   # Green
}

# Background gradient colors (start, end)
EMOTION_GRADIENT = {
    "happy":    ("#1a1a2e", "#2d1b00"),
    "sad":      ("#1a1a2e", "#001a3d"),
    "angry":    ("#1a1a2e", "#3d0000"),
    "neutral":  ("#1a1a2e", "#1a1a2e"),
    "surprise": ("#1a1a2e", "#2d1500"),
    "fear":     ("#1a1a2e", "#1a0033"),
    "disgust":  ("#1a1a2e", "#001a0d"),
}


def get_recommendations(emotion: str, count: int = 5) -> list[dict]:
    """
    Return `count` shuffled song recommendations for the given emotion.

    Parameters
    ----------
    emotion : str
        One of the 7 FER2013 emotion labels (lowercase).
    count : int
        Number of songs to return (default 5).

    Returns
    -------
    list[dict]
        Each dict has keys: title, artist, genre, vibe.
    """
    emotion = emotion.lower().strip()
    songs = SONG_DB.get(emotion, SONG_DB["neutral"])
    shuffled = random.sample(songs, min(count, len(songs)))
    return shuffled


def get_all_emotions() -> list[str]:
    """Return the list of supported emotion labels."""
    return list(SONG_DB.keys())
