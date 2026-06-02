import time
import pandas as pd
import numpy as np

# ── decorator ──────────────────────────────────────────────────────────────────
def timeit(func):
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        print(f"{func.__name__}: {elapsed:.3f}s")
        return result
    return wrapper

# ── mapping logic (same as step 5) ────────────────────────────────────────────
POSITIVE = {
    "admiration", "amusement", "approval", "caring", "curiosity", "desire",
    "excitement", "gratitude", "joy", "love", "optimism", "pride",
    "relief", "realization", "surprise"
}
NEGATIVE = {
    "anger", "annoyance", "confusion", "disappointment", "disapproval",
    "disgust", "embarrassment", "fear", "grief", "nervousness", "remorse",
    "sadness", "neutral"
}

def map_row(row, emotion_cols):
    pos = sum(row[e] for e in emotion_cols if e in POSITIVE)
    neg = sum(row[e] for e in emotion_cols if e in NEGATIVE)
    return "positive" if pos > neg else "negative"

# ── load data ──────────────────────────────────────────────────────────────────
df = pd.read_csv("emotion_classification/imdb_mapped.csv")
emotion_cols = [c for c in df.columns if c not in ("sentiment", "top_emotion", "mapped_sentiment")]
print(f"Dataset: {len(df)} rows, {len(emotion_cols)} emotion columns\n")

# ── approach 1: Python loop ────────────────────────────────────────────────────
@timeit
def run_loop(df, emotion_cols):
    results = []
    for _, row in df.iterrows():
        results.append(map_row(row, emotion_cols))
    return results

# ── approach 2: .apply() ───────────────────────────────────────────────────────
@timeit
def run_apply(df, emotion_cols):
    return df.apply(lambda row: map_row(row, emotion_cols), axis=1).tolist()

# ── approach 3: vectorized numpy ──────────────────────────────────────────────
@timeit
def run_vectorized(df, emotion_cols):
    pos_cols = [e for e in emotion_cols if e in POSITIVE]
    neg_cols = [e for e in emotion_cols if e in NEGATIVE]
    pos_scores = df[pos_cols].to_numpy().sum(axis=1)
    neg_scores = df[neg_cols].to_numpy().sum(axis=1)
    return np.where(pos_scores > neg_scores, "positive", "negative").tolist()

# ── run & compare ──────────────────────────────────────────────────────────────
print("Running all approaches on full 50k dataset...\n")
loop_result       = run_loop(df, emotion_cols)
apply_result      = run_apply(df, emotion_cols)
vectorized_result = run_vectorized(df, emotion_cols)
