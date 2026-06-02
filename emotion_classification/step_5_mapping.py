import pandas as pd
import numpy as np

POSITIVE = {
    "admiration", "amusement", "approval", "caring", "curiosity", "desire",
    "excitement", "gratitude", "joy", "love", "optimism", "pride",
    "relief", "realization", "surprise"
}
NEGATIVE = {
    "anger", "annoyance", "confusion", "disappointment", "disapproval",
    "disgust", "embarrassment", "fear", "grief", "nervousness", "remorse", "sadness", "neutral"
}
# "neutral" is excluded from both groups

def map_to_sentiment(row, emotion_labels):
    pos_score = sum(row[e] for e in emotion_labels if e in POSITIVE)
    neg_score = sum(row[e] for e in emotion_labels if e in NEGATIVE)
    return "positive" if pos_score > neg_score else "negative"

# ── load saved scores ──────────────────────────────────────────────────────────
df = pd.read_csv("emotion_classification/imdb_scores.csv")

emotion_cols = [c for c in df.columns if c not in ("sentiment", "top_emotion")]

# ── apply mapping ──────────────────────────────────────────────────────────────
df["mapped_sentiment"] = df.apply(lambda row: map_to_sentiment(row, emotion_cols), axis=1)

# ── evaluate against ground truth ─────────────────────────────────────────────
correct = (df["mapped_sentiment"] == df["sentiment"]).sum()
accuracy = correct / len(df)

print(f"Total reviews:  {len(df)}")
print(f"Correct:        {correct}")
print(f"Accuracy:       {accuracy:.4f} ({accuracy*100:.2f}%)\n")

print("Predicted distribution:")
print(df["mapped_sentiment"].value_counts())

print("\nGround truth distribution:")
print(df["sentiment"].value_counts())

print("\nBreakdown by ground truth:")
for true_label in ["positive", "negative"]:
    subset = df[df["sentiment"] == true_label]
    correct_in_subset = (subset["mapped_sentiment"] == true_label).sum()
    print(f"  {true_label}: {correct_in_subset}/{len(subset)} correct ({correct_in_subset/len(subset)*100:.1f}%)")

# ── save for step 6 ────────────────────────────────────────────────────────────
df.to_csv("emotion_classification/imdb_mapped.csv", index=False)
print("\nSaved to emotion_classification/imdb_mapped.csv")
