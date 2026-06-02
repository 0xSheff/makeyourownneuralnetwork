import re
import pandas as pd
import numpy as np
import torch
from transformers import BertTokenizer, BertForSequenceClassification, pipeline

EMOTION_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval", "disgust",
    "embarrassment", "excitement", "fear", "gratitude", "grief", "joy", "love",
    "nervousness", "optimism", "pride", "realization", "relief", "remorse",
    "sadness", "surprise", "neutral"
]

# ── load & clean IMDB ──────────────────────────────────────────────────────────
df = pd.read_csv("emotion_classification/imdb_dataset/IMDB Dataset.csv")
df["review"] = df["review"].apply(lambda x: re.sub(r"<.*?>", " ", x).strip())

print(f"IMDB dataset: {len(df)} reviews")
print(f"Sentiment distribution:\n{df['sentiment'].value_counts()}\n")
print("Sample review (first 200 chars):")
print(df['review'].iloc[0][:200])

# ── load model ─────────────────────────────────────────────────────────────────
device = 0 if torch.cuda.is_available() else -1
print(f"\nUsing: {'GPU' if device == 0 else 'CPU'}")

tokenizer = BertTokenizer.from_pretrained("logasanjeev/bert-emotion-classifier")
model = BertForSequenceClassification.from_pretrained("logasanjeev/bert-emotion-classifier")

classifier = pipeline(
    "text-classification",
    model=model,
    tokenizer=tokenizer,
    device=device,
    top_k=None,
    batch_size=64
)

# ── run inference ──────────────────────────────────────────────────────────────
print(f"\nRunning inference on {len(df)} reviews (truncated to 128 tokens)...")
texts = df["review"].tolist()
raw_results = classifier(texts, truncation=True, max_length=128)

# convert to score matrix
label_to_idx = {label: i for i, label in enumerate(EMOTION_LABELS)}
scores = np.zeros((len(texts), 28))
for i, result in enumerate(raw_results):
    for item in result:
        scores[i, label_to_idx[item["label"]]] = item["score"]

# top predicted emotion per review (for quick inspection)
top_emotions = [EMOTION_LABELS[np.argmax(scores[i])] for i in range(len(texts))]

# ── save results ───────────────────────────────────────────────────────────────
scores_df = pd.DataFrame(scores, columns=EMOTION_LABELS)
scores_df.insert(0, "sentiment", df["sentiment"].values)
scores_df.insert(1, "top_emotion", top_emotions)
scores_df.to_csv("emotion_classification/imdb_scores.csv", index=False)
print("\nSaved scores to emotion_classification/imdb_scores.csv")

# ── quick summary ──────────────────────────────────────────────────────────────
print("\nTop predicted emotions across all IMDB reviews:")
emotion_counts = pd.Series(top_emotions).value_counts()
print(emotion_counts.head(10))

print("\nTop emotions by sentiment:")
scores_df_grouped = scores_df.groupby("sentiment")[EMOTION_LABELS].mean()
for sentiment in ["positive", "negative"]:
    top3 = scores_df_grouped.loc[sentiment].nlargest(3)
    print(f"  {sentiment}: {', '.join(f'{e}({v:.3f})' for e, v in top3.items())}")
