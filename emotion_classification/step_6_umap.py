import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from umap import UMAP

# ── load data ──────────────────────────────────────────────────────────────────
df = pd.read_csv("emotion_classification/imdb_mapped.csv")

EMOTION_COLS = [c for c in df.columns if c not in ("sentiment", "top_emotion", "mapped_sentiment")]

# balanced sample: 2500 positive + 2500 negative (ground truth)
pos = df[df["sentiment"] == "positive"].sample(2500, random_state=42)
neg = df[df["sentiment"] == "negative"].sample(2500, random_state=42)
sample = pd.concat([pos, neg]).reset_index(drop=True)

X = sample[EMOTION_COLS].values  # 5000 x 28 emotion scores

print(f"Running UMAP on {len(sample)} reviews (28-dim emotion space → 2D)...")
reducer = UMAP(n_components=2, random_state=42, n_neighbors=30, min_dist=0.1)
X_2d = reducer.fit_transform(X)
print("Done.\n")

# ── plot ───────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle("UMAP of BERT Emotion Scores (28D → 2D)\nIMDB Movie Reviews — 5,000 sample", fontsize=13)

COLORS = {"positive": "#2196F3", "negative": "#F44336"}

for ax, label_col, title in [
    (axes[0], "mapped_sentiment", "Our mapping (28→2 emotions)"),
    (axes[1], "sentiment",        "IMDB ground truth"),
]:
    for sentiment, color in COLORS.items():
        mask = sample[label_col] == sentiment
        ax.scatter(
            X_2d[mask, 0], X_2d[mask, 1],
            c=color, s=4, alpha=0.4, label=sentiment
        )
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    legend = [mpatches.Patch(color=COLORS[s], label=s) for s in COLORS]
    ax.legend(handles=legend, markerscale=2)

plt.tight_layout()
plt.savefig("emotion_classification/umap_comparison.png", dpi=150, bbox_inches="tight")
print("Saved to emotion_classification/umap_comparison.png")
plt.show()
