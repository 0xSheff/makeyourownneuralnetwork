import pandas as pd
import numpy as np
import torch
from transformers import BertTokenizer, BertForSequenceClassification, pipeline
from sklearn.metrics import f1_score, precision_score, recall_score, hamming_loss

# ── labels & thresholds from model card ───────────────────────────────────────
EMOTION_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval", "disgust",
    "embarrassment", "excitement", "fear", "gratitude", "grief", "joy", "love",
    "nervousness", "optimism", "pride", "realization", "relief", "remorse",
    "sadness", "surprise", "neutral"
]
THRESHOLDS = [
    0.45, 0.45, 0.45, 0.35, 0.35, 0.45, 0.45, 0.40, 0.40, 0.35, 0.35, 0.55,
    0.50, 0.40, 0.30, 0.55, 0.30, 0.45, 0.50, 0.40, 0.40, 0.40, 0.45, 0.30,
    0.35, 0.45, 0.35, 0.40
]

# ── load test split ────────────────────────────────────────────────────────────
df = pd.read_csv(
    "emotion_classification/goEmotions/data/test.tsv",
    sep="\t", header=None, names=["text", "labels", "id"]
)

# convert label indices to binary matrix (multi-label)
def parse_labels(label_str):
    vec = np.zeros(28, dtype=int)
    for idx in str(label_str).split(","):
        vec[int(idx)] = 1
    return vec

y_true = np.array([parse_labels(l) for l in df["labels"]])
print(f"Test set size: {len(df)} examples")
print(f"Ground truth shape: {y_true.shape}")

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
print("\nRunning inference on test set...")
texts = df["text"].tolist()
raw_results = classifier(texts, truncation=True, max_length=128)

# convert pipeline output to score matrix
label_to_idx = {label: i for i, label in enumerate(EMOTION_LABELS)}
scores = np.zeros((len(texts), 28))
for i, result in enumerate(raw_results):
    for item in result:
        j = label_to_idx[item["label"]]
        scores[i, j] = item["score"]

# apply per-class thresholds
y_pred = (scores >= np.array(THRESHOLDS)).astype(int)

# ── compute metrics ────────────────────────────────────────────────────────────
micro_f1  = f1_score(y_true, y_pred, average="micro", zero_division=0)
macro_f1  = f1_score(y_true, y_pred, average="macro", zero_division=0)
precision = precision_score(y_true, y_pred, average="micro", zero_division=0)
recall    = recall_score(y_true, y_pred, average="micro", zero_division=0)
h_loss    = hamming_loss(y_true, y_pred)
avg_pos   = y_pred.sum(axis=1).mean()

print("\n── Results ───────────────────────────────────")
print(f"{'Metric':<30} {'Ours':>8} {'Card':>8}")
print("-" * 48)
print(f"{'Micro F1':<30} {micro_f1:>8.4f} {'0.6006':>8}")
print(f"{'Macro F1':<30} {macro_f1:>8.4f} {'0.5390':>8}")
print(f"{'Precision (micro)':<30} {precision:>8.4f} {'0.5371':>8}")
print(f"{'Recall (micro)':<30} {recall:>8.4f} {'0.6812':>8}")
print(f"{'Hamming Loss':<30} {h_loss:>8.4f} {'0.0377':>8}")
print(f"{'Avg Positive Predictions':<30} {avg_pos:>8.4f} {'1.4789':>8}")
