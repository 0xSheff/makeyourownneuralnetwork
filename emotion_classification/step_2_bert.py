from transformers import pipeline, BertTokenizer, BertForSequenceClassification
import torch

device = 0 if torch.cuda.is_available() else -1  # 0 = first GPU, -1 = CPU

tokenizer = BertTokenizer.from_pretrained("logasanjeev/bert-emotion-classifier")
model = BertForSequenceClassification.from_pretrained("logasanjeev/bert-emotion-classifier")

classifier = pipeline(
    "text-classification",
    model=model,
    tokenizer=tokenizer,
    device=device,
    top_k=None  # return scores for all classes, not just the top one
)

# Quick test
samples = [
    "I am so happy today!",
    "This makes me really angry.",
    "I don't feel anything about this."
]

results = classifier(samples)
for text, result in zip(samples, results):
    print(f"\nText: {text}")
    top3 = sorted(result, key=lambda x: x['score'], reverse=True)[:3]
    for r in top3:
        print(f"  {r['label']}: {r['score']:.3f}")
