import os
import glob
import librosa
import torch
import warnings
import logging
from transformers import pipeline
from transformers.utils import logging as hf_logging
from jiwer import wer

# ==========================================
# STEP 9: Оптимізація логів
# Вимикаємо всі зайві попередження, щоб консоль була чистою
# ==========================================
warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()  # Приховує warning'и від transformers
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_ID = "openai/whisper-small"

# Правильні тексти (Ground Truth) відповідно до документації CaFE:
# Формат файлу: AA-E-I-S.wav, де S - номер речення (від 1 до 6)
REFERENCE_TEXTS = {
    "1": "Un cheval fou dans mon jardin",
    "2": "Deux ânes aigris au pelage brun",
    "3": "Trois cygnes aveugles au bord du lac",
    "4": "Quatre vieilles truies éléphantesques",
    "5": "Cinq pumas fiers et passionnés",
    "6": "Six ours aimants domestiqués"
}

def clean_text(text):
    # Приводимо до нижнього регістру та видаляємо крапки, щоб порівняння було чесним
    return text.lower().replace(".", "").replace(",", "").strip()

def main():
    print("="*50)
    print("Starting WER Evaluation (Word Error Rate)")
    print("="*50)
    
    device = 0 if torch.cuda.is_available() else -1
    asr = pipeline(
        task="automatic-speech-recognition",
        model=MODEL_ID,
        device=device,
        dtype=torch.float32 if torch.cuda.is_available() else torch.float16,
    )
    
    # Щоб не чекати вічність, протестуємо лише на файлах одного актора (Actor 01) в нейтральному стані
    test_files = glob.glob(os.path.join(SCRIPT_DIR, "data", "Neutre", "01-N-1-*.wav"))
    test_files.sort()
    
    if not test_files:
        print("Error: No test files found!")
        return

    predictions = []
    references = []

    print(f"Evaluating {len(test_files)} files...\n")

    for file_path in test_files:
        basename = os.path.basename(file_path)
        sentence_id = basename.split('-')[3].split('.')[0] # Отримуємо останню цифру перед .wav
        
        reference = REFERENCE_TEXTS.get(sentence_id, "")
        
        audio_array, sr = librosa.load(file_path, sr=16000)
        result = asr(
            {"array": audio_array, "sampling_rate": sr},
            chunk_length_s=30,
            stride_length_s=5,
            generate_kwargs={"language": "french", "task": "transcribe"},
        )
        
        prediction = result["text"]
        
        # Очищуємо тексти для коректного обрахунку метрики
        ref_clean = clean_text(reference)
        pred_clean = clean_text(prediction)
        
        references.append(ref_clean)
        predictions.append(pred_clean)
        
        print(f"File: {basename}")
        print(f"REF:  {ref_clean}")
        print(f"PRED: {pred_clean}")
        print("-" * 30)

    # Обчислення WER
    error_rate = wer(references, predictions)
    print("="*50)
    print(f"Overall Word Error Rate (WER): {error_rate:.2%} ({error_rate:.4f})")
    print("="*50)

if __name__ == "__main__":
    main()
