import os
import glob
import time
import librosa
import torch
import warnings
from transformers import pipeline
from transformers.utils import logging as hf_logging
from jiwer import wer

warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

REFERENCE_TEXTS = {
    "1": "Un cheval fou dans mon jardin",
    "2": "Deux ânes aigris au pelage brun",
    "3": "Trois cygnes aveugles au bord du lac",
    "4": "Quatre vieilles truies éléphantesques",
    "5": "Cinq pumas fiers et passionnés",
    "6": "Six ours aimants domestiqués"
}

def clean_text(text):
    return text.lower().replace(".", "").replace(",", "").strip()

def evaluate_model(model_id, test_files, device):
    print(f"--- Loading {model_id} ---")
    asr = pipeline(
        task="automatic-speech-recognition",
        model=model_id,
        device=device,
        dtype=torch.float32 if torch.cuda.is_available() else torch.float16,
    )
    
    predictions = []
    references = []
    
    start_time = time.time()
    
    for file_path in test_files:
        basename = os.path.basename(file_path)
        sentence_id = basename.split('-')[3].split('.')[0]
        reference = REFERENCE_TEXTS.get(sentence_id, "")
        
        audio_array, sr = librosa.load(file_path, sr=16000)
        
        result = asr(
            {"array": audio_array, "sampling_rate": sr},
            chunk_length_s=30,
            stride_length_s=5,
            generate_kwargs={"language": "french", "task": "transcribe"},
        )
        
        ref_clean = clean_text(reference)
        pred_clean = clean_text(result["text"])
        
        references.append(ref_clean)
        predictions.append(pred_clean)
        
    end_time = time.time()
    
    total_time = end_time - start_time
    error_rate = wer(references, predictions)
    
    if torch.cuda.is_available():
        del asr
        torch.cuda.empty_cache()
        
    return error_rate, total_time

def main():
    print("="*50)
    print("Starting ASR Model Comparison...")
    print("="*50)
    device = 0 if torch.cuda.is_available() else -1
    
    test_files = glob.glob(os.path.join(SCRIPT_DIR, "data", "Neutre", "01-N-1-*.wav"))
    test_files.sort()
    
    models_to_test = [
        {"id": "openai/whisper-tiny", "params": "~39M"},
        {"id": "openai/whisper-small", "params": "~244M"}
    ]
    
    results = []
    
    for model_info in models_to_test:
        error_rate, duration = evaluate_model(model_info["id"], test_files, device)
        results.append({
            "Model": model_info["id"],
            "Parameters": model_info["params"],
            "WER": error_rate,
            "Inference Time (s)": duration
        })
        
    print("\n" + "="*50)
    print("COMPARISON RESULTS:")
    print("="*50)
    for r in results:
        print(f"Model:      {r['Model']} ({r['Parameters']} parameters)")
        print(f"WER:        {r['WER']:.2%}")
        print(f"Time taken: {r['Inference Time (s)']:.2f} seconds")
        print("-" * 30)

if __name__ == "__main__":
    main()
