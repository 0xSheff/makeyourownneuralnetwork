import os
import torch
import warnings
from transformers import pipeline

# Step 9 part: Mute specific warnings to make logs cleaner
warnings.filterwarnings("ignore", category=UserWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_ID = "openai/whisper-small"

def main():
    print("Loading ASR model... (this may take a minute if downloading for the first time)")
    
    device = 0 if torch.cuda.is_available() else -1
    
    # Initialize the ASR pipeline
    asr = pipeline(
        task="automatic-speech-recognition",
        model=MODEL_ID,
        device=device,
        dtype=torch.float32 if torch.cuda.is_available() else torch.float16,
    )
    
    # Select one test file (Sentence 1: "Un cheval fou dans mon jardin")
    test_file = os.path.join(SCRIPT_DIR, "data", "Neutre", "01-N-1-1.wav")
    
    if not os.path.exists(test_file):
        print(f"Error: Could not find {test_file}")
        return
        
    print(f"\nTranscribing file: {os.path.basename(test_file)}")
    print("Original Text: Un cheval fou dans mon jardin")
    
    # Transcribe
    # To avoid the ffmpeg dependency error on Windows, we load the audio with librosa
    # Whisper expects 16kHz audio, so we resample it to 16000.
    import librosa
    audio_array, sr = librosa.load(test_file, sr=16000)
    
    result = asr(
        {"array": audio_array, "sampling_rate": sr},
        chunk_length_s=30,
        stride_length_s=5,
        generate_kwargs={
            "language": "french",
            "task": "transcribe",
        },
    )
    
    transcription = result["text"].strip()
    
    print("\n" + "="*40)
    print("ASR Result:")
    print(transcription)
    print("="*40)

if __name__ == "__main__":
    main()
