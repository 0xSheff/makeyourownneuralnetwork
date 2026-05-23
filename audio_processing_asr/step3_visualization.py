import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

def plot_spectrogram(file_path, output_image):
    print(f"Generating spectrogram for {os.path.basename(file_path)}...")
    y, sr = librosa.load(file_path, sr=None)
    
    # Calculate Mel spectrogram
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    S_db = librosa.power_to_db(S, ref=np.max)
    
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='mel', fmax=8000, cmap='magma')
    plt.colorbar(format='%+2.0f dB')
    
    # Get emotion from filename for title
    basename = os.path.basename(file_path)
    emotion_code = basename.split('-')[1]
    emotion_map = {'C': 'Anger', 'D': 'Disgust', 'J': 'Joy', 'N': 'Neutral', 'P': 'Fear', 'S': 'Surprise', 'T': 'Sadness'}
    emotion_name = emotion_map.get(emotion_code, 'Unknown')
    
    plt.title(f'Mel Spectrogram - {emotion_name} ({basename})')
    plt.tight_layout()
    plt.savefig(output_image)
    plt.close()
    print(f"Saved {output_image}")

def main():
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    # Let's pick three files for comparison: Anger (Strong), Neutral, Joy
    file_anger = os.path.join(SCRIPT_DIR, "data", "Colère", "Fort", "01-C-2-1.wav")
    file_neutral = os.path.join(SCRIPT_DIR, "data", "Neutre", "01-N-1-1.wav")
    file_joy = os.path.join(SCRIPT_DIR, "data", "Joie", "Fort", "01-J-2-1.wav")
    
    if os.path.exists(file_anger):
        plot_spectrogram(file_anger, os.path.join(SCRIPT_DIR, "spectrogram_anger.png"))
    else:
        print(f"File not found: {file_anger}")
        
    if os.path.exists(file_neutral):
        plot_spectrogram(file_neutral, os.path.join(SCRIPT_DIR, "spectrogram_neutral.png"))
    else:
        print(f"File not found: {file_neutral}")

    if os.path.exists(file_joy):
        plot_spectrogram(file_joy, os.path.join(SCRIPT_DIR, "spectrogram_joy.png"))
    else:
        print(f"File not found: {file_joy}")

if __name__ == "__main__":
    main()
