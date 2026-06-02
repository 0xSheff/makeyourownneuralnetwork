import os
import glob
import librosa
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
OUTPUT_CSV = os.path.join(SCRIPT_DIR, "features.csv")

def extract_features(file_path):
    # Load audio file (using sr=48000 since CaFE is 48kHz, or sr=None to keep original)
    y, sr = librosa.load(file_path, sr=None)
    
    features = {}
    
    # 1. Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(y)
    features['zcr_mean'] = np.mean(zcr)
    
    # 2. Spectral Centroid
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)
    features['spectral_centroid_mean'] = np.mean(cent)
    
    # 3. Spectral Rolloff
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    features['spectral_rolloff_mean'] = np.mean(rolloff)
    
    # 4. Chroma Frequencies
    # Use stft for chroma
    stft = np.abs(librosa.stft(y))
    chroma = librosa.feature.chroma_stft(S=stft, sr=sr)
    features['chroma_mean'] = np.mean(chroma)
    
    # 5. MFCC (Mel-Frequency Cepstral Coefficients)
    # Extract 20 MFCCs
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    for i in range(1, 21):
        features[f'mfcc_{i}_mean'] = np.mean(mfccs[i-1])
        
    return features

def parse_filename(filename):
    # Format: AA-E-I-S.wav
    basename = os.path.splitext(filename)[0]
    parts = basename.split('-')
    
    if len(parts) == 4:
        actor, emotion, intensity, sentence = parts
        # Actor: odd is male, even is female
        gender = 'male' if int(actor) % 2 != 0 else 'female'
        return {
            'actor': actor,
            'gender': gender,
            'emotion': emotion,
            'intensity': intensity,
            'sentence': sentence
        }
    return None

def main():
    print("Starting feature extraction...")
    all_files = glob.glob(os.path.join(DATA_DIR, "**/*.wav"), recursive=True)
    
    data = []
    
    for idx, file_path in enumerate(all_files):
        if idx % 50 == 0:
            print(f"Processing file {idx + 1}/{len(all_files)}")
            
        filename = os.path.basename(file_path)
        meta = parse_filename(filename)
        
        if meta:
            try:
                features = extract_features(file_path)
                # Combine metadata and features
                row = {**meta, **features}
                row['file_path'] = file_path
                data.append(row)
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                
    # Save to CSV
    df = pd.DataFrame(data)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Extraction complete! Saved {len(df)} records to {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
