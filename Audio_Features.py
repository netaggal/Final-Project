import os
import librosa
import numpy as np
import pandas as pd

# ==========================================
# 1. הגדרת נתיבים יחסית לתיקיית Audio_Features
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
folder_path = os.path.join(BASE_DIR, "..", "Data", "AudioWAV")
output_csv = os.path.join(BASE_DIR, "audio_features.csv")

wav_files = [f for f in os.listdir(folder_path) if f.endswith(".wav")]
print(f"Found {len(wav_files)} audio files. Starting feature extraction...")

statistics = {
    "mean": np.mean,
    "std": np.std,
    "min": np.min,
    "max": np.max
}

all_rows = []
failed_files = []

# ==========================================
# 2. לולאה על כל הקבצים בתיקייה
# ==========================================
for idx, file_name in enumerate(wav_files, start=1):
    full_path = os.path.join(folder_path, file_name)

    try:
        y, sr = librosa.load(full_path, sr=16000, mono=True)

        features = {
            "MFCC": librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20),
            "RMS": librosa.feature.rms(y=y),
            "ZCR": librosa.feature.zero_crossing_rate(y),
            "Spectral_Centroid": librosa.feature.spectral_centroid(y=y, sr=sr),
            "Spectral_Bandwidth": librosa.feature.spectral_bandwidth(y=y, sr=sr),
            "Spectral_Rolloff": librosa.feature.spectral_rolloff(y=y, sr=sr)
        }

        feature_dict = {}
        for feature_name, values in features.items():
            for stat_name, stat_function in statistics.items():
                aggregated = stat_function(values, axis=1)
                for i, value in enumerate(aggregated):
                    column_name = f"{feature_name}_{i+1}_{stat_name}"
                    feature_dict[column_name] = float(value)

        parts = file_name.split("_")
        emotion = parts[2] if len(parts) >= 3 else "UNKNOWN"

        feature_dict["File_Name"] = file_name
        feature_dict["Emotion"] = emotion
        all_rows.append(feature_dict)

    except Exception as e:
        print(f"Error processing {file_name}: {e}")
        failed_files.append(file_name)

    if idx % 250 == 0 or idx == len(wav_files):
        print(f"Processed {idx}/{len(wav_files)} files...")

# ==========================================
# 3. שמירה ל-CSV בתוך Audio_Features
# ==========================================
df = pd.DataFrame(all_rows)
df.to_csv(output_csv, index=False)

print("\nDone!")
print("Saved to:", output_csv)
print("Final DataFrame shape:", df.shape)
print("Failed files count:", len(failed_files))