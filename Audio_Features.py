
import librosa
import librosa.display
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
# ==========================================
# 1. Load audio file
# ==========================================
folder_path = "AudioMP3"
file_path = "1001_DFA_DIS_XX.mp3"

y, sr = librosa.load(file_path, sr=16000, mono=True)

print("Sampling rate:", sr)
print("Number of samples:", len(y))
print("Duration:", len(y) / sr, "seconds")

# ==========================================
# 2. Visualize the original waveform
# ==========================================

plt.figure(figsize=(12, 3))
librosa.display.waveshow(y, sr=sr)
plt.title("Audio Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.tight_layout()
plt.show()

# ==========================================
# 3. Extract acoustic features
# ==========================================

features = {
    "MFCC": librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=20
    ), # זה גובה האמפליטוטדה

    "RMS": librosa.feature.rms(y=y), #עוצמת הקול, בעצם שורש של התדירות

    "ZCR": librosa.feature.zero_crossing_rate(y), # כמה הקול עולה ויורד

    "Spectral_Centroid": librosa.feature.spectral_centroid(
        y=y, sr=sr
    ), # ממוצע הסאונד, הספרייה מחשבת את כמות הדגימות לבד לפי המשתנים

    "Spectral_Bandwidth": librosa.feature.spectral_bandwidth(
        y=y, sr=sr
    ), # כמה הוא דרמטי, זה בעצם מה השונות שלו

    "Spectral_Rolloff": librosa.feature.spectral_rolloff(
        y=y, sr=sr
    ) # בעצם מזהה שינוים דרמטיים בקול שמחייבים טיפול
}

# Print the dimensions of each feature matrix

for name, values in features.items():
    print(name, values.shape)

# ==========================================
# 4. Visualize the MFCC matrix
# ==========================================

plt.figure(figsize=(12, 5))

librosa.display.specshow(
    features["MFCC"],
    sr=sr,
    x_axis="time"
)

plt.colorbar()
plt.title("MFCC Matrix")
plt.ylabel("MFCC Coefficient")
plt.tight_layout()
plt.show()

# ==========================================
# 5. Convert feature matrices into a vector
# ==========================================

feature_dict = {}

statistics = {
    "mean": np.mean,
    "std": np.std,
    "min": np.min,
    "max": np.max
}

for feature_name, values in features.items():

    for stat_name, stat_function in statistics.items():

        # Calculate statistics across time
        aggregated = stat_function(values, axis=1)

        for i, value in enumerate(aggregated):

            column_name = (
                f"{feature_name}_{i+1}_{stat_name}"
            )

            feature_dict[column_name] = float(value)

# ==========================================
# 6. Create a DataFrame
# ==========================================

df = pd.DataFrame([feature_dict])

print("\nFinal DataFrame shape:", df.shape)
print(df.T)

# ==========================================
# 7. Convert DataFrame into a NumPy vector
# ==========================================

vector = df.to_numpy().flatten()

print("\nVector shape:", vector.shape)
print("\nFinal vector:")
print(vector)

# ==========================================
# 8. Add metadata and emotion label
# ==========================================

df["File_Name"] = file_path
df["Emotion"] = "DIS"

# ==========================================
# 9. Save the extracted features
# ==========================================

df.to_csv("audio_features.csv", index=False)

print("\nFeatures saved successfully")
