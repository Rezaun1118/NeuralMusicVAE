import os
import librosa
import numpy as np
import pandas as pd

def extract_mfcc():
    audio_dir = "../data/audio"

    mfcc_list = []
    labels = []

    for genre in os.listdir(audio_dir):
        genre_path = os.path.join(audio_dir, genre)

        if not os.path.isdir(genre_path):
            continue

        print("Scanning genre:", genre)

        for file in os.listdir(genre_path):
            if file.lower().endswith((".wav", ".mp3", ".au")):
                file_path = os.path.join(genre_path, file)

                try:
                    y, sr = librosa.load(file_path, sr=None)
                    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
                    mfcc_mean = np.mean(mfcc, axis=1)
                    mfcc_list.append(mfcc_mean)
                    labels.append(genre)
                except Exception as e:
                    print("Error loading:", file_path, "|", e)

    X = np.stack(mfcc_list, axis=0)

    df = pd.DataFrame(X)
    df["label"] = labels

    df.to_csv("../results/audio_mfcc_features.csv", index=False)
    print("Saved → ../results/audio_mfcc_features.csv")

if __name__ == "__main__":
    extract_mfcc()
