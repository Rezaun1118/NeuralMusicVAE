import os
import numpy as np
import librosa

AUDIO_DIR = "../data/audio"
OUTPUT_FILE = "../data/audio/gtzan_mfcc.npy"

def extract_all_mfcc():
    mfcc_list = []
    labels = []

    genres = sorted(os.listdir(AUDIO_DIR))

    for genre in genres:
        genre_path = os.path.join(AUDIO_DIR, genre)

        if not os.path.isdir(genre_path):
            continue

        print("Scanning genre:", genre)

        for file in os.listdir(genre_path):

            # ACCEPT BOTH .au AND .wav
            if not (file.endswith(".au") or file.endswith(".wav")):
                continue

            file_path = os.path.join(genre_path, file)

            try:
                y, sr = librosa.load(file_path, sr=22050)
            except Exception as e:
                print("Error reading:", file_path, "->", e)
                continue

            # Compute MFCC (40 coefficients)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)

            # Normalize length → keep first 128 frames
            if mfcc.shape[1] < 128:
                pad_width = 128 - mfcc.shape[1]
                mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)), mode='constant')
            else:
                mfcc = mfcc[:, :128]

            mfcc_list.append(mfcc)
            labels.append(genre)

    if len(mfcc_list) == 0:
        raise RuntimeError("ERROR: No audio files processed. Check audio folder paths!")

    X = np.stack(mfcc_list, axis=0)
    np.save(OUTPUT_FILE, X)

    print("\nSaved MFCC tensor ->", OUTPUT_FILE)
    print("Shape:", X.shape)

if __name__ == "__main__":
    extract_all_mfcc()
