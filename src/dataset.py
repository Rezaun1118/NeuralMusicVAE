# src/dataset.py

import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.utils.data import Dataset
import torch


# ----------------------------
# 1. Helper: clean up text
# ----------------------------

def basic_clean(text: str) -> str:
    """
    Very simple text cleaning so TF-IDF isn't full of junk.
    We keep it minimal to avoid changing meaning.
    """
    if not isinstance(text, str):
        text = str(text)
    # lower-case and strip extra spaces
    text = text.lower().strip()
    return text


# ----------------------------
# 2. Load English + Bangla lyrics
# ----------------------------

def load_lyrics_corpus(
    english_csv_path: str,
    bangla_csv_path: str,
) -> pd.DataFrame:
    """
    Load lyrics from the two CSVs and return a single DataFrame with:
        columns: ['lyrics', 'language']
        language: 0 = English, 1 = Bangla
    """

    if not os.path.isfile(english_csv_path):
        raise FileNotFoundError(f"English CSV not found: {english_csv_path}")

    if not os.path.isfile(bangla_csv_path):
        raise FileNotFoundError(f"Bangla CSV not found: {bangla_csv_path}")
    print("Trying to load EN from:", english_csv_path)
    print("Trying to load BN from:", bangla_csv_path)
    # English
    df_en = pd.read_csv(english_csv_path)
    if "lyrics" not in df_en.columns:
        raise ValueError(
            f"Expected a 'lyrics' column in {english_csv_path}, found {df_en.columns}"
        )
    df_en = df_en[["lyrics"]].copy()
    df_en["language"] = 0  # English label

    # Bangla
    df_bn = pd.read_csv(bangla_csv_path)
    if "lyrics" not in df_bn.columns:
        raise ValueError(
            f"Expected a 'lyrics' column in {bangla_csv_path}, found {df_bn.columns}"
        )
    df_bn = df_bn[["lyrics"]].copy()
    df_bn["language"] = 1  # Bangla label

    # Clean text
    df_en["lyrics"] = df_en["lyrics"].astype(str).apply(basic_clean)
    df_bn["lyrics"] = df_bn["lyrics"].astype(str).apply(basic_clean)

    # Concatenate
    df_all = pd.concat([df_en, df_bn], ignore_index=True)
    df_all = df_all.sample(frac=1.0, random_state=42).reset_index(drop=True)  # shuffle

    return df_all


# ----------------------------
# 3. Build TF-IDF features
# ----------------------------

def build_lyrics_tfidf_features(
    df_lyrics: pd.DataFrame,
    max_features: int = 5000,
) -> tuple[np.ndarray, np.ndarray, TfidfVectorizer]:
    """
    Take DataFrame with 'lyrics' and 'language' and return:
        X : np.ndarray  (num_samples, num_features)
        y : np.ndarray  (num_samples,)  language labels
        vectorizer : fitted TfidfVectorizer (for later use)
    """

    if "lyrics" not in df_lyrics.columns or "language" not in df_lyrics.columns:
        raise ValueError("df_lyrics must have 'lyrics' and 'language' columns.")

    corpus = df_lyrics["lyrics"].tolist()
    y = df_lyrics["language"].astype(int).to_numpy()

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),  # unigrams + bigrams
        min_df=2,            # ignore super-rare words
    )

    X = vectorizer.fit_transform(corpus)  # sparse matrix
    X = X.astype(np.float32).toarray()    # convert to dense array for PyTorch

    return X, y, vectorizer


# ----------------------------
# 4. PyTorch Dataset wrapper
# ----------------------------

class LyricsVAEDataset(Dataset):
    """
    Simple Dataset for feeding lyrics TF-IDF vectors into a VAE.

    Each item:
        x : feature vector (torch.float32)
        y : language label 0 = English, 1 = Bangla (torch.long)
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        assert X.shape[0] == y.shape[0], "X and y must have same length."
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ----------------------------
# 5. Convenience function:
#    one-call loader from CSVs
# ----------------------------

def load_lyrics_vae_dataset(
    english_csv_path: str,
    bangla_csv_path: str,
    max_features: int = 5000,
) -> tuple[LyricsVAEDataset, TfidfVectorizer]:
    """
    High-level helper:
        - load CSVs
        - build TF-IDF features
        - wrap into LyricsVAEDataset

    Usage in training script:

        from dataset import load_lyrics_vae_dataset

        ds, vec = load_lyrics_vae_dataset(
            'data/lyrics/english_lyrics.csv',
            'data/lyrics/bangla_lyrics.csv',
        )
    """

    df_all = load_lyrics_corpus(english_csv_path, bangla_csv_path)
    X, y, vectorizer = build_lyrics_tfidf_features(df_all, max_features=max_features)
    dataset = LyricsVAEDataset(X, y)
    return dataset, vectorizer
if __name__ == "__main__":
    ds, vec = load_lyrics_vae_dataset(
        "../data/lyrics/english_lyrics.csv",
        "../data/lyrics/bangla_lyrics.csv"
    )
    print("Dataset size:", len(ds))
    print("One sample shape:", ds[0][0].shape)

