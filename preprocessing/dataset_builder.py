import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from preprocessing.audio_utils import load_audio, audio_to_mel


def build_dataset(dataset_path):
    train_dir = os.path.join(dataset_path, "training-a")

    labels = pd.read_csv(
        os.path.join(train_dir, "REFERENCE.csv"),
        header=None,
        usecols=[0, 1]
    )

    labels.columns = ["recording", "label"]

    # Kaggle version uses 1 and -1
    labels["label"] = pd.to_numeric(labels["label"], errors="coerce") #NAN
    labels = labels[labels["label"].isin([1, -1])]  # NAN/SOmething else removed

    X, y = [], []

    for _, row in tqdm(labels.iterrows(), total=len(labels)):
        wav_file = os.path.join(train_dir, row["recording"] + ".wav")

        if not os.path.exists(wav_file):
            continue

        audio = load_audio(wav_file)
        mel = audio_to_mel(audio)

        mel = cv2.resize(mel, (128, 128))
        mel = mel.reshape(mel.shape[0], mel.shape[1], 1)

        X.append(mel)

        # Convert -1 → 0 (normal), 1 → 1 (abnormal)
        y.append(1 if row["label"] == 1 else 0)

    return np.array(X), np.array(y)
