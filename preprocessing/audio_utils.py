import librosa
import numpy as np

def load_audio(path, sr=2000):
    audio, _ = librosa.load(path, sr=sr)
    audio = audio / np.max(np.abs(audio))
    return audio

def audio_to_mel(audio, sr=2000, n_mels=128):
    mel = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_mels=n_mels, fmax=sr//2
    )
    return librosa.power_to_db(mel, ref=np.max)
