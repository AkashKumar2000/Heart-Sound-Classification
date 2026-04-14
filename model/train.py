from sklearn.model_selection import train_test_split

from preprocessing.dataset_builder import build_dataset
from model.cnn_model import build_cnn
from data.download_data import download_dataset
from evaluation.evaluate import evaluate


def train():
    dataset_path = download_dataset()

    X, y = build_dataset(dataset_path)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    model = build_cnn()

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=32
    )

    evaluate(model, X_val, y_val)
    



if __name__ == "__main__":
    train()
