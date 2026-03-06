import numpy as np
from sklearn.model_selection import train_test_split


def load_data(dataset: str = "mnist", val_split: float = 0.1, seed: int = 42):
    """
    Load MNIST or Fashion-MNIST via keras.datasets.

    Returns
    -------
    x_train, y_train, x_val, y_val, x_test, y_test
        x arrays : float64, shape (N, 784), values in [0, 1]
        y arrays : int64,   shape (N,)  — raw integer class labels
    """
    dataset = dataset.lower().replace("-", "_")

    if dataset == "mnist":
        from keras.datasets import mnist
        (x_tr, y_tr), (x_te, y_te) = mnist.load_data()
    elif dataset == "fashion_mnist":
        from keras.datasets import fashion_mnist
        (x_tr, y_tr), (x_te, y_te) = fashion_mnist.load_data()
    else:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose 'mnist' or 'fashion_mnist'.")

    # Flatten 28x28 → 784 and normalise to [0, 1]
    x_tr = x_tr.reshape(len(x_tr), -1).astype(np.float64) / 255.0
    x_te = x_te.reshape(len(x_te), -1).astype(np.float64) / 255.0
    y_tr = y_tr.astype(np.int64)
    y_te = y_te.astype(np.int64)

    # Stratified validation split
    x_tr, x_val, y_tr, y_val = train_test_split(
        x_tr, y_tr,
        test_size=val_split,
        random_state=seed,
        stratify=y_tr,
    )

    return x_tr, y_tr, x_val, y_val, x_te, y_te
