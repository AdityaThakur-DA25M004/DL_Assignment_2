import numpy as np


def _to_one_hot(y, num_classes):
    """Convert integer labels (N,) → one-hot (N, C). Passes through if already 2-D."""
    y = np.asarray(y)
    if y.ndim == 1 or (y.ndim == 2 and y.shape[1] == 1):
        y = y.ravel().astype(int)
        oh = np.zeros((len(y), num_classes), dtype=np.float64)
        oh[np.arange(len(y)), y] = 1.0
        return oh
    return y.astype(np.float64)   # already one-hot


class MeanSquaredError:
    """
    MSE loss.
    y_true : one-hot (N, C)  — train() guarantees one-hot before calling backward.
             Also accepts integer labels (N,) as a fallback.
    y_pred : raw logits from the network.
    """
    def forward(self, y_pred, y_true):
        N, C = y_pred.shape
        y_oh = _to_one_hot(y_true, C)
        return float(np.mean((y_pred - y_oh) ** 2))

    def backward(self, y_pred, y_true):
        """Returns dL/d(y_pred), shape (N, C)."""
        N, C = y_pred.shape
        y_oh = _to_one_hot(y_true, C)
        return (2.0 / N) * (y_pred - y_oh)


class CrossEntropyLoss:
    """
    Softmax cross-entropy.
    forward() expects softmax probabilities (caller applies softmax).
    backward() returns (probs - y_oh) / N  — gradient at the logits.
    y_true : one-hot (N, C) or integer labels (N,) — both accepted.
    """
    def forward(self, probs, y_true):
        N, C  = probs.shape
        y_oh  = _to_one_hot(y_true, C)
        log_p = np.log(np.clip(probs, 1e-12, 1.0))
        return float(-np.sum(y_oh * log_p) / N)

    def backward(self, probs, y_true):
        """Returns dL/d(logits) = (probs - y_oh) / N,  shape (N, C)."""
        N, C = probs.shape
        y_oh = _to_one_hot(y_true, C)
        return (probs - y_oh) / N


def get_loss(name: str):
    name = name.lower()
    if name in ("mse", "mean_squared_error"):
        return MeanSquaredError()
    elif name in ("cross_entropy", "ce"):
        return CrossEntropyLoss()
    else:
        raise ValueError(f"Unknown loss: {name}")
