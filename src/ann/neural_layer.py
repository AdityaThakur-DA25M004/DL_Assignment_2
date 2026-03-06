import numpy as np


class DenseLayer:
    def __init__(self, in_features: int, out_features: int, weight_init: str = "xavier"):
        self.in_features  = in_features
        self.out_features = out_features

        if weight_init == "xavier":
            std = np.sqrt(2.0 / (in_features + out_features))
            self.W = np.random.randn(in_features, out_features) * std
        elif weight_init == "zeros":
            self.W = np.zeros((in_features, out_features))
        else:  # "random"
            self.W = np.random.randn(in_features, out_features) * 0.01

        self.b = np.zeros((1, out_features))

        self.grad_W = None
        self.grad_b = None
        self._input = None

    def forward(self, X):
        """Z = X @ W + b"""
        self._input = X
        return X @ self.W + self.b

    def backward(self, dZ):
        """
        dZ  : upstream gradient w.r.t. pre-activation  (N, out_features)
        Sets self.grad_W  (in_features, out_features)
             self.grad_b  (1, out_features)
        Returns dA : gradient w.r.t. input  (N, in_features)
        """
        N = dZ.shape[0]
        self.grad_W = self._input.T @ dZ / N          # (in, out)
        self.grad_b = dZ.mean(axis=0, keepdims=True)  # (1, out)
        dA = dZ @ self.W.T                             # (N, in)
        return dA
