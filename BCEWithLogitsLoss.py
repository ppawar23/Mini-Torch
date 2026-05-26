from backend import xp as np

from Loss import Loss


class BCEWithLogitsLoss(Loss):
    """
    Binary cross-entropy computed directly from raw logits (a numerically
    stable sigmoid + BCE fused into one step).

    The DCGAN Discriminator emits a single real-valued logit per image; this
    loss scores it against a 0/1 target (real vs. fake). Working in logit space
    avoids the overflow that a separate Sigmoid layer would suffer for large
    positive or negative scores.

        loss = mean( max(z,0) - z*t + log(1 + exp(-|z|)) )
        dloss/dz = (sigmoid(z) - t) / B
    """

    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        self.predictions = predictions
        self.targets = targets
        z = predictions
        # Stable form of  -[t*log(sigmoid(z)) + (1-t)*log(1-sigmoid(z))].
        loss = np.maximum(z, 0) - z * targets + np.log1p(np.exp(-np.abs(z)))
        return float(np.mean(loss))

    def backward(self):
        z = self.predictions
        sigmoid = 1.0 / (1.0 + np.exp(-z))
        B = self.predictions.shape[0]
        return ((sigmoid - self.targets) / B).astype(np.float32)
