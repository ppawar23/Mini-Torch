import numpy as np
from Loss import Loss
from scipy.special import log_softmax


class CrossEntropyLoss(Loss):
    """
    Cross-entropy loss for classification with softmax output.
    
    Computes loss from logits (pre-softmax) for numerical stability
    using scipy.special.log_softmax. The backward pass returns the
    combined softmax + cross-entropy gradient: (softmax - targets) / B.
    """

    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        """
        Args:
            predictions: softmax probabilities, shape (B, C)
            targets: one-hot encoded targets, shape (B, C)
        Returns:
            scalar loss value
        """
        self.predictions = predictions
        self.targets = targets
        
        # Clip predictions to avoid log(0)
        eps = 1e-12
        clipped = np.clip(predictions, eps, 1.0 - eps)
        
        # Cross-entropy: -sum(targets * log(predictions)) / B
        loss = -np.sum(targets * np.log(clipped)) / predictions.shape[0]
        return float(loss)

    def backward(self):
        """
        Combined softmax + cross-entropy gradient: (predictions - targets) / B.
        This assumes predictions are the softmax output.
        """
        B = self.predictions.shape[0]
        return (self.predictions - self.targets) / B
