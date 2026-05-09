import numpy as np
from Module import Module


class MaxPool2d(Module):
    """
    2D Max Pooling layer for downsampling.
    Uses a square pooling window with stride equal to pool size (non-overlapping).
    
    Input shape:  (B, C, H, W)
    Output shape: (B, C, H // pool_size, W // pool_size)
    """

    def __init__(self, pool_size=2):
        super().__init__()
        self.pool_size = pool_size
        self.mask = None

    def forward(self, x):
        """
        Forward pass: take the maximum value in each pooling window.
        """
        self.x = x
        B, C, H, W = x.shape
        P = self.pool_size
        H_out = H // P
        W_out = W // P

        # Reshape to isolate pooling windows
        x_reshaped = x[:, :, :H_out*P, :W_out*P].reshape(
            B, C, H_out, P, W_out, P
        )
        out = x_reshaped.max(axis=(3, 5))

        # Save mask of max positions for backward pass
        # Expand output back to input resolution for comparison
        out_expanded = out[:, :, :, np.newaxis, :, np.newaxis]
        out_expanded = np.broadcast_to(out_expanded,
                                        (B, C, H_out, P, W_out, P))
        self.mask = (x_reshaped == out_expanded).astype(np.float32)

        # Handle ties: distribute gradient equally among tied maxima
        mask_sum = self.mask.sum(axis=(3, 5), keepdims=True)
        mask_sum = np.maximum(mask_sum, 1.0)  # avoid division by zero
        self.mask = self.mask / mask_sum

        return out.astype(np.float32)

    def backward(self, grad_output):
        """
        Backward pass: route gradient only to max positions.
        """
        B, C, H_out, W_out = grad_output.shape
        P = self.pool_size

        # Expand gradient to match pooling windows
        grad_expanded = grad_output[:, :, :, np.newaxis, :, np.newaxis]
        grad_expanded = np.broadcast_to(grad_expanded,
                                         (B, C, H_out, P, W_out, P))

        # Apply mask
        dx = (grad_expanded * self.mask).reshape(
            B, C, H_out * P, W_out * P
        )

        # If input was larger than H_out*P x W_out*P, pad with zeros
        _, _, H, W = self.x.shape
        if dx.shape[2] < H or dx.shape[3] < W:
            dx_full = np.zeros_like(self.x)
            dx_full[:, :, :dx.shape[2], :dx.shape[3]] = dx
            return dx_full.astype(np.float32)

        return dx.astype(np.float32)

    def parameters(self):
        return []

    def grads(self):
        return []
