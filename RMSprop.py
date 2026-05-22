from backend import xp as np
from Optimizer import Optimizer


class RMSprop(Optimizer):
    """
    RMSprop optimizer -- a "happy medium" between plain SGD and Adam.

    It keeps a per-parameter running average of squared gradients and divides
    each update by the square root of that average, so directions with large,
    noisy gradients are damped while small, consistent ones are amplified.
    This adaptive, momentum-free behaviour makes it a popular and stable choice
    for GAN training.

        v   = alpha * v + (1 - alpha) * g^2
        p  -= lr * g / (sqrt(v) + eps)

    The squared-gradient cache persists across steps, keyed by the identity of
    each parameter array (parameters are returned as the same objects each call).
    """

    def __init__(self, modules, lr=0.001, alpha=0.99, eps=1e-8):
        super().__init__(modules=modules, lr=lr)
        self.alpha = alpha
        self.eps = eps
        self.cache = {}

    def step(self):
        for module in self.modules:
            params = module.parameters()
            grads = module.grads()
            for param, grad in zip(params, grads):
                key = id(param)
                if key not in self.cache:
                    self.cache[key] = np.zeros_like(param)
                v = self.cache[key]
                v[...] = self.alpha * v + (1.0 - self.alpha) * (grad * grad)
                param -= self.lr * grad / (np.sqrt(v) + self.eps)
