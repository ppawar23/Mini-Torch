from backend import xp as np


def dcgan_init(sequential):
    """
    Re-initialize a network's weights following the DCGAN recipe
    (Radford et al., 2016): all conv / transposed-conv / linear weights are
    drawn from a small normal N(0, 0.02) and biases set to zero; BatchNorm
    scale (gamma) is drawn from N(1, 0.02) with zero shift.

    The framework's default He initialization is tuned for ReLU classifiers and
    is too large here -- it makes the discriminator's logits saturate almost
    immediately, which collapses the adversarial game. Layers are matched by
    class name to avoid import cycles.
    """
    for m in sequential.modules:
        cls = type(m).__name__
        if cls in ("Conv2d", "ConvTranspose2d", "Linear"):
            m.W[...] = (np.random.randn(*m.W.shape) * 0.02).astype(np.float32)
            m.b[...] = 0.0
        elif cls == "BatchNorm2d":
            m.W[...] = (np.random.randn(*m.W.shape) * 0.02 + 1.0).astype(np.float32)
            m.b[...] = 0.0
