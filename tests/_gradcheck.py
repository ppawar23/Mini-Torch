"""Small finite-difference helper shared by the gradient-check tests."""
import numpy as np


def numeric_grad(param, recompute, seed, eps=1e-2):
    """
    Central-difference gradient of  L = sum(forward_output * seed)  with
    respect to the array `param`, perturbing it in place.

    Args:
        param: the float32 array to differentiate (modified then restored).
        recompute: zero-arg callable returning the forward output array.
        seed: upstream gradient (same shape as the forward output).
        eps: perturbation size.
    """
    grad = np.zeros_like(param)
    flat = param.ravel()      # view into a contiguous float32 array
    gflat = grad.ravel()
    for i in range(flat.size):
        orig = flat[i]
        flat[i] = orig + eps
        plus = np.sum(recompute() * seed)
        flat[i] = orig - eps
        minus = np.sum(recompute() * seed)
        flat[i] = orig
        gflat[i] = (plus - minus) / (2.0 * eps)
    return grad
