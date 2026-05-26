"""
DCGAN training driver for the Mini-Torch framework.

Trains a Deep Convolutional GAN on 64x64 CelebA faces using two RMSprop
optimizers and an alternating adversarial loop. Periodically saves a 5x5 grid
of images generated from a fixed noise buffer so the visual evolution of the
Generator can be tracked, and logs the per-epoch Discriminator/Generator loss.

Usage:
    python dcgan.py                 # full training run (slow on CPU)
    python dcgan.py --smoke         # tiny sanity run that just checks the pipeline

This framework is pure-NumPy/CPU, so a full 64x64 run over thousands of images
is intended for a GPU-class workstation / long compute budget rather than a
laptop. See the report for details.
"""

import os
import csv
import time
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend import xp, to_device, to_cpu, is_gpu
from DataLoader import DataLoader
from ImageDataset import ImageDataset
from Generator import Generator
from Discriminator import Discriminator
from RMSprop import RMSprop
from BCEWithLogitsLoss import BCEWithLogitsLoss


def sample_diversity(fake):
    """
    Mean per-pixel standard deviation across the generated batch -- a simple
    quantitative proxy for mode collapse. A healthy generator maps different
    latent vectors to different images (high value); a collapsed one maps them
    all to the same image (value near 0).
    """
    return float(fake.std(axis=0).mean())


def save_sample_grid(generator, fixed_z, path, grid=5):
    """Generate images from the fixed noise buffer and save them as a grid.

    Returns the sample-diversity score (see sample_diversity)."""
    fake = to_cpu(generator.forward(fixed_z))      # (N, C, H, W) in [-1, 1]
    diversity = sample_diversity(fake)
    fake = np.clip((fake + 1.0) / 2.0, 0.0, 1.0)   # de-normalize to [0, 1]

    fig, axes = plt.subplots(grid, grid, figsize=(grid, grid))
    for idx, ax in enumerate(axes.flat):
        img = fake[idx]
        if img.shape[0] == 1:
            ax.imshow(img[0], cmap="gray")
        else:
            ax.imshow(np.transpose(img, (1, 2, 0)))
        ax.axis("off")
    plt.subplots_adjust(wspace=0.05, hspace=0.05)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return diversity


def save_loss_plot(history, path):
    """Plot Discriminator and Generator loss against epoch."""
    epochs = [h[0] for h in history]
    d_losses = [h[1] for h in history]
    g_losses = [h[2] for h in history]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, d_losses, "-o", markersize=3, label="Discriminator")
    ax.plot(epochs, g_losses, "-s", markersize=3, label="Generator")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE loss")
    ax.set_title("DCGAN adversarial training loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def train(args):
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    dataset = ImageDataset(
        args.data_dir,
        range(1, args.num_images + 1),
        image_size=args.image_size,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=True, drop_last=True)

    generator = Generator(nz=args.nz)
    discriminator = Discriminator()
    opt_g = RMSprop([generator], lr=args.lr)
    opt_d = RMSprop([discriminator], lr=args.lr)
    criterion = BCEWithLogitsLoss()

    # Fixed seed noise so we watch the SAME latent points evolve over training.
    # Generated on the CPU (reproducible) then moved to the active device.
    fixed_z = to_device(np.random.randn(25, args.nz).astype(np.float32))

    history = []
    device = "GPU (CuPy)" if is_gpu() else "CPU (NumPy)"
    print(f"Backend: {device}")
    print(f"Training on {len(dataset)} images, {len(loader)} batches/epoch.")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        d_running, g_running, n_batches = 0.0, 0.0, 0

        # Instance noise: blur the real/fake boundary so the discriminator
        # cannot saturate and keeps giving the generator a usable gradient.
        # Decays linearly to zero over the first half of training.
        noise_std = args.inst_noise * max(0.0, 1.0 - (epoch - 1) / max(1.0, args.epochs * 0.5))

        for real_x, _ in loader:
            real = to_device(real_x.astype(np.float32))
            B = real.shape[0]

            # ---- Train the Discriminator (Generator frozen) ----------------
            z = to_device(np.random.randn(B, args.nz).astype(np.float32))
            fake = generator.forward(z)               # treated as a constant here
            x_d = xp.concatenate([real, fake], axis=0)
            if noise_std > 0:
                x_d = x_d + noise_std * xp.random.randn(*x_d.shape).astype(xp.float32)
            # One-sided label smoothing: real target 0.9 (not 1.0) keeps the
            # discriminator from becoming over-confident and saturating.
            targets_d = xp.concatenate(
                [xp.full((B, 1), 0.9, xp.float32), xp.zeros((B, 1), xp.float32)],
                axis=0,
            )

            discriminator.zero_grad()
            logits_d = discriminator.forward(x_d)
            d_loss = criterion.forward(logits_d, targets_d)
            discriminator.backward(criterion.backward())
            opt_d.step()                              # only D is updated

            # ---- Train the Generator (Discriminator frozen) ----------------
            z2 = to_device(np.random.randn(B, args.nz).astype(np.float32))
            fake2 = generator.forward(z2)
            d_in = fake2
            if noise_std > 0:
                d_in = fake2 + noise_std * xp.random.randn(*fake2.shape).astype(xp.float32)
            logits_g = discriminator.forward(d_in)
            # Generator wins when D labels its fakes as real (target = 1).
            g_loss = criterion.forward(logits_g, xp.ones((B, 1), xp.float32))

            generator.zero_grad()
            grad_logits = criterion.backward()
            grad_fake = discriminator.backward(grad_logits)  # d loss / d fake image
            generator.backward(grad_fake)
            opt_g.step()                              # only G is updated

            d_running += d_loss
            g_running += g_loss
            n_batches += 1

        d_avg = d_running / max(n_batches, 1)
        g_avg = g_running / max(n_batches, 1)
        history.append((epoch, d_avg, g_avg))
        print(f"epoch {epoch:3d}/{args.epochs}  d_loss={d_avg:.4f}  "
              f"g_loss={g_avg:.4f}  ({time.time() - t0:.1f}s)")

        if epoch % args.sample_every == 0 or epoch == args.epochs:
            grid_path = os.path.join(args.out_dir, f"samples_epoch_{epoch:03d}.png")
            div = save_sample_grid(generator, fixed_z, grid_path)
            print(f"   saved {os.path.basename(grid_path)}  (sample diversity={div:.4f})")

    # Persist the training curves.
    with open(os.path.join(args.out_dir, "loss_history.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["epoch", "d_loss", "g_loss"])
        writer.writerows(history)
    save_loss_plot(history, os.path.join(args.out_dir, "loss_curve.png"))
    print(f"Done. Outputs written to {args.out_dir}")


def build_parser():
    p = argparse.ArgumentParser(description="Mini-Torch DCGAN trainer")
    default_data = os.path.join(
        "dataset", "CelebFaces", "img_align_celeba", "img_align_celeba"
    )
    p.add_argument("--data-dir", default=default_data)
    p.add_argument("--out-dir", default=os.path.join("results", "dcgan"))
    p.add_argument("--num-images", type=int, default=20000)
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--nz", type=int, default=100)
    p.add_argument("--inst-noise", type=float, default=0.1,
                   help="initial std of instance noise added to D inputs "
                        "(decays to 0 over the first half of training; 0 disables)")
    p.add_argument("--sample-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true",
                   help="tiny run to verify the pipeline end-to-end")
    return p


def main():
    args = build_parser().parse_args()
    if args.smoke:
        args.num_images = 16
        args.batch_size = 8
        args.epochs = 2
        args.sample_every = 1
        args.out_dir = os.path.join("results", "dcgan_smoke")
        print("[smoke] tiny configuration:", vars(args))
    train(args)


if __name__ == "__main__":
    main()
