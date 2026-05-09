"""
Homework 3: Convolutional Networks and Deep Learning
CNN training on Sign Language MNIST and CIFAR-10.

Usage:
  python3 train_cnn.py --dataset sign --epochs 10
  python3 train_cnn.py --dataset cifar10 --epochs 10

Place this in your Mini-Torch root directory.
"""

import os
import sys
import time
import csv
import argparse
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from Linear import Linear
from ReLU import ReLU
from Softmax import Softmax
from CrossEntropyLoss import CrossEntropyLoss
from Conv2d import Conv2d
from MaxPool2d import MaxPool2d
from Flatten import Flatten
from Sequential import Sequential
from SGD import SGD
from DataLoader import DataLoader


# ====================================================================
# Data Loading
# ====================================================================

def one_hot(labels, num_classes):
    encoded = np.zeros((len(labels), num_classes), dtype=np.float32)
    encoded[np.arange(len(labels)), labels] = 1.0
    return encoded


def load_sign_language(data_dir='dataset/sign'):
    """Load Sign Language MNIST. Returns images as (N, 1, 28, 28)."""
    print("Loading Sign Language MNIST...")

    images, labels = [], []
    with open(os.path.join(data_dir, 'train.csv'), 'r', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        header = [h.strip().lower() for h in next(reader)]
        label_idx = header.index('label')
        pixel_indices = [i for i, h in enumerate(header) if h not in ('id', 'label')]
        for row in reader:
            labels.append(int(row[label_idx]))
            images.append([float(row[i]) / 255.0 for i in pixel_indices])
    train_x = np.array(images, dtype=np.float32).reshape(-1, 1, 28, 28)
    train_labels = np.array(labels, dtype=int)

    images2 = []
    with open(os.path.join(data_dir, 'test.csv'), 'r', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        header = [h.strip().lower() for h in next(reader)]
        pixel_indices = [i for i, h in enumerate(header) if h not in ('id', 'label')]
        for row in reader:
            images2.append([float(row[i]) / 255.0 for i in pixel_indices])
    test_x = np.array(images2, dtype=np.float32).reshape(-1, 1, 28, 28)

    test_labels = []
    with open(os.path.join(data_dir, 'test-solutions.csv'), 'r', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        header = [h.strip().lower() for h in next(reader)]
        li = header.index('label') if 'label' in header else 1
        for row in reader:
            test_labels.append(int(row[li]))
    test_labels = np.array(test_labels[:len(test_x)], dtype=int)

    # Sign Language MNIST uses labels 0-25, excluding 9 (J) and 25 (Z)
    # We keep original labels; num_classes = 26
    num_classes = 26
    train_y = one_hot(train_labels, num_classes)
    test_y = one_hot(test_labels, num_classes)

    print(f"  Train: {train_x.shape}, Test: {test_x.shape}, Classes: {num_classes}")
    return train_x, train_y, test_x, test_y, num_classes


def load_cifar10(data_dir='dataset/cifar10'):
    """Load CIFAR-10 from pickle files. Returns images as (N, 3, 32, 32)."""
    print("Loading CIFAR-10...")

    train_x_list, train_labels_list = [], []
    for i in range(1, 6):
        filepath = os.path.join(data_dir, f'data_batch_{i}')
        with open(filepath, 'rb') as f:
            batch = pickle.load(f, encoding='bytes')
        train_x_list.append(batch[b'data'])
        train_labels_list.extend(batch[b'labels'])

    train_x = np.concatenate(train_x_list).reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    train_labels = np.array(train_labels_list, dtype=int)

    with open(os.path.join(data_dir, 'test_batch'), 'rb') as f:
        batch = pickle.load(f, encoding='bytes')
    test_x = batch[b'data'].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    test_labels = np.array(batch[b'labels'], dtype=int)

    num_classes = 10
    train_y = one_hot(train_labels, num_classes)
    test_y = one_hot(test_labels, num_classes)

    print(f"  Train: {train_x.shape}, Test: {test_x.shape}, Classes: {num_classes}")
    return train_x, train_y, test_x, test_y, num_classes


# ====================================================================
# Helpers
# ====================================================================

class ArrayDataset:
    def __init__(self, x, y):
        self.x, self.y = x, y
    def __len__(self):
        return self.x.shape[0]
    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


def build_sign_cnn(num_classes=26):
    """
    CNN for 28x28 grayscale images (Sign Language MNIST).
    Architecture: Conv(1->8, 3x3) -> ReLU -> MaxPool(2) ->
                  Conv(8->16, 3x3) -> ReLU -> MaxPool(2) ->
                  Flatten -> Linear(400->64) -> ReLU -> Linear(64->num_classes) -> Softmax
    
    Spatial dimensions:
      28x28 -> Conv(3x3) -> 26x26 -> Pool(2) -> 13x13
      13x13 -> Conv(3x3) -> 11x11 -> Pool(2) -> 5x5
      5x5 * 16 channels = 400 features
    """
    return Sequential([
        Conv2d(1, 8, 3),
        ReLU(),
        MaxPool2d(2),
        Conv2d(8, 16, 3),
        ReLU(),
        MaxPool2d(2),
        Flatten(),
        Linear(16 * 5 * 5, 64),
        ReLU(),
        Linear(64, num_classes),
        Softmax(),
    ])


def build_cifar_cnn(num_classes=10):
    """
    CNN for 32x32 color images (CIFAR-10).
    Architecture: Conv(3->16, 3x3) -> ReLU -> MaxPool(2) ->
                  Conv(16->32, 3x3) -> ReLU -> MaxPool(2) ->
                  Flatten -> Linear(1568->128) -> ReLU -> Linear(128->num_classes) -> Softmax
    
    Spatial dimensions:
      32x32 -> Conv(3x3) -> 30x30 -> Pool(2) -> 15x15
      15x15 -> Conv(3x3) -> 13x13 -> Pool(2) -> 6x6
      6x6 * 32 channels = 1152 features
    """
    return Sequential([
        Conv2d(3, 16, 3),
        ReLU(),
        MaxPool2d(2),
        Conv2d(16, 32, 3),
        ReLU(),
        MaxPool2d(2),
        Flatten(),
        Linear(32 * 6 * 6, 128),
        ReLU(),
        Linear(128, num_classes),
        Softmax(),
    ])


def train_one_epoch(model, loader, loss_fn, optimizer):
    total_loss, count = 0.0, 0
    for x, y in loader:
        out = model.forward(x)
        loss = loss_fn.forward(out, y)
        optimizer.zero_grad()
        grad = loss_fn.backward()
        model.backward(grad)
        optimizer.step()
        total_loss += loss * x.shape[0]
        count += x.shape[0]
    return total_loss / count


def evaluate(model, loader, loss_fn):
    total_loss, correct, count = 0.0, 0, 0
    for x, y in loader:
        out = model.forward(x)
        loss = loss_fn.forward(out, y)
        total_loss += loss * x.shape[0]
        correct += int(np.sum(np.argmax(out, axis=1) == np.argmax(y, axis=1)))
        count += x.shape[0]
    return total_loss / count, correct / count


def compute_confusion(model, loader, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for x, y in loader:
        out = model.forward(x)
        pred = np.argmax(out, axis=1)
        actual = np.argmax(y, axis=1)
        for p, a in zip(pred, actual):
            cm[a, p] += 1
    return cm


def plot_confusion(cm, title, filepath, labels=None):
    n = cm.shape[0]
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(cm, cmap='Blues')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(title)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    if labels:
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=6)
        ax.set_yticklabels(labels, fontsize=6)
    for i in range(n):
        for j in range(n):
            if cm[i, j] > 0:
                ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                        color='white' if cm[i, j] > cm.max() / 2 else 'black',
                        fontsize=4)
    plt.colorbar(ax.images[0])
    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close()


# ====================================================================
# Main Training
# ====================================================================

def train_and_evaluate(dataset_name, train_x, train_y, test_x, test_y,
                       num_classes, model, lr=0.01, batch_size=32,
                       epochs=10, out_dir='results'):
    
    os.makedirs(out_dir, exist_ok=True)
    
    loss_fn = CrossEntropyLoss()
    optimizer = SGD([model], lr=lr)
    train_loader = DataLoader(ArrayDataset(train_x, train_y),
                              batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(ArrayDataset(test_x, test_y),
                             batch_size=batch_size, shuffle=False)

    history = []
    print(f"\nTraining {dataset_name} CNN | lr={lr}, bs={batch_size}, epochs={epochs}")
    print(f"{'='*60}")

    for ep in range(epochs):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        _, train_acc = evaluate(model, train_loader, loss_fn)
        test_loss, test_acc = evaluate(model, test_loader, loss_fn)
        elapsed = time.time() - t0
        history.append({
            'epoch': ep + 1,
            'train_loss': train_loss, 'train_acc': train_acc,
            'test_loss': test_loss, 'test_acc': test_acc,
            'time': elapsed
        })
        print(f"  Epoch {ep+1}/{epochs} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"test_loss={test_loss:.4f} test_acc={test_acc:.4f} | "
              f"{elapsed:.1f}s")

    # Plot training curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    eps = [h['epoch'] for h in history]
    axes[0].plot(eps, [h['train_loss'] for h in history], 'b-o', label='Train', ms=3)
    axes[0].plot(eps, [h['test_loss'] for h in history], 'r-s', label='Test', ms=3)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss (Cross-Entropy)')
    axes[0].set_title(f'{dataset_name}: Loss')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(eps, [h['train_acc']*100 for h in history], 'b-o', label='Train', ms=3)
    axes[1].plot(eps, [h['test_acc']*100 for h in history], 'r-s', label='Test', ms=3)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title(f'{dataset_name}: Accuracy')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'training_{dataset_name}.png'), dpi=150)
    plt.close()

    # Confusion matrix
    cm = compute_confusion(model, test_loader, num_classes)
    if dataset_name == 'SignLanguage':
        labels = [chr(65+i) for i in range(26)]  # A-Z
        labels[9] = 'J*'   # excluded
        labels[25] = 'Z*'  # excluded
    elif dataset_name == 'CIFAR10':
        labels = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                  'dog', 'frog', 'horse', 'ship', 'truck']
    else:
        labels = [str(i) for i in range(num_classes)]

    plot_confusion(cm, f'{dataset_name}: Confusion Matrix',
                   os.path.join(out_dir, f'confusion_{dataset_name}.png'),
                   labels=labels)

    # Sample predictions
    fig, axes_s = plt.subplots(2, 5, figsize=(12, 5))
    for i, ax in enumerate(axes_s.flat):
        if i >= len(test_x):
            break
        x_sample = test_x[i:i+1]
        out = model.forward(x_sample)
        pred = np.argmax(out)
        actual = np.argmax(test_y[i])

        if x_sample.shape[1] == 1:
            ax.imshow(x_sample[0, 0], cmap='gray')
        else:
            ax.imshow(x_sample[0].transpose(1, 2, 0))

        ax.set_title(f'P:{labels[pred]} T:{labels[actual]}', fontsize=8)
        ax.axis('off')
    plt.suptitle(f'{dataset_name}: Sample Predictions')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'samples_{dataset_name}.png'), dpi=150)
    plt.close()

    print(f"\nFinal test accuracy: {history[-1]['test_acc']*100:.2f}%")
    print(f"Plots saved to {out_dir}/")
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='sign',
                        choices=['sign', 'cifar10', 'both'])
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)

    datasets_to_run = []
    if args.dataset in ('sign', 'both'):
        datasets_to_run.append('sign')
    if args.dataset in ('cifar10', 'both'):
        datasets_to_run.append('cifar10')

    for ds in datasets_to_run:
        if ds == 'sign':
            train_x, train_y, test_x, test_y, nc = load_sign_language()
            model = build_sign_cnn(nc)
            train_and_evaluate('SignLanguage', train_x, train_y,
                             test_x, test_y, nc, model,
                             lr=args.lr, batch_size=args.batch_size,
                             epochs=args.epochs)
        elif ds == 'cifar10':
            train_x, train_y, test_x, test_y, nc = load_cifar10()
            model = build_cifar_cnn(nc)
            train_and_evaluate('CIFAR10', train_x, train_y,
                             test_x, test_y, nc, model,
                             lr=args.lr, batch_size=args.batch_size,
                             epochs=args.epochs)


if __name__ == '__main__':
    main()
