"""
Homework 3: Convolutional Networks and Deep Learning - Experiments
Runs four investigations on both Sign Language MNIST and CIFAR-10:
  1. Filter count (number of filters per conv layer)
  2. Network depth (2, 3, 4 conv layers)
  3. Fully connected layer size (32, 64, 128, 256)
  4. Learning rate sweep (0.001, 0.005, 0.01, 0.05)

Usage:
  python3 run_cnn_experiments.py                    # run all
  python3 run_cnn_experiments.py --exp 1             # run just experiment 1
  python3 run_cnn_experiments.py --dataset cifar10   # run on CIFAR-10 only
  python3 run_cnn_experiments.py --epochs 5          # quick test with fewer epochs

Place this in your Mini-Torch root directory.
"""

import os
import sys
import time
import csv
import pickle
import argparse
import json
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
# Data Loading (reused from train_cnn.py)
# ====================================================================

def one_hot(labels, num_classes):
    encoded = np.zeros((len(labels), num_classes), dtype=np.float32)
    encoded[np.arange(len(labels)), labels] = 1.0
    return encoded


def load_sign_language(data_dir='dataset/sign'):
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

    num_classes = 26
    train_y = one_hot(train_labels, num_classes)
    test_y = one_hot(test_labels, num_classes)
    print(f"  Train: {train_x.shape}, Test: {test_x.shape}, Classes: {num_classes}")
    return train_x, train_y, test_x, test_y, num_classes


def load_cifar10(data_dir='dataset/cifar10'):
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


def compute_flatten_size(in_channels, img_size, conv_filters, kernel_size=3, pool_size=2):
    """
    Compute the flatten dimension by tracing spatial dimensions through
    conv and pool layers. Each entry in conv_filters is (out_channels, use_pool).
    """
    h = img_size
    for out_ch, use_pool in conv_filters:
        h = h - kernel_size + 1       # conv reduces spatial dim
        if use_pool:
            h = h // pool_size         # pool halves it
    last_channels = conv_filters[-1][0]
    return last_channels * h * h


def build_cnn(in_channels, img_size, conv_filters, fc_hidden, num_classes,
              kernel_size=3, pool_size=2, seed=42):
    """
    Build a CNN from a specification.

    Args:
        in_channels: 1 for grayscale, 3 for RGB
        img_size: spatial dimension (28 or 32)
        conv_filters: list of (out_channels, use_pool_after) tuples
            e.g. [(8, True), (16, True)] = two conv layers, pool after each
        fc_hidden: number of neurons in the hidden FC layer
        num_classes: output classes
    Returns:
        Sequential model
    """
    np.random.seed(seed)
    layers = []
    ch_in = in_channels

    for out_ch, use_pool in conv_filters:
        layers.append(Conv2d(ch_in, out_ch, kernel_size))
        layers.append(ReLU())
        if use_pool:
            layers.append(MaxPool2d(pool_size))
        ch_in = out_ch

    layers.append(Flatten())
    flat_size = compute_flatten_size(in_channels, img_size, conv_filters,
                                     kernel_size, pool_size)
    layers.append(Linear(flat_size, fc_hidden))
    layers.append(ReLU())
    layers.append(Linear(fc_hidden, num_classes))
    layers.append(Softmax())

    return Sequential(layers)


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


def run_config(label, model, train_x, train_y, test_x, test_y,
               lr=0.01, bs=32, epochs=10):
    """Train a model and return its history dict."""
    loss_fn = CrossEntropyLoss()
    optimizer = SGD([model], lr=lr)
    train_loader = DataLoader(ArrayDataset(train_x, train_y),
                              batch_size=bs, shuffle=True)
    test_loader = DataLoader(ArrayDataset(test_x, test_y),
                             batch_size=bs, shuffle=False)

    history = []
    t0 = time.time()
    for ep in range(epochs):
        ep_t0 = time.time()
        tl = train_one_epoch(model, train_loader, loss_fn, optimizer)
        _, ta = evaluate(model, train_loader, loss_fn)
        vl, va = evaluate(model, test_loader, loss_fn)
        ep_time = time.time() - ep_t0
        history.append({'ep': ep+1, 'tl': tl, 'ta': ta, 'vl': vl, 'va': va,
                        'et': ep_time})
        print(f"    Epoch {ep+1}/{epochs} | train={ta:.4f} test={va:.4f} | {ep_time:.1f}s")

    total_time = time.time() - t0
    final_acc = history[-1]['va']
    print(f"    -> Final test acc: {final_acc*100:.2f}% ({total_time:.0f}s total)")
    return {'label': label, 'history': history, 'time': total_time,
            'final_acc': final_acc}


# ====================================================================
# Plotting Helpers
# ====================================================================

COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

def plot_comparison(results, dataset_name, exp_name, exp_title, out_dir):
    """Plot test accuracy curves + final accuracy bar chart."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for i, r in enumerate(results):
        color = COLORS[i % len(COLORS)]
        epochs = [h['ep'] for h in r['history']]
        axes[0].plot(epochs, [h['va']*100 for h in r['history']],
                     '-o', color=color, label=r['label'], markersize=3)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Test Accuracy (%)')
    axes[0].set_title(f'{dataset_name}: {exp_title}')
    axes[0].legend(fontsize=8)
    axes[0].grid(True)

    labels = [r['label'] for r in results]
    accs = [r['final_acc']*100 for r in results]
    bars = axes[1].bar(labels, accs, color=[COLORS[i % len(COLORS)]
                       for i in range(len(results))])
    axes[1].set_ylabel('Final Test Accuracy (%)')
    axes[1].set_title(f'{dataset_name}: Final Accuracy')
    axes[1].grid(True, axis='y')
    for bar, acc in zip(bars, accs):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                     f'{acc:.1f}%', ha='center', va='bottom', fontsize=8)
    plt.xticks(rotation=15, ha='right', fontsize=8)
    plt.tight_layout()
    filepath = os.path.join(out_dir, f'{exp_name}_{dataset_name}.png')
    plt.savefig(filepath, dpi=150)
    plt.close()
    print(f"  Plot saved: {filepath}")


def plot_loss_comparison(results, dataset_name, exp_name, exp_title, out_dir):
    """Plot train vs test loss for each config."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for i, r in enumerate(results):
        color = COLORS[i % len(COLORS)]
        epochs = [h['ep'] for h in r['history']]
        axes[0].plot(epochs, [h['tl'] for h in r['history']],
                     '-o', color=color, label=r['label'], markersize=3)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Training Loss')
    axes[0].set_title(f'{dataset_name}: Train Loss')
    axes[0].legend(fontsize=8)
    axes[0].grid(True)

    for i, r in enumerate(results):
        color = COLORS[i % len(COLORS)]
        epochs = [h['ep'] for h in r['history']]
        axes[1].plot(epochs, [h['vl'] for h in r['history']],
                     '-o', color=color, label=r['label'], markersize=3)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Test Loss')
    axes[1].set_title(f'{dataset_name}: Test Loss')
    axes[1].legend(fontsize=8)
    axes[1].grid(True)

    plt.tight_layout()
    filepath = os.path.join(out_dir, f'{exp_name}_loss_{dataset_name}.png')
    plt.savefig(filepath, dpi=150)
    plt.close()


# ====================================================================
# Dataset config helper
# ====================================================================

def get_dataset_params(dataset_name):
    """Return (in_channels, img_size) for a dataset."""
    if dataset_name == 'SignLanguage':
        return 1, 28
    else:  # CIFAR10
        return 3, 32


# ====================================================================
# Experiment 1: Filter Count
# ====================================================================

def exp1_filter_count(train_x, train_y, test_x, test_y, num_classes,
                      dataset_name, out_dir, epochs=10):
    print(f"\n{'='*60}")
    print(f"EXP 1: Filter Count ({dataset_name})")
    print(f"{'='*60}")

    in_ch, img_size = get_dataset_params(dataset_name)

    configs = {
        'Small (4,8)':   [(4, True), (8, True)],
        'Medium (8,16)':  [(8, True), (16, True)],
        'Large (16,32)':  [(16, True), (32, True)],
        'XLarge (32,64)': [(32, True), (64, True)],
    }

    results = []
    for label, conv_filters in configs.items():
        print(f"\n  Config: {label}")
        model = build_cnn(in_ch, img_size, conv_filters, fc_hidden=64,
                          num_classes=num_classes)
        r = run_config(label, model, train_x, train_y, test_x, test_y,
                       epochs=epochs)
        results.append(r)

    plot_comparison(results, dataset_name, 'exp1_filters', 'Filter Count', out_dir)
    plot_loss_comparison(results, dataset_name, 'exp1_filters', 'Filter Count', out_dir)
    return results


# ====================================================================
# Experiment 2: Network Depth
# ====================================================================

def exp2_depth(train_x, train_y, test_x, test_y, num_classes,
               dataset_name, out_dir, epochs=10):
    print(f"\n{'='*60}")
    print(f"EXP 2: Network Depth ({dataset_name})")
    print(f"{'='*60}")

    in_ch, img_size = get_dataset_params(dataset_name)

    # Architecture specs: (out_channels, pool_after?)
    # Pool strategically to keep spatial dims >= 1
    #
    # Sign Language (28x28):
    #   2 layers: 28->26->13->11->5   (pool after 1,2)   -> 16*5*5=400
    #   3 layers: 28->26->13->11->5->3 (pool after 1,2)  -> 32*3*3=288
    #   4 layers: 28->26->13->11->9->4->7 ... need care
    #
    # CIFAR-10 (32x32):
    #   2 layers: 32->30->15->13->6   (pool after 1,2)   -> 32*6*6=1152
    #   3 layers: 32->30->15->13->6->4 (pool after 1,2)  -> 32*4*4=512
    #   4 layers: 32->30->15->13->6->4->2 (pool 1,2)     -> 32*2*2=128

    configs = {
        '2 Conv': [(8, True), (16, True)],
        '3 Conv': [(8, True), (16, True), (32, False)],
        '4 Conv': [(8, True), (16, True), (32, False), (32, False)],
    }

    results = []
    for label, conv_filters in configs.items():
        print(f"\n  Config: {label}")
        flat_size = compute_flatten_size(in_ch, img_size, conv_filters)
        print(f"    Flatten size: {flat_size}")
        model = build_cnn(in_ch, img_size, conv_filters, fc_hidden=64,
                          num_classes=num_classes)
        r = run_config(label, model, train_x, train_y, test_x, test_y,
                       epochs=epochs)
        results.append(r)

    plot_comparison(results, dataset_name, 'exp2_depth', 'Network Depth', out_dir)
    plot_loss_comparison(results, dataset_name, 'exp2_depth', 'Network Depth', out_dir)
    return results


# ====================================================================
# Experiment 3: FC Layer Size
# ====================================================================

def exp3_fc_size(train_x, train_y, test_x, test_y, num_classes,
                 dataset_name, out_dir, epochs=10):
    print(f"\n{'='*60}")
    print(f"EXP 3: FC Layer Size ({dataset_name})")
    print(f"{'='*60}")

    in_ch, img_size = get_dataset_params(dataset_name)
    conv_filters = [(8, True), (16, True)]  # fixed conv architecture

    fc_sizes = [32, 64, 128, 256]
    results = []

    for fc in fc_sizes:
        label = f'FC={fc}'
        print(f"\n  Config: {label}")
        model = build_cnn(in_ch, img_size, conv_filters, fc_hidden=fc,
                          num_classes=num_classes)
        r = run_config(label, model, train_x, train_y, test_x, test_y,
                       epochs=epochs)
        results.append(r)

    plot_comparison(results, dataset_name, 'exp3_fc', 'FC Layer Size', out_dir)
    plot_loss_comparison(results, dataset_name, 'exp3_fc', 'FC Layer Size', out_dir)
    return results


# ====================================================================
# Experiment 4: Learning Rate Sweep
# ====================================================================

def exp4_learning_rate(train_x, train_y, test_x, test_y, num_classes,
                       dataset_name, out_dir, epochs=10):
    print(f"\n{'='*60}")
    print(f"EXP 4: Learning Rate Sweep ({dataset_name})")
    print(f"{'='*60}")

    in_ch, img_size = get_dataset_params(dataset_name)
    conv_filters = [(8, True), (16, True)]  # fixed conv architecture

    lrs = [0.001, 0.005, 0.01, 0.05]
    results = []

    for lr in lrs:
        label = f'lr={lr}'
        print(f"\n  Config: {label}")
        model = build_cnn(in_ch, img_size, conv_filters, fc_hidden=64,
                          num_classes=num_classes)
        r = run_config(label, model, train_x, train_y, test_x, test_y,
                       lr=lr, epochs=epochs)
        results.append(r)

    plot_comparison(results, dataset_name, 'exp4_lr', 'Learning Rate', out_dir)
    plot_loss_comparison(results, dataset_name, 'exp4_lr', 'Learning Rate', out_dir)
    return results


# ====================================================================
# Summary Table
# ====================================================================

def print_summary(all_results, out_dir):
    """Print and save a summary table of all experiments."""
    print(f"\n{'='*70}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*70}")
    print(f"{'Experiment':<15} {'Config':<18} {'Dataset':<14} {'Acc (%)':<10} {'Time (s)':<10}")
    print(f"{'-'*70}")

    summary_lines = []
    for exp_name, dataset_name, results in all_results:
        for r in results:
            line = (f"{exp_name:<15} {r['label']:<18} {dataset_name:<14} "
                    f"{r['final_acc']*100:<10.2f} {r['time']:<10.0f}")
            print(line)
            summary_lines.append(line)
        print()

    # Save summary to file
    with open(os.path.join(out_dir, 'experiment_summary.txt'), 'w') as f:
        f.write("EXPERIMENT SUMMARY\n")
        f.write(f"{'='*70}\n")
        f.write(f"{'Experiment':<15} {'Config':<18} {'Dataset':<14} "
                f"{'Acc (%)':<10} {'Time (s)':<10}\n")
        f.write(f"{'-'*70}\n")
        for line in summary_lines:
            f.write(line + '\n')


# ====================================================================
# Main
# ====================================================================

def main():
    parser = argparse.ArgumentParser(description='HW3 CNN Experiments')
    parser.add_argument('--exp', type=int, default=0,
                        help='Run specific experiment (1-4), 0=all')
    parser.add_argument('--dataset', type=str, default='both',
                        choices=['sign', 'cifar10', 'both'])
    parser.add_argument('--epochs', type=int, default=10,
                        help='Epochs per experiment config')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    out_dir = 'results/experiments'
    os.makedirs(out_dir, exist_ok=True)

    # Determine which datasets to run
    datasets_to_run = []
    if args.dataset in ('sign', 'both'):
        datasets_to_run.append('sign')
    if args.dataset in ('cifar10', 'both'):
        datasets_to_run.append('cifar10')

    all_results = []  # for summary table

    for ds in datasets_to_run:
        if ds == 'sign':
            train_x, train_y, test_x, test_y, nc = load_sign_language()
            ds_name = 'SignLanguage'
        else:
            train_x, train_y, test_x, test_y, nc = load_cifar10()
            ds_name = 'CIFAR10'

        print(f"\n{'#'*60}")
        print(f"  DATASET: {ds_name}")
        print(f"{'#'*60}")

        experiments = {
            1: ('Filters', exp1_filter_count),
            2: ('Depth', exp2_depth),
            3: ('FC Size', exp3_fc_size),
            4: ('LR', exp4_learning_rate),
        }

        exps_to_run = [args.exp] if args.exp > 0 else [1, 2, 3, 4]

        for exp_num in exps_to_run:
            exp_label, exp_fn = experiments[exp_num]
            np.random.seed(args.seed)
            results = exp_fn(train_x, train_y, test_x, test_y, nc,
                             ds_name, out_dir, epochs=args.epochs)
            all_results.append((exp_label, ds_name, results))

    print_summary(all_results, out_dir)
    print(f"\nAll plots saved to '{out_dir}/'")
    print("Done!")


if __name__ == '__main__':
    main()
