import numpy as np
from DataLoader import DataLoader
from Conv2d import Conv2d

# --- Test 1: DataLoader shape check ---
print("=== DataLoader Shape Check ===")

# Simulate a CIFAR-10-like dataset
class FakeDataset:
    def __init__(self, n, shape, num_classes):
        self.x = np.random.randn(n, *shape).astype(np.float32)
        self.y = np.eye(num_classes)[np.random.randint(0, num_classes, n)]
    def __len__(self):
        return len(self.x)
    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

# CIFAR-10: 3-channel 32x32
cifar_ds = FakeDataset(20, (3, 32, 32), 10)
cifar_dl = DataLoader(cifar_ds, batch_size=4, shuffle=False)
bx, by = next(iter(cifar_dl))
print(f"CIFAR batch_x shape: {bx.shape}  (expect (4, 3, 32, 32))")
print(f"CIFAR batch_y shape: {by.shape}  (expect (4, 10))")
assert bx.shape == (4, 3, 32, 32), f"WRONG: got {bx.shape}"

# Sign Language: flat 784
sl_ds = FakeDataset(20, (784,), 24)
sl_dl = DataLoader(sl_ds, batch_size=4, shuffle=False)
bx, by = next(iter(sl_dl))
print(f"SignLang batch_x shape: {bx.shape}  (expect (4, 784))")
assert bx.shape == (4, 784), f"WRONG: got {bx.shape}"

print("DataLoader: PASS\n")

# --- Test 2: Conv2d forward shape check ---
print("=== Conv2d Forward Shape Check ===")
conv = Conv2d(in_channels=3, out_channels=8, kernel_size=3)

# 4D input (already correct shape)
x4d = np.random.randn(4, 3, 32, 32).astype(np.float32)
out = conv.forward(x4d)
print(f"4D input {x4d.shape} -> output {out.shape}  (expect (4, 8, 30, 30))")
assert out.shape == (4, 8, 30, 30)

# 2D input (flat vector, should reshape internally)
x2d = np.random.randn(4, 3*32*32).astype(np.float32)
out = conv.forward(x2d)
print(f"2D input {x2d.shape} -> output {out.shape}  (expect (4, 8, 30, 30))")
assert out.shape == (4, 8, 30, 30)

print("Conv2d forward: PASS\n")

# --- Test 3: Quick backward sanity ---
print("=== Conv2d Backward Shape Check ===")
x = np.random.randn(4, 3, 32, 32).astype(np.float32)
out = conv.forward(x)
grad = np.random.randn(*out.shape).astype(np.float32)
dx = conv.backward(grad)
print(f"dx shape: {dx.shape}  (expect (4, 3, 32, 32))")
print(f"dW shape: {conv.dW.shape}  (expect (8, 3, 3, 3))")
print(f"db shape: {conv.db.shape}  (expect (8,))")
assert dx.shape == x.shape
assert conv.dW.shape == conv.W.shape
print("Conv2d backward: PASS\n")

print("All checks passed! Safe to run full training.")
