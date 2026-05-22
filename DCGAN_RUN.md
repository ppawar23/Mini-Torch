# DCGAN — How to Run

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

For GPU training, also install the CuPy wheel matching your CUDA version, e.g.:

```bash
pip install cupy-cuda13x   # CUDA 13   (use cupy-cuda12x for CUDA 12)
```

## 2. Run the tests (gradient checks for every layer)

```bash
python -m unittest discover -s tests
```

## 3. Quick pipeline check (smoke test)

```bash
python dcgan.py --smoke
```

## 4. Train

CPU:

```bash
python dcgan.py --num-images 20000 --epochs 50 --batch-size 128 --sample-every 5
```

GPU (set the environment variable to use CuPy):

```bash
# Linux / macOS / Git Bash
MINITORCH_GPU=1 python dcgan.py --num-images 20000 --epochs 50 --batch-size 128 --sample-every 5

# Windows PowerShell
$env:MINITORCH_GPU=1; python dcgan.py --num-images 20000 --epochs 50 --batch-size 128 --sample-every 5
```

Outputs are written to `results/dcgan/`:
- `samples_epoch_###.png` — 5×5 grid from the fixed noise buffer, every 5 epochs
- `loss_curve.png`, `loss_history.csv` — training curves

Data directory defaults to
`dataset/CelebFaces/img_align_celeba/img_align_celeba`; override with `--data-dir`.
