# Google Colab GPU: persistent and resumable workflow

Keep the whole repository, dataset cache, checkpoints, and reports in **Google Drive**. Files under `/content` disappear when a Colab runtime ends; files under `/content/drive/MyDrive` remain available for the next session.

Replace `YOUR-USERNAME` with your GitHub username after pushing this repository. Run the cells in order.

## 1. Mount Drive and clone once

```python
from google.colab import drive
from pathlib import Path

drive.mount("/content/drive")
PROJECT = Path("/content/drive/MyDrive/event-trace-xai")

if not PROJECT.exists():
    !git clone https://github.com/YOUR-USERNAME/event-trace-xai.git {PROJECT}

%cd /content/drive/MyDrive/event-trace-xai
```

If you have not pushed to GitHub yet, upload `event-trace-xai.zip` to Drive, unzip it into `MyDrive`, and then run `%cd /content/drive/MyDrive/event-trace-xai`.

## 2. Install only the missing project libraries

Colab already includes a CUDA-enabled PyTorch build. Do not replace it with a CPU-only build.

```python
%cd /content/drive/MyDrive/event-trace-xai
!pip -q install tonic tqdm matplotlib pytest ruff
!pip -q install -e . --no-deps
!nvidia-smi
```

## 3. Fetch and persist the real event-camera dataset

```python
%cd /content/drive/MyDrive/event-trace-xai
!python scripts/prepare_dvsgesture.py --data-dir data/dvsgesture --cache-dir data/cache
```

This is done once. Both raw downloads and cached tensors are stored in Drive. The source dataset's terms remain applicable.

## 4. Start training, or resume automatically after any interruption

Use this **same cell** every time. It detects `runs/dvsgesture_baseline/last.pt`; on the first run it starts fresh, and on later runs it resumes from the last fully completed epoch.

```python
%cd /content/drive/MyDrive/event-trace-xai

from pathlib import Path
import subprocess

RUN = Path("runs/dvsgesture_baseline")
command = [
    "python", "scripts/train.py",
    "--cache-dir", "data/cache",
    "--run-dir", str(RUN),
    "--epochs", "40",
    "--batch-size", "16",
    "--device", "cuda",
    "--num-workers", "2",
    "--seed", "2027",
]
if (RUN / "last.pt").exists():
    command.append("--resume")

print(" ".join(command))
subprocess.run(command, check=True)
```

Keep `--epochs`, model settings, seed, cache, and run directory identical when resuming. To begin an intentionally separate experiment, use a different `--run-dir`, for example `runs/dvsgesture_channels32`.

After every completed epoch the following are saved atomically in Drive:

- `last.pt`: exact continuation state (model, optimiser, scheduler, epoch, and metric history)
- `best.pt`: highest validation-accuracy model
- `metrics.csv`, `training_curves.png`, and `progress.json`
- `split_indices.json`: fixed train/validation split, so a resumed run cannot silently change validation samples

If Colab disconnects during an epoch, rerunning the cell restarts that one incomplete epoch; completed epochs are not repeated.

## 5. Generate individual causal reports, safely resumable

```python
%cd /content/drive/MyDrive/event-trace-xai
!python scripts/explain.py --cache-dir data/cache --checkpoint runs/dvsgesture_baseline/best.pt --output-dir reports/dvsgesture_trace --num-samples 12 --device cuda --resume
```

Each completed sample is saved immediately as `sample_XXXXX.png` plus `sample_XXXXX.json`; aggregate `summary.csv` and `summary.json` are refreshed after every sample. Re-running the command with `--resume` keeps valid completed reports and processes only missing ones.

## 6. Optional checks before publishing

```python
%cd /content/drive/MyDrive/event-trace-xai
!ruff check .
!pytest -q
```

## Important practical note

Colab can terminate without warning. The saved files make the run resumable, but they cannot preserve work from the single epoch or single explanation sample that was still in progress at termination. Rerun the same resume command to continue.
