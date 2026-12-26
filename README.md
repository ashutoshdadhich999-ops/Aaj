# EventTrace-XAI

**Causal, time-resolved explanations for spiking neural networks on real event-camera recordings.**

EventTrace-XAI is a research-quality portfolio project for trustworthy neuromorphic vision. It trains a compact leaky-integrate-and-fire (LIF) spiking neural network on the real **IBM DVS Gesture** event-camera dataset, then tests whether its explanations are *causal* rather than merely visually plausible.

The project is deliberately framed as a reproducible research prototype, not as a claim of a new state of the art. It is an original implementation and contains no copied research code.

## Why this is a useful PhD portfolio project

An event camera produces asynchronous events `(x, y, t, polarity)`, not RGB frames. Most saliency workflows discard timing or show a single heatmap. EventTrace-XAI keeps the temporal dimension and asks four safety-relevant questions for every prediction:

1. **Where** were the influential events?
2. **When** did they occur?
3. **Are they causal?** Removing the highest-ranked event groups should lower the chosen-class confidence faster than removing low-ranked groups.
4. **How early** can the model make the decision without the remaining events?

Its proposed analysis protocol is called **TRACE**: *Temporally Resolved Attribution with Causal Evidence*. TRACE combines path-integrated, signed event attribution with grouped deletion/insertion tests, local causal rank agreement, and an evidence-delay score. This is a concrete and defensible research extension: visual saliency is reported alongside falsifiable counterfactual tests.

## Real-world data

The default experiment uses IBM DVS Gesture: 11 hand/arm gesture classes recorded with a DVS128 event sensor, under three illumination settings. The split is subject-disjoint. `tonic` fetches the source dataset only after you explicitly run a data command; data are never committed to Git.

- IBM dataset paper: Amir et al., *A low power, fully event-based gesture recognition system*, 2017.
- Dataset loader: [Tonic DVS Gesture documentation](https://tonic.readthedocs.io/en/latest/generated/tonic.datasets.DVSGesture.html).

The repository is designed so a future extension can substitute a driving dataset such as DSEC without changing the TRACE explanation code.

## Repository layout

```text
src/event_trace_xai/
  data.py           # Tonic-backed event loading and deterministic voxelisation
  model.py          # surrogate-gradient LIF SNN
  attribution.py    # integrated event attribution + causal tests
  visualization.py  # self-contained PNG report generator
scripts/
  train.py          # training and checkpointing
  explain.py        # TRACE reports on held-out real recordings
tests/              # fast, offline correctness tests
```

## Quick start

Python 3.10+ is recommended. Install a CUDA-enabled PyTorch build appropriate to your machine first if you have an NVIDIA GPU; otherwise the standard CPU build works.

```bash
git clone https://github.com/YOUR-USERNAME/event-trace-xai.git
cd event-trace-xai
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -e ".[dev]"
pytest -q
```

### 1. Fetch and cache the real recordings

```bash
python scripts/prepare_dvsgesture.py --data-dir data/dvsgesture --cache-dir data/cache
```

This invokes the public Tonic loader. Dataset download time and access prompts are outside this repository's control. The cache contains compressed model-ready tensors and is ignored by Git.

### 2. Train the SNN

```bash
python scripts/train.py --cache-dir data/cache --run-dir runs/dvsgesture_baseline --epochs 40 --batch-size 16 --device cuda
```

Use `--device cpu` if CUDA is unavailable. A best-validation checkpoint, complete run configuration, metric history, and a confusion matrix are saved in `runs/dvsgesture_baseline/`.

For a Google Colab GPU workflow with interruption-safe resume and Google Drive persistence, see [`COLAB.md`](COLAB.md).

### 3. Create causal explanation reports

```bash
python scripts/explain.py --cache-dir data/cache --checkpoint runs/dvsgesture_baseline/best.pt --output-dir reports/dvsgesture_trace --num-samples 12 --device cuda
```

For each held-out recording, this writes:

- `sample_XXXX.png`: event density, signed TRACE attribution, temporal evidence profile, and deletion/insertion curves.
- `sample_XXXX.json`: prediction, confidence, evidence delay, event-retention threshold, causal AUCs, and causal-rank agreement.
- `summary.csv` and `summary.json`: aggregate, reviewable outcomes.

## Method details

### Input representation

Each raw event stream is converted into `T` equal-duration bins with two polarity channels. Spatial positions are downsampled to a configurable grid. This is deterministic and test-covered; no random augmentation is applied at evaluation time.

### Spiking classifier

The classifier uses convolutional current injection and leaky-integrate-and-fire cells. The forward spike is hard (`0/1`); the backward path uses a bounded fast-sigmoid surrogate gradient. Its state is reset for every sequence, which avoids accidental information leakage between samples.

### TRACE attribution

For a predicted class `c`, integrated gradients are evaluated along the path from an all-zero event tensor to the observed tensor:

```text
A = x * mean_k [ d f_c(alpha_k x) / d x ]
```

The result retains `[time, polarity, y, x]`, including positive and negative evidence. It is grouped into time × spatial blocks only for causal testing, never before the attribution is computed.

### Counterfactual validation

Groups ranked by `|A|` are progressively removed (deletion) or restored from an empty stream (insertion). The report includes normalized AUCs, confidence after retaining only the highest-ranked evidence, and Spearman agreement between the top saliency groups and their actual one-at-a-time confidence drops. High deletion impact, high insertion AUC, and positive rank agreement support a causal interpretation; they do not prove safety by themselves.

## Reproducibility and responsible reporting

- Seeds, package versions, device, data shape, and hyperparameters are saved with every checkpoint.
- Train/test cache manifests detect mismatched preprocessing settings.
- Tests cover event voxelisation, SNN forward/backward behaviour, causal masking boundaries, and report creation without downloading a dataset.
- No accuracy or explanation numbers are hard-coded in this README. Report real values obtained from your own run, along with seed and hardware.
- The data license and attribution requirements remain those of the source dataset. Do not upload raw recordings or derived cached tensors unless the dataset terms permit it.

## Suggested research narrative for an application

> I built EventTrace-XAI, a reproducible prototype for causal interpretation of an SNN trained on real asynchronous event-camera recordings. Rather than showing a static heatmap, it generates signed time-resolved attributions and validates them using event-group deletion/insertion and early-evidence measurements. The next research step I would investigate is whether the causal trace remains stable under illumination shifts, sensor noise, and deployment-oriented event sparsification.

## Citation

If this repository informs academic work, cite the dataset and this software using [`CITATION.cff`](CITATION.cff). Please do not represent this project as a peer-reviewed method before it has been independently evaluated.

## License

MIT for the original software in this repository. Dataset terms are separate.
