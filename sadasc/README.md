# SADASC 2027 five-Fog experiment

Run from the workspace root with Python 3.11. Install a matched PyTorch and torchvision build for the server GPU. The commands below use the CUDA 11.8 build. For GPUs that require newer CUDA support, install a compatible pair and update the two PyTorch pins together. [PyTorch wheel matrix](https://pytorch.org/get-started/previous-versions/)

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-sadasc.txt
python -m sadasc.run --device cuda --mode paired --data-root ./sadasc_data --download --output ./sadasc_runs/paired-seed42 --seed 42 --clients 10 --alpha 0.5 --rounds 25 --local-epochs 5 --batch-size 32 --lr 0.01 --tau 1 --permutations 20 --group-cut 0.10
```

For independent training, use `--mode end-to-end --output ./sadasc_runs/end-to-end-seed42` in the same command. That mode trains 23 trajectories with the default 20 shuffled permutations. Each trajectory maintains its own Cloud state and previous valid signatures. The runs share the same initial checkpoint, split manifest, and round-specific loader seeds. `--help` describes the options and `python -B -m sadasc.checks` runs synthetic checks.

## Dataset layout

| Fog | Path relative to `--data-root` | Source |
|---|---|---|
| MNIST | `mnist/MNIST/raw/` | torchvision train and test |
| USPS | `usps/usps.bz2`, `usps/usps.t.bz2` | torchvision train and test |
| SVHN | `svhn/` | torchvision train and test |
| MNIST-M | `mnistm/` | Prepare the official release as described below |
| EMNIST Digits | `emnist/EMNIST/raw/` | torchvision `digits` train and test |

`--download` populates the four torchvision datasets. For MNIST-M, obtain the authors’ release and place `mnist_m_train_labels.txt`, `mnist_m_test_labels.txt`, and image directories `mnist_m_train/` and `mnist_m_test/` directly in `sadasc_data/mnistm/`. IDs refer to zero-based label-list rows. Alternatively, supply `train.npz` and `test.npz` in that directory with `images` as uint8 NHWC RGB and `labels` as integer digit IDs. IDs then refer to array rows. [MNIST-M release](https://drive.google.com/file/d/0B_tExHiYS-0veklUZHFYT19KYjg/view) · [Ganin and Lempitsky](https://proceedings.mlr.press/v37/ganin15.html)

The runner reserves two distinct training-source probes per digit per client before allocating the remaining training-source IDs per digit by Dirichlet. Each client allocates 20% of its allocation to validation by default, with a minimum of one example. Within each digit, official test IDs are assigned using the same Fog-specific Dirichlet proportions. Probe coverage is mandatory. Train, validation, and test class counts are recorded per client so label skew and missing classes are visible. Splits with a sample shortfall fail before training.

## Protocol and outputs

- Each client computes both maps on its ordered probes and supplied target logits. Grad-CAM uses `conv2` and IG uses 50 Gauss–Legendre steps from zero. IG averages absolute channel attribution to one spatial map. Each explainer contributes 30 values in digit order, with mean, population standard deviation, and maximum per digit. An all-zero map contributes zeros. An all-zero or nonfinite signature is invalid.
- FuseExplain uses the cosine to the unweighted centroid of valid client signatures, entropy normalized by log 60, and cosine distance from the previous valid client signature. Missing current signatures receive zero raw scores. The shuffled control permutes the raw score vector, including those zeros, before clipping and sample weighting. Both arms fall back to sample weighting if their denominator is zero.
- In paired mode the complete-linkage groups stay fixed within a Fog round while candidates are evaluated. In end-to-end mode groups are recomputed from each trajectory's own client reports. Group accuracy pools official test examples belonging to group members. Accuracies and shares use fractions from zero to one.
- Loss CV uses population standard deviation divided by mean validation loss. The comparable subset uses CV at most 0.10. Fog summaries average per-round metrics. Cloud comparable summaries pool the held-out populations of qualifying Fogs within a round and average the resulting round metrics.

| Output in `--output` | Contents |
|---|---|
| `config.json` | Options, seed, package versions, and initial checkpoint identifier |
| `splits.json` | Official source split, sample IDs, class counts, and fixed probe targets |
| `rounds.jsonl` | One record per completed round and trajectory, with checkpoint identifiers, validation losses, scores, weights, fallbacks, groups, and Fog/Cloud held-out metrics |
| `summary.json` | Qualifying Fog rounds and all-round and qualifying metrics, including permutation means |
| `final_checkpoints.pt` | Final FedAvg reference in paired mode, or all final Cloud states in end-to-end mode |
