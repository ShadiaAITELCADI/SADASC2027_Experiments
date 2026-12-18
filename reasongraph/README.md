# ReasonGraph-FL

ReasonGraph-FL is the five-Fog experiment in the CLARITY-FL research framework.

## Revised ReasonGraph comparison

`python -m reasongraph.reason_run` runs one algorithm and seed in a fresh directory. The primary arms are `native`, `update`, and `attribution`. The main effect is attribution minus update, in percentage points. The earlier FuseExplain workflow below remains available through `python -m reasongraph.run`.

The default split gives each client 200 training, 50 validation, and 100 official held-out test examples, plus 20 training-source probes. A seeded per-client Dirichlet draw sets the class preferences shared by its training, validation, and test allocations. Sampling without replacement respects available class capacity. Optional probe audit banks add a second disjoint set of 20 examples. The benchmark uses all five domains. `--scenario style` and `--scenario shortcut` use one MNIST Fog and preassign clients 0–3 to the minority. Style shears digit strokes. Shortcut places a digit-coded patch at a fixed upper-left location for the minority and evaluates both the original patch and a cyclically relabeled patch on identical held-out IDs.

### Adapter contracts

| Algorithm | Shared contribution and native path |
|---|---|
| FedAvg | Full model delta. Native sample-weighted averaging equals archived uniform averaging with equal client budgets. |
| FedProx | Full model delta from SGD with the proximal penalty against the broadcast parameters. |
| FedPer | Classifier delta with client-local feature extractors. The archived FedPer driver shares the classifier. This is the repository's split, which reverses the convention of a private prediction head. Private features stay with their clients at evaluation and checkpointing. |
| FedMAML | First-order classifier query gradients. The adapter uses the archived local SGD and classifier-only adaptation stages. The archived Edge method returned `None` in the gradient slot. The adapter computes mean gradients on the separate validation query set and explains the same adapted model. The outer learning rate is applied once. |
| FedGA | Classifier states. The archived driver runs genetic search across classifiers at Cloud. The revised protocol applies the search within each Fog, followed by sample-weighted Cloud synchronization. The adapter uses inverse validation loss, tournament selection, scattered crossover, elite retention, and fitness-adaptive mutation, with a per-Fog seed and device. It uses a local implementation of the search, so this is a protocol adaptation of the archived PyGAD path. |
| FedGA-Meta | Classifier states at the Fog genetic intervention. The native or blended state undergoes classifier-only support adaptation and query evaluation. The archived query method returns the adapted state even though it collects gradients internally. Cloud applies the archived CORAL-style covariance correction and outer state delta to classifier weights and retains the broadcast biases. |

The genetic arms use one native search per Fog and reference round in paired mode. Outputs distinguish the native and unblended graph branch, including Fog-level held-out evaluation of the graph branch. Graph coefficients bound only the linear graph branch, while the genetic candidate itself is nonlinear.

### Graph definition

Each explainer contributes 90 spatial coordinates in class order. Each nonzero spatial map contributes its L1 mass fractions in nine disjoint grid cells. Grad-CAM and IG use the same images and target logits. A zero map contributes a zero grid, an all-zero signature is ineligible, and a nonfinite map invalidates the attribution signature. The optional legacy graph uses 60 mean/std/max coordinates from the same maps. The prediction-profile control has 100 coordinates, ten mean probabilities for each of ten target classes.

Primary graph arms use the intersection of valid update and attribution descriptors in the same order. Genetic update graphs use classifier state differences from the broadcast classifier. Cosine distances feed an RBF kernel `exp(-(distance/bandwidth)^2)`. Bandwidth is the median off-diagonal distance, using the median positive distance if the median is zero and positive distances exist. Identical descriptors or fewer than two eligible clients select the native candidate for that Fog. The optional noise audit records within-client and cross-client cosine distances and leaves bandwidth unchanged.

Neighborhood overlap is histogram intersection of the row-normalized off-diagonal neighbor distributions. Direct and neighborhood matrices have unit diagonal. The selected affinity is `(1-beta)*K + beta*B`. Degree is the selected affinity weighted by the eligible clients' sample shares. The capped normalization redistributes eligible mass in proportion to sample share divided by degree, fixing ineligible coefficients at their sample shares. The shuffled control permutes both axes of the attribution affinity among eligible clients, then recomputes neighborhoods and coefficients. Its replicates stay within a seed. `--beta 0` runs the direct-edge ablation.

### Commands

For QuickPod or another GPU host, use the GPU dependencies and official dataset layout below. These are the synthetic verification commands.

```bash
python -B -m reasongraph.reason_checks
python -B -m reasongraph.checks
python -B -m reasongraph.reason_run --algorithm fedavg --synthetic --device cpu --clients 3 --train-count 8 --test-count 3 --rounds 1 --local-epochs 1 --ga-generations 1 --batch-size 8 --output reasongraph_runs/reason-cpu-active-fedavg-s42
python -B -m reasongraph.reason_run --algorithm fedavg --synthetic --device cuda --clients 3 --train-count 8 --test-count 3 --rounds 2 --local-epochs 1 --batch-size 8 --permutations 1 --prediction --legacy-signature --probe-audit --save-matrices --output reasongraph_runs/reason-gpu-active-fedavg-s42
```

The two check suites and both synthetic commands above were executed locally. The CPU command was also run for the other five algorithms. Separate two-round CPU runs used `--clients 2 --blend 0` to verify native equality. Additional CUDA runs exercised independent FedAvg trajectories and both controlled scenarios on synthetic inputs. Each run records its exact invocation in `run.log`.

For a future real-data GPU pilot with the predefined minority, use a new directory per scenario.

```bash
python -m reasongraph.reason_run --algorithm fedavg --scenario shortcut --device cuda --rounds 2 --local-epochs 1 --download --output reasongraph_runs/reason-shortcut-fedavg-seed42
python -m reasongraph.reason_run --algorithm fedavg --scenario style --device cuda --rounds 2 --local-epochs 1 --download --output reasongraph_runs/reason-style-fedavg-seed42
```

For the future five-Fog benchmark, stage MNIST-M before launch and use a separate directory for each algorithm, seed, and mode.

```bash
for seed in 42 43 44; do
  for algorithm in fedavg fedprox fedper fedmaml fedga fedga-meta; do
    python -m reasongraph.reason_run --algorithm "$algorithm" --seed "$seed" --device cuda --mode paired --download --output "reasongraph_runs/reason-benchmark-$algorithm-s$seed-paired" || exit 1
  done
done
python -m reasongraph.reason_export reasongraph_runs/reason-benchmark-*-paired > reason_seed_summary.csv
```

For separate trajectories switch to `--mode end-to-end` and change the output suffix. Permuted trajectories run only when explicitly requested with `--permutations`.

| File | Contents |
|---|---|
| `config.json`, `splits.json` | Protocol, seed, dependencies, Git commit, official split IDs and class counts |
| `rounds.jsonl` | Candidate and broadcast checkpoint IDs, native lineage, per-Fog CV flags, metrics and diagnostics |
| `metrics.csv` | Sample counts, counts correct, fractional accuracy and mean loss by evaluation level and condition |
| `client_weights.csv` | Sample and graph coefficients, caps, raw scores, eligibility, fallback and linear contribution weights where defined |
| `graph_diagnostics.jsonl` | Graph ordering, distance and affinity summaries, bandwidth, and permutation IDs |
| `graph-*.npz` | Optional full graph matrices |
| `summary.json` | Final and pooled all-round results, qualifying subsets and within-seed paired differences |
| `native_reference.pt` or `final_checkpoints.pt` | Cloud state and client-local feature state for the relevant trajectories |
| `run.log` | Invocation, elapsed time, progress and errors |

## Earlier FuseExplain runner

Run from the workspace root with Python 3.11. Install a matched PyTorch and torchvision build for the server GPU. The commands below use the CUDA 11.8 build. For GPUs that require newer CUDA support, install a compatible pair and update the two PyTorch pins together. [PyTorch wheel matrix](https://pytorch.org/get-started/previous-versions/)

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-reasongraph.txt
python -m reasongraph.run --device cuda --mode paired --data-root ./sadasc_data --download --output ./reasongraph_runs/paired-seed42 --seed 42 --clients 10 --alpha 0.5 --rounds 25 --local-epochs 5 --batch-size 32 --lr 0.01 --tau 1 --permutations 20 --group-cut 0.10
```

For independent training, use `--mode end-to-end --output ./reasongraph_runs/end-to-end-seed42` in the same command. That mode trains 23 trajectories with the default 20 shuffled permutations. Each trajectory maintains its own Cloud state and previous valid signatures. The runs share the same initial checkpoint, split manifest, and round-specific loader seeds. `--help` describes the options and `python -B -m reasongraph.checks` runs synthetic checks.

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
