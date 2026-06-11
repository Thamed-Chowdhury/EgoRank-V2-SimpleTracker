<div align="center">

# EgoRank V2 — SimpleTracker Version

### Instruction-Conditioned Residual Reranking for Ego-Vehicle Trajectory Prediction

**ADE @ 6 s = 2.377 m · FDE = 5.665 m · 0 % off-road** on the nuScenes v1.0-test split (150 scenes, top-1)

[![Dataset](https://img.shields.io/badge/dataset-nuScenes%20v1.0--test-blue)](https://www.nuscenes.org/)
[![Challenge](https://img.shields.io/badge/challenge-doScenes-green)](https://arxiv.org/abs/2412.05893)
[![Backbone](https://img.shields.io/badge/backbone-PGP-purple)](https://arxiv.org/abs/2106.15004)
[![Reproducible](https://img.shields.io/badge/inference-deterministic%20%2F%20bit--for--bit-success)]()

</div>

---

## 1. What is this?

**EgoRank V2** turns a strong, unconditioned lane-graph trajectory predictor (a PGP
backbone + a learnable *ranked-attention confidence head*, the "**EgoRank**" head) into
an **instruction-aware** predictor by adding a single lightweight component:

> a **zero-initialised text-residual** — a linear layer `text_proj: 768 → 160` that
> projects a Gemini embedding of the scene's natural-language driving instruction and
> **adds it to the aggregated scene encoding**, so the instruction conditions *both*
> trajectory generation *and* the ranking head at once.

Because the residual is **zero at initialisation**, the conditioned model starts
*bit-for-bit identical* to its unconditioned warm-start and can only improve as the
projection learns. Scenes with no instruction receive a zero embedding, so the residual
vanishes and the prediction is exactly the unconditioned one.

```
 doScenes instruction ──▶ Gemini embed (768-d) ──▶ text_proj (zero-init, 768→160) ──┐
                                                                                    ▼
 ego history + lane graph ──▶ PGP encoder ──▶ PGP aggregator ──▶ ( + ) ──▶ LVM generator (K=10)
                                                                                    │
                                                          EgoRank head (ranked attention)
                                                                                    │
                                                                          top-1 trajectory → CSV
```

The full write-up (architecture, figures, ablation) is in
[`docs/EgoRank_V2_Technical_Note.pdf`](docs/EgoRank_V2_Technical_Note.pdf).

---

## 2. Results

**nuScenes v1.0-test · 150 scenes · top-1 trajectory · no surrounding agents at inference**

| Metric | Value |
|---|---|
| **ADE @ 6 s** | **2.3773 m** |
| ADE @ 4 s | 1.3084 m |
| ADE @ 2 s | 0.5366 m |
| FDE @ 6 s | 5.6653 m |
| Miss rate | 0.767 |
| Speed error | 0.498 m/step |
| Avg heading error | 0.264 rad (15.1°) |
| Final heading error | 0.291 rad (16.7°) |
| Off-yaw | 0.153 rad (8.8°) |
| **Off-road rate** | **0.00 %** |

**How much do the instructions help?** We report the instruction-conditioning gain as
`ΔADE = ADE_without_language − ADE_EgoRankV2` — since ADE is an error, **positive ΔADE
means the instructions help**:

| Setting | ADE @ 6 s | FDE | Off-road | ΔADE @ 6 s |
|---|---|---|---|---|
| **EgoRank V2 (with language)** | **2.377 m** | **5.665 m** | 0.00 % | — |
| Zero-text ablation (no language)¹ | 2.587 m | 6.167 m | 0.00 % | **+0.210 m** |
| Unconditioned baseline (no instruction)² | 2.456 m | 5.786 m | 0.10 % | **+0.079 m** |

¹ *Zero-text ablation* = the **same** EgoRank V2 checkpoint re-run with the instruction
embedding replaced by an all-zero vector (the model runs blind to the instruction —
identical weights, so the difference isolates the language signal exactly).
² *Unconditioned baseline* = the original backbone checkpoint EgoRank V2 was
warm-started from (no text pathway at all).

The exact released submission and per-scene metrics are in
[`results/seed_21/`](results/seed_21/).

---

## 3. Repository layout

```
EgoRank-V2-SimpleTracker/
├── checkpoint/
│   └── best.tar                              # the instruction-conditioned model weights
├── code/PGP_ego/                             # source overlay (preserves PGP_ego/ relative paths)
│   ├── configs/pgp_ego_text_attn_residual.yml    # model + training config
│   ├── models/decoders/lvm_ranked_attn_text.py   # ★ the text-residual decoder (text_proj)
│   ├── models/decoders/lvm_ranked_richctx.py     #   EgoRank rich-context ranking head utils
│   ├── models/decoders/utils.py                  #   deterministic K-means (set_kmeans_seed)
│   ├── models/encoders/pgp_encoder.py            #   passes text_embedding through
│   ├── models/aggregators/pgp.py                 #   passes text_embedding through
│   ├── datasets/nuScenes/nuScenes_ego_graphs_text.py  # dataset that attaches embeddings
│   ├── train_eval/initialization.py              #   registers the new decoder + dataset
│   ├── train_eval/trainer.py                     #   training loop (freeze_except hook)
│   ├── embed_doscenes_gemini.py                  #   (re)generate the embedding cache
│   ├── run_doscenes_test_text_conditioned.py            # eval — with language (stochastic)
│   ├── run_doscenes_test_text_conditioned_no_language.py# eval — zero-text ablation
│   └── run_doscenes_test_text_conditioned_seeded.py     # ★ eval — deterministic (--seed)
├── embeddings/
│   └── doscenes_gemini_embeddings.pkl        # precomputed 768-d cache (no API key needed)
├── results/seed_21/                          # the released configuration's outputs
│   ├── submission.csv                        #   doScenes-format submission (150 scenes)
│   └── self_eval_metrics.json                #   aggregate + per-scene metrics
└── docs/EgoRank_V2_Technical_Note.pdf        # full technical note
```

---

## 4. Replication guide (step by step)

The files under `code/PGP_ego/` are an **overlay** on the PGP ego backbone repository —
they keep their relative paths, so a single copy drops them into place.

### 4.1 Environment

```bash
conda create -n egorank python=3.12 -y
conda activate egorank
pip install torch --index-url https://download.pytorch.org/whl/cu121   # PyTorch 2.x + CUDA
pip install nuscenes-devkit ray scikit-learn psutil pyyaml positional-encodings pyquaternion
# only needed if you want to REGENERATE the embedding cache (it is already included):
pip install google-genai
```

### 4.2 Get the base repository and overlay this code

```bash
git clone https://github.com/Thamed-Chowdhury/PGP-DSVT-attention_reranker
git clone https://github.com/Thamed-Chowdhury/EgoRank-V2-SimpleTracker
cp -r EgoRank-V2-SimpleTracker/code/PGP_ego/* PGP-DSVT-attention_reranker/PGP_ego/
cd PGP-DSVT-attention_reranker
```

### 4.3 Data

1. **nuScenes v1.0-test** metadata + keyframe blobs from
   [nuscenes.org/download](https://www.nuscenes.org/download) → unpack to `$TEST_ROOT`
   (so that `$TEST_ROOT/v1.0-test/` exists).
2. **HD map expansion** (`maps/expansion/`, `maps/basemap/`) — ship with the trainval
   release; copy them into `$TEST_ROOT/maps/` (city maps are identical across splits).
3. **doScenes annotations** — `git clone https://github.com/rossgreer/doScenes` →
   `$DOSCENES`.
4. **Preprocessing statistics** `stats.pickle` — produced by the base repo's trainval
   preprocessing (see its data guide) → `$STATS`.

### 4.4 Preprocess the test split (no surrounding agents)

The first run builds the no-agent test set into `$TEST_PREPROC` automatically — simply
omit `--skip_preprocess` in the command below. Subsequent runs can pass
`--skip_preprocess` to reuse it. Preprocessing 150 scenes takes ~5 min on one GPU.

### 4.5 Reproduce the released result (deterministic, bit-for-bit)

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8   # exact CuBLAS reproducibility

python PGP_ego/run_doscenes_test_text_conditioned_seeded.py \
  --config         PGP_ego/configs/pgp_ego_text_attn_residual.yml \
  --test_root      $TEST_ROOT \
  --trainval_stats $STATS \
  --test_preproc   $TEST_PREPROC \
  --checkpoint     ../EgoRank-V2-SimpleTracker/checkpoint/best.tar \
  --doscenes_repo  $DOSCENES \
  --text_emb_pkl   ../EgoRank-V2-SimpleTracker/embeddings/doscenes_gemini_embeddings.pkl \
  --seed 21 --out_dir out/egorank_v2 --batch_size 4
```

Expected console tail:

```
===== seed=21  ADE@6s = 2.3773  FDE = 5.6653 =====
```

`out/egorank_v2/submission.csv` and `self_eval_metrics.json` must match
[`results/seed_21/`](results/seed_21/) byte-for-byte. The script pins all three
randomness sources in PGP inference (latent `z`, categorical graph-traversal sampling,
K-means initialisation) and forces `num_workers=0` +
`torch.use_deterministic_algorithms`, so re-running with the same `--seed` always
reproduces the same ADE. The released configuration is `--seed 21`.

### 4.6 Zero-text ablation (no language)

```bash
python PGP_ego/run_doscenes_test_text_conditioned_no_language.py \
  --config         PGP_ego/configs/pgp_ego_text_attn_residual.yml \
  --test_root      $TEST_ROOT \
  --trainval_stats $STATS \
  --test_preproc   $TEST_PREPROC \
  --checkpoint     ../EgoRank-V2-SimpleTracker/checkpoint/best.tar \
  --doscenes_repo  $DOSCENES \
  --text_dim 768 \
  --out_dir out/egorank_v2_nolang --batch_size 4
```

Feeds an all-zero embedding to every scene → ADE@6s ≈ 2.587 m (this run keeps the
original stochastic inference, so expect small run-to-run variation).

### 4.7 (Optional) Regenerate the instruction embeddings

The cache in `embeddings/` covers 620 unique instructions (768-d,
`gemini-embedding-001`, L2-normalised) — **no API call is needed to reproduce**. To
rebuild it from scratch:

```bash
python PGP_ego/embed_doscenes_gemini.py \
  --ann_dir $DOSCENES/Annotations \
  --keys    Gemini_keys.txt \          # one Google AI Studio API key per line
  --out     doscenes_gemini_embeddings.pkl \
  --dim     768
```

### 4.8 (Optional) Retrain the model

EgoRank V2 is a full fine-tune (lr 2e-4, 50 epochs) warm-started from the unconditioned
backbone checkpoint, with `text_proj` as the only new (zero-init) parameter:

```bash
python PGP_ego/train.py -c PGP_ego/configs/pgp_ego_text_attn_residual.yml \
  -r $TRAINVAL -d $EGO_WINDOWS -o out/egorank_v2_train -n 50 \
  -w /path/to/unconditioned_backbone/best.tar --just-weights
```

(`$TRAINVAL` = nuScenes trainval root; `$EGO_WINDOWS` = the preprocessed ego training
windows from the base repo; `best.tar` is selected by lowest validation `top1_ade`.)

### Troubleshooting

| Symptom | Fix |
|---|---|
| ADE differs slightly between identical runs | Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` *before* launching; keep `--batch_size` unchanged |
| `KeyError: 'lvm_ranked_attn_text'` | Overlay step 4.2 missed `train_eval/initialization.py` (it registers the decoder) |
| Map errors during preprocessing | Copy `maps/expansion` + `maps/basemap` from the trainval release into `$TEST_ROOT/maps/` |
| Ray spawns too many workers / OOM | `ray` is initialised with physical-core count in `models/decoders/utils.py`; reduce `--batch_size` |

---

## 5. How it works (one paragraph)

The PGP encoder + policy aggregator produce a per-sample scene encoding
`a ∈ ℝ^{B×S×160}`. EgoRank V2 adds `text_proj(e)` — a zero-initialised linear map of the
768-d instruction embedding `e` — broadcast over the `S` traversal samples:
`ã = a + text_proj(e)`. The conditioned encoding `ã` feeds the latent-variable
trajectory generator and supplies the target-agent / lane-context slices that build the
ten **EgoRank** cluster tokens, which a small Transformer scores against one another. On
straight scenes the residual barely moves the ranking (short-horizon accuracy is
preserved); on turn / lane-change scenes it shifts the encoding so the EgoRank head
re-ranks the instructed mode above the straight-ahead default — improving the
end-of-horizon geometry while keeping every waypoint on-road.

---

## 6. References

This work builds directly on the following — please cite them alongside this repository:

- **PGP** — N. Deo, E. M. Wolff, O. Beijbom. *Multimodal trajectory prediction conditioned on lane-graph traversals.* CoRL 2021. [arXiv:2106.15004](https://arxiv.org/abs/2106.15004) · [official code](https://github.com/nachiket92/PGP)
- **SimpleTrack** — Z. Pang, Z. Li, N. Wang. *SimpleTrack: Understanding and rethinking 3D multi-object tracking.* ECCV 2022 Workshops. [arXiv:2111.09621](https://arxiv.org/abs/2111.09621)
- **BEVFusion** — Z. Liu et al. *BEVFusion: Multi-task multi-sensor fusion with unified bird's-eye view representation.* ICRA 2023. [arXiv:2205.13542](https://arxiv.org/abs/2205.13542)
- **nuScenes** — H. Caesar et al. *nuScenes: A multimodal dataset for autonomous driving.* CVPR 2020. [arXiv:1903.11027](https://arxiv.org/abs/1903.11027)
- **doScenes** — P. Roy et al. *doScenes: An autonomous driving dataset with natural language instruction for human interaction and vision-language navigation.* IEEE ITSC 2025. [arXiv:2412.05893](https://arxiv.org/abs/2412.05893)

*The "SimpleTracker" in the framework name records the lineage of the EgoRank model
family, whose surrounding-agent training histories are built from BEVFusion detections
associated across frames with SimpleTrack-style tracking; the configuration released
here is evaluated with no surrounding agents at inference.*

**Authors:** Md Thamed Bin Zaman Chowdhury, Muhammad Shahbaz, Shaurya Agarwal —
University of Central Florida.

**License:** [MIT](LICENSE)
