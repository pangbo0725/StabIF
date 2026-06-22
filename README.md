# StabIF

StabIF is an unsupervised structure-guided framework for predicting mutation-induced protein stability changes. It adapts a structure-conditioned inverse folding model with LoRA-based parameter-efficient fine-tuning and uses adapter scaling during inference to balance pretrained structural priors with mutation-scoring signals.

For a single-point mutation, StabIF masks the mutation position and compares the log-probabilities of the mutant and wild-type residues under the same backbone context:

```text
S(m) = log P(a_mut | X, S_masked) - log P(a_wt | X, S_masked)
```

## Repository Layout

```text
.
├── scripts/                         # LoRA training and benchmark evaluation scripts
├── figures/                         # Final paper figures
├── configs/example.env              # Example local path configuration
├── run_train_lora.sh                # LoRA fine-tuning entry point
├── run_lora_scale_grid.sh           # Adapter-scale grid evaluation
├── run_test_s2648_af_scaled056.sh   # S2648 AlphaFold evaluation
├── run_test_s2648_rcsb_scaled056.sh # S2648 RCSB evaluation
├── run_test_ssym_scaled056.sh       # SSYM evaluation
├── run_test_mega_scaled056.sh       # MegaTest evaluation
└── requirements.txt
```

## Data and Checkpoints

Large datasets, PDB files, cached tensors, and model checkpoints are not tracked by Git. Prepare them locally and point the scripts to them through environment variables.

Expected external inputs include:

- ProteinMPNN source code and soluble pretrained weights
- StabIF LoRA checkpoint, optionally the scale-calibrated checkpoint
- Training structure list for LoRA fine-tuning
- Benchmark CSV files for S669, S2648, MegaTest, and SSYM
- Corresponding PDB or AlphaFold structure directories

## Installation

Create a Python environment and install dependencies:

```bash
pip install -r requirements.txt
```

Install PyTorch according to your CUDA version if the default wheel is not suitable for your GPU environment.

## Configuration

Copy the example configuration and edit paths for your machine:

```bash
cp configs/example.env configs/local.env
```

The scripts load `configs/local.env` automatically when using the provided `run_*.sh` wrappers. You can also export variables manually before running a Python script.

Important variables include:

```bash
PROTEINMPNN_REPO_PATH=external/ProteinMPNN/ProteinMPNN
PROTEINMPNN_WEIGHTS=external/ProteinMPNN/ProteinMPNN/soluble_model_weights/v_48_020.pt
STABIF_LORA_CKPT=checkpoints/ckpt_mpnn_lora_pure_epoch_6.pth
STABIF_SCALED_CKPT=checkpoints/ckpt_mpnn_lora_pure_epoch_6_scale_0.56.pth
OUTPUT_DIR=outputs
```

## Example Usage

Run LoRA fine-tuning:

```bash
bash run_train_lora.sh
```

Evaluate adapter scaling:

```bash
bash run_lora_scale_grid.sh
```

Evaluate the scaled StabIF checkpoint:

```bash
bash run_test_s2648_af_scaled056.sh
bash run_test_s2648_rcsb_scaled056.sh
bash run_test_ssym_scaled056.sh
bash run_test_mega_scaled056.sh
```

## Notes

The released scripts are configured for reproducibility and reuse, but benchmark data and pretrained weights must be prepared separately because of size and licensing constraints. All local data, checkpoints, generated predictions, and caches are excluded by `.gitignore`.

## Citation

If you use this repository, please cite the corresponding StabIF manuscript.
