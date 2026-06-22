#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr


warnings.filterwarnings("ignore")

CUDA_DEVICE_INDEX = int(os.environ.get("CUDA_DEVICE_INDEX", "0"))
if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is not available; refusing to run this evaluation on CPU. "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}"
    )
if CUDA_DEVICE_INDEX >= torch.cuda.device_count():
    raise RuntimeError(
        f"CUDA_DEVICE_INDEX={CUDA_DEVICE_INDEX} is out of range for "
        f"{torch.cuda.device_count()} visible CUDA device(s)."
    )
torch.cuda.set_device(CUDA_DEVICE_INDEX)
DEVICE = torch.device(f"cuda:{CUDA_DEVICE_INDEX}")

REPO_ROOT = Path(__file__).resolve().parents[1]
MPNN_REPO_PATH = os.environ.get(
    "PROTEINMPNN_REPO_PATH",
    str(REPO_ROOT / "external" / "ProteinMPNN" / "ProteinMPNN"),
)
MODEL_WEIGHTS_PATH = os.environ.get(
    "PROTEINMPNN_WEIGHTS",
    str(Path(MPNN_REPO_PATH) / "soluble_model_weights" / "v_48_020.pt"),
)
TRAINED_CKPT_PATH = os.environ.get(
    "STABIF_LORA_CKPT",
    str(REPO_ROOT / "checkpoints" / "ckpt_mpnn_lora_pure_epoch_6.pth"),
)

S669_CACHE_PATH = os.environ.get(
    "S669_CACHE_PATH",
    str(REPO_ROOT / "outputs" / "cache" / "s669_eval_cache_v3_mapping.pt"),
)
S2648_CACHE_PATH = os.environ.get(
    "S2648_AF_CACHE_PATH",
    str(REPO_ROOT / "outputs" / "cache" / "s2648_eval_cache_af_mapping.pt"),
)
OUTPUT_DIR = os.environ.get(
    "OUTPUT_DIR",
    str(REPO_ROOT / "outputs" / "lora_scale_grid_epoch6"),
)
SUMMARY_CSV = os.path.join(OUTPUT_DIR, "lora_scale_grid_summary.csv")

LORA_RANK = 32
LORA_ALPHA = 32
REPEAT_NUM = int(os.environ.get("REPEAT_NUM", "10"))
INFER_BATCH_SIZE = int(os.environ.get("INFER_BATCH_SIZE", "8"))
SCALES = [
    float(x.strip())
    for x in os.environ.get("LORA_SCALES", "0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1").split(",")
    if x.strip()
]

if MPNN_REPO_PATH not in sys.path:
    sys.path.append(MPNN_REPO_PATH)

try:
    from protein_mpnn_utils import ProteinMPNN
except ImportError as exc:
    print(f"Import failed: {exc}")
    sys.exit(1)


class ScaledLoRALayer(nn.Module):
    def __init__(self, original_layer, rank=32, alpha=32, scale=1.0):
        super().__init__()
        self.original_layer = original_layer
        for param in self.original_layer.parameters():
            param.requires_grad = False
        self.scaling = alpha / rank
        self.adapter_scale = scale
        self.lora_A = nn.Parameter(torch.zeros(rank, original_layer.in_features))
        self.lora_B = nn.Parameter(torch.zeros(original_layer.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def set_adapter_scale(self, scale):
        self.adapter_scale = float(scale)

    def forward(self, x):
        original_out = self.original_layer(x)
        lora_out = (
            x.to(torch.float32)
            @ self.lora_A.to(torch.float32).T
            @ self.lora_B.to(torch.float32).T
        ) * self.scaling * self.adapter_scale
        return original_out + lora_out.to(original_out.dtype)


def inject_lora_recursive(module, rank, alpha):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            setattr(module, name, ScaledLoRALayer(child, rank, alpha))
        else:
            inject_lora_recursive(child, rank, alpha)


def inject_lora_mpnn(model, rank=32, alpha=32):
    for layer in model.encoder_layers:
        inject_lora_recursive(layer, rank, alpha)
    for layer in model.decoder_layers:
        inject_lora_recursive(layer, rank, alpha)
    if hasattr(model, "W_e") and isinstance(model.W_e, nn.Linear):
        model.W_e = ScaledLoRALayer(model.W_e, rank, alpha)
    if hasattr(model, "W_s") and isinstance(model.W_s, nn.Linear):
        model.W_s = ScaledLoRALayer(model.W_s, rank, alpha)
    if hasattr(model, "W_out") and isinstance(model.W_out, nn.Linear):
        model.W_out = ScaledLoRALayer(model.W_out, rank, alpha)
    if hasattr(model, "features"):
        inject_lora_recursive(model.features, rank, alpha)
    return model


class PureLoRAMPNN(nn.Module):
    def __init__(self, mpnn_model):
        super().__init__()
        self.mpnn = mpnn_model

    def forward(self, X, S, mask, chain_M, residue_idx, chain_enc, override_randn=None):
        randn = override_randn if override_randn is not None else torch.randn(chain_M.shape, device=X.device)
        return self.mpnn(X, S, mask, chain_M, residue_idx, chain_enc, randn, use_input_decoding_order=False)


def build_model():
    mpnn_model = ProteinMPNN(
        num_letters=21,
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        vocab=21,
        k_neighbors=48,
        augment_eps=0.0,
        dropout=0.1,
    ).to(DEVICE)
    base_ckpt = torch.load(MODEL_WEIGHTS_PATH, map_location=DEVICE)
    mpnn_model.load_state_dict(base_ckpt["model_state_dict"], strict=False)
    mpnn_model = inject_lora_mpnn(mpnn_model, rank=LORA_RANK, alpha=LORA_ALPHA)

    model = PureLoRAMPNN(mpnn_model).to(DEVICE)
    trained_ckpt = torch.load(TRAINED_CKPT_PATH, map_location=DEVICE)
    state_dict = trained_ckpt["model_state"] if "model_state" in trained_ckpt else trained_ckpt
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"loaded checkpoint: {TRAINED_CKPT_PATH}", flush=True)
    print(f"state_dict diagnostics: missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
    model.eval()
    return model


def set_adapter_scale(model, scale):
    for module in model.modules():
        if isinstance(module, ScaledLoRALayer):
            module.set_adapter_scale(scale)


def task_ddg(task):
    return float(task["exp_ddg"] if "exp_ddg" in task else task["ddg"])


def load_tasks():
    s669_tasks = torch.load(S669_CACHE_PATH, map_location="cpu")
    s2648_payload = torch.load(S2648_CACHE_PATH, map_location="cpu")
    s2648_tasks = s2648_payload["tasks"] if isinstance(s2648_payload, dict) else s2648_payload
    return {"s669": s669_tasks, "s2648_af": s2648_tasks}


def infer_one_task(model, task):
    deltas = []
    for _ in range(REPEAT_NUM):
        X = task["feat"]["X"].clone().to(DEVICE)
        mask = task["feat"]["mask"].clone().to(DEVICE)
        chain_enc = task["feat"]["chain_encoding_all"].clone().to(DEVICE)
        residue_idx = task["feat"]["residue_idx"].clone().to(DEVICE)
        S_input = task["S_wt"].clone().to(DEVICE)
        pos = int(task["pos"])
        wt_idx = int(task["wt_idx"])
        mut_idx = int(task["mut_idx"])
        chain_M = torch.zeros_like(mask)
        chain_M[0, pos] = 1.0
        S_input[0, pos] = 20
        with torch.no_grad():
            eval_randn = torch.randn(chain_M.shape, device=DEVICE)
            eval_randn[0, pos] = 10000.0
            log_probs = model(X, S_input, mask, chain_M, residue_idx, chain_enc, override_randn=eval_randn)
            deltas.append((log_probs[0, pos, mut_idx] - log_probs[0, pos, wt_idx]).item())
    return float(np.mean(deltas))


def infer_batch(model, batch_tasks):
    batch_size = len(batch_tasks)
    X = torch.cat([task["feat"]["X"].clone() for task in batch_tasks], dim=0).to(DEVICE)
    mask = torch.cat([task["feat"]["mask"].clone() for task in batch_tasks], dim=0).to(DEVICE)
    chain_enc = torch.cat([task["feat"]["chain_encoding_all"].clone() for task in batch_tasks], dim=0).to(DEVICE)
    residue_idx = torch.cat([task["feat"]["residue_idx"].clone() for task in batch_tasks], dim=0).to(DEVICE)
    S_input = torch.cat([task["S_wt"].clone() for task in batch_tasks], dim=0).to(DEVICE)
    pos = torch.tensor([task["pos"] for task in batch_tasks], dtype=torch.long, device=DEVICE)
    wt_idx = torch.tensor([task["wt_idx"] for task in batch_tasks], dtype=torch.long, device=DEVICE)
    mut_idx = torch.tensor([task["mut_idx"] for task in batch_tasks], dtype=torch.long, device=DEVICE)
    row_idx = torch.arange(batch_size, device=DEVICE)

    chain_M = torch.zeros_like(mask)
    chain_M[row_idx, pos] = 1.0
    S_input[row_idx, pos] = 20

    X = X.repeat_interleave(REPEAT_NUM, dim=0).contiguous()
    mask = mask.repeat_interleave(REPEAT_NUM, dim=0).contiguous()
    chain_M = chain_M.repeat_interleave(REPEAT_NUM, dim=0).contiguous()
    residue_idx = residue_idx.repeat_interleave(REPEAT_NUM, dim=0).contiguous()
    chain_enc = chain_enc.repeat_interleave(REPEAT_NUM, dim=0).contiguous()
    S_input = S_input.repeat_interleave(REPEAT_NUM, dim=0).contiguous()
    pos_rep = pos.repeat_interleave(REPEAT_NUM)
    wt_rep = wt_idx.repeat_interleave(REPEAT_NUM)
    mut_rep = mut_idx.repeat_interleave(REPEAT_NUM)

    with torch.no_grad():
        eval_randn = torch.randn(chain_M.shape, device=DEVICE)
        eval_randn[torch.arange(batch_size * REPEAT_NUM, device=DEVICE), pos_rep] = 10000.0
        log_probs = model(X, S_input, mask, chain_M, residue_idx, chain_enc, override_randn=eval_randn)
        flat_idx = torch.arange(batch_size * REPEAT_NUM, device=DEVICE)
        deltas = log_probs[flat_idx, pos_rep, mut_rep] - log_probs[flat_idx, pos_rep, wt_rep]
        return deltas.view(batch_size, REPEAT_NUM).mean(dim=1).detach().cpu().tolist()


def evaluate_tasks(model, tasks, dataset_name):
    records = []
    length_to_tasks = {}
    for task in tasks:
        length_to_tasks.setdefault(int(task["S_wt"].shape[1]), []).append(task)

    done = 0
    total = len(tasks)
    for seq_len, same_len_tasks in sorted(length_to_tasks.items()):
        batch_size = 1 if seq_len >= 1500 else min(INFER_BATCH_SIZE, 2 if seq_len >= 1000 else INFER_BATCH_SIZE)
        start = 0
        while start < len(same_len_tasks):
            batch_tasks = same_len_tasks[start:start + batch_size]
            try:
                if seq_len >= 2000:
                    scores = [infer_one_task(model, task) for task in batch_tasks]
                else:
                    scores = infer_batch(model, batch_tasks)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch_size > 1:
                    batch_size = max(1, batch_size // 2)
                    print(f"{dataset_name}: OOM seq_len={seq_len}, retry batch_size={batch_size}", flush=True)
                    continue
                scores = [infer_one_task(model, batch_tasks[0])]
            for task, score in zip(batch_tasks, scores):
                records.append({"exp_ddg": task_ddg(task), "mpnn_score": float(score)})
            done += len(batch_tasks)
            start += len(batch_tasks)
            if done % 512 == 0 or done == total:
                print(f"{dataset_name}: {done}/{total}", flush=True)

    df = pd.DataFrame(records)
    pearson, _ = pearsonr(df["mpnn_score"], df["exp_ddg"])
    spearman, _ = spearmanr(df["mpnn_score"], df["exp_ddg"])
    return {
        "samples": len(df),
        "pearson": float(pearson),
        "spearman": float(spearman),
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)
    print(f"device={DEVICE}; visible={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    print(f"scales={SCALES}", flush=True)
    model = build_model()
    tasks_by_dataset = load_tasks()

    rows = []
    for scale in SCALES:
        print(f"\n=== evaluating adapter scale {scale:.3f} ===", flush=True)
        set_adapter_scale(model, scale)
        row = {"scale": scale}
        for dataset_name, tasks in tasks_by_dataset.items():
            metrics = evaluate_tasks(model, tasks, dataset_name)
            row[f"{dataset_name}_samples"] = metrics["samples"]
            row[f"{dataset_name}_pearson"] = metrics["pearson"]
            row[f"{dataset_name}_spearman"] = metrics["spearman"]
            print(
                f"{dataset_name}: Pearson={metrics['pearson']:.4f} "
                f"Spearman={metrics['spearman']:.4f} N={metrics['samples']}",
                flush=True,
            )
        rows.append(row)
        pd.DataFrame(rows).to_csv(SUMMARY_CSV, index=False)

    summary = pd.DataFrame(rows)
    print("\nSummary:", flush=True)
    print(summary.to_string(index=False), flush=True)
    print(f"saved: {SUMMARY_CSV}", flush=True)


if __name__ == "__main__":
    main()
