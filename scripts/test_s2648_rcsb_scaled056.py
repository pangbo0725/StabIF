#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate scale=0.56 LoRA ProteinMPNN on S2648 RCSB structures."""

import gzip
import math
import os
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score


warnings.filterwarnings("ignore")

CUDA_DEVICE_INDEX = int(os.environ.get("CUDA_DEVICE_INDEX", "0"))
if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is not available; refusing to run S2648 RCSB evaluation on CPU. "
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
    "STABIF_SCALED_CKPT",
    str(REPO_ROOT / "checkpoints" / "ckpt_mpnn_lora_pure_epoch_6_scale_0.56.pth"),
)

S2648_CSV = os.environ.get(
    "S2648_CSV",
    str(REPO_ROOT / "data" / "s2648_data.csv"),
)
S2648_PDB_DIR = os.environ.get(
    "S2648_PDB_DIR",
    str(REPO_ROOT / "data" / "s2648_PDBs"),
)
CACHE_PATH = os.environ.get(
    "S2648_RCSB_CACHE_PATH",
    str(REPO_ROOT / "outputs" / "cache" / "s2648_eval_cache_rcsb_scaled056.pt"),
)
PREDICTION_CSV = os.environ.get(
    "S2648_RCSB_PREDICTION_CSV",
    str(REPO_ROOT / "outputs" / "s2648_rcsb_epoch6_scale_0.56_predictions.csv"),
)
SUMMARY_CSV = os.environ.get(
    "S2648_RCSB_SUMMARY_CSV",
    str(REPO_ROOT / "outputs" / "evaluation_summary_Epoch6_scale_0.56_S2648_RCSB.csv"),
)

LORA_RANK = 32
LORA_ALPHA = 32
REPEAT_NUM = int(os.environ.get("REPEAT_NUM", "10"))
INFER_BATCH_SIZE = int(os.environ.get("INFER_BATCH_SIZE", "2"))
MAX_SAMPLES = int(os.environ.get("MAX_SAMPLES", "0"))
EVAL_SEED = int(os.environ.get("EVAL_SEED", "42"))

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INDEX = {aa: i for i, aa in enumerate(AA_ORDER)}
AA_3TO1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}

if MPNN_REPO_PATH not in sys.path:
    sys.path.append(MPNN_REPO_PATH)

try:
    from protein_mpnn_utils import ProteinMPNN, parse_PDB, tied_featurize
except ImportError as exc:
    print(f"Import failed: {exc}")
    sys.exit(1)


class LoRALayer(nn.Module):
    def __init__(self, original_layer, rank=32, alpha=32):
        super().__init__()
        self.original_layer = original_layer
        for param in self.original_layer.parameters():
            param.requires_grad = False
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.zeros(rank, original_layer.in_features))
        self.lora_B = nn.Parameter(torch.zeros(original_layer.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        original_out = self.original_layer(x)
        lora_out = (
            x.to(torch.float32)
            @ self.lora_A.to(torch.float32).T
            @ self.lora_B.to(torch.float32).T
        ) * self.scaling
        return original_out + lora_out.to(original_out.dtype)


def inject_lora_recursive(module, rank, alpha):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALayer(child, rank, alpha))
        else:
            inject_lora_recursive(child, rank, alpha)


def inject_lora_mpnn(model, rank=32, alpha=32):
    for layer in model.encoder_layers:
        inject_lora_recursive(layer, rank, alpha)
    for layer in model.decoder_layers:
        inject_lora_recursive(layer, rank, alpha)
    if hasattr(model, "W_e") and isinstance(model.W_e, nn.Linear):
        model.W_e = LoRALayer(model.W_e, rank, alpha)
    if hasattr(model, "W_s") and isinstance(model.W_s, nn.Linear):
        model.W_s = LoRALayer(model.W_s, rank, alpha)
    if hasattr(model, "W_out") and isinstance(model.W_out, nn.Linear):
        model.W_out = LoRALayer(model.W_out, rank, alpha)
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
    print(f"[{DEVICE}] loaded checkpoint: {TRAINED_CKPT_PATH}", flush=True)
    print(f"state_dict diagnostics: missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
    model.eval()
    return model


def find_pdb_file(pdb_id):
    pdb_id = str(pdb_id).strip().upper()
    for name in [f"{pdb_id}.pdb", f"{pdb_id.lower()}.pdb", f"{pdb_id}.pdb.gz", f"{pdb_id.lower()}.pdb.gz"]:
        path = os.path.join(S2648_PDB_DIR, name)
        if os.path.exists(path):
            return path
    return None


def extract_residue_order(pdb_path, chain_id):
    parse_path = pdb_path
    temp_pdb = None
    try:
        if pdb_path.endswith(".gz"):
            fd, temp_pdb = tempfile.mkstemp(suffix=".pdb")
            os.close(fd)
            with gzip.open(pdb_path, "rb") as f_in, open(temp_pdb, "wb") as f_out:
                f_out.write(f_in.read())
            parse_path = temp_pdb

        residues = []
        seen = set()
        with open(parse_path, "r") as handle:
            for line in handle:
                if not line.startswith("ATOM"):
                    continue
                if line[21].strip().upper() != str(chain_id).strip().upper():
                    continue
                hetflag = line[16].strip()
                res_name = line[17:20].strip().upper()
                resseq_text = line[22:26].strip()
                icode = line[26].strip()
                if res_name not in AA_3TO1 or hetflag:
                    continue
                try:
                    resseq = int(resseq_text)
                except ValueError:
                    continue
                key = (resseq, icode)
                if key in seen:
                    continue
                seen.add(key)
                residues.append({"resseq": resseq, "icode": icode, "aa": AA_3TO1[res_name]})
        return residues
    finally:
        if temp_pdb and os.path.exists(temp_pdb):
            os.remove(temp_pdb)


def load_rcsb_features(pdb_path, chain_id):
    pdb_dict_list = parse_PDB(pdb_path, ca_only=False)
    if not pdb_dict_list:
        return None, None, None
    target_pdb = pdb_dict_list[0]
    chains = [key.split("_")[-1] for key in target_pdb.keys() if key.startswith("seq_chain_")]
    if chain_id not in chains:
        return None, None, None
    out = tied_featurize([target_pdb], torch.device("cpu"), {target_pdb["name"]: ([], [chain_id])}, ca_only=False)
    X, S, mask, chain_M, chain_enc, residue_idx = out[0], out[1], out[2], out[4], out[5], out[12]
    feat = {
        "X": X,
        "mask": mask,
        "chain_M": chain_M,
        "residue_idx": residue_idx,
        "chain_encoding_all": chain_enc,
    }
    residues = extract_residue_order(pdb_path, chain_id)
    return feat, S, residues


def build_eval_cache(rebuild=False):
    if os.path.exists(CACHE_PATH) and not rebuild:
        print(f"loading cache: {CACHE_PATH}", flush=True)
        return torch.load(CACHE_PATH, map_location="cpu")

    df = pd.read_csv(S2648_CSV)
    df = df.dropna(subset=["pdb", "chain", "resseq", "wildtype", "mutation", "ddG"]).reset_index(drop=True)
    feature_cache = {}
    tasks = []
    stats = {
        "rows": len(df),
        "missing_pdb": 0,
        "parse_failed": 0,
        "missing_chain": 0,
        "bad_position": 0,
        "wt_mismatch": 0,
        "bad_amino_acid": 0,
        "success": 0,
    }

    for idx, row in df.iterrows():
        pdb_id = str(row["pdb"]).strip().upper()
        chain_id = str(row["chain"]).strip()
        pdb_path = find_pdb_file(pdb_id)
        if pdb_path is None:
            stats["missing_pdb"] += 1
            continue
        wt_aa = str(row["wildtype"]).strip().upper()
        mut_aa = str(row["mutation"]).strip().upper()
        wt_idx = AA_TO_INDEX.get(wt_aa)
        mut_idx = AA_TO_INDEX.get(mut_aa)
        if wt_idx is None or mut_idx is None:
            stats["bad_amino_acid"] += 1
            continue

        cache_key = (pdb_id, chain_id)
        if cache_key not in feature_cache:
            feat, S_wt, residues = load_rcsb_features(pdb_path, chain_id)
            if feat is None:
                stats["parse_failed"] += 1
                continue
            feature_cache[cache_key] = (feat, S_wt, residues)
        feat, S_wt, residues = feature_cache[cache_key]
        if not residues:
            stats["missing_chain"] += 1
            continue

        resseq = int(row["resseq"])
        matches = [i for i, res in enumerate(residues) if int(res["resseq"]) == resseq]
        if not matches:
            stats["bad_position"] += 1
            continue
        pos = matches[0]
        if pos >= int(S_wt.shape[1]):
            stats["bad_position"] += 1
            continue
        if int(S_wt[0, pos].item()) != wt_idx or residues[pos]["aa"] != wt_aa:
            stats["wt_mismatch"] += 1
            continue

        tasks.append({
            "pdb": pdb_id,
            "chain": chain_id,
            "mutation": f"{wt_aa}{resseq}{mut_aa}",
            "exp_ddg": float(row["ddG"]),
            "score_reference": float(row["score"]) if "score" in row and pd.notna(row["score"]) else np.nan,
            "feat": feat,
            "S_wt": S_wt,
            "pos": pos,
            "wt_idx": wt_idx,
            "mut_idx": mut_idx,
        })
        stats["success"] += 1
        if (idx + 1) % 250 == 0 or idx + 1 == len(df):
            print(f"cache progress: {idx + 1}/{len(df)} | valid={len(tasks)}", flush=True)

    payload = {"tasks": tasks, "stats": stats}
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    torch.save(payload, CACHE_PATH)
    print(f"saved cache: {CACHE_PATH}", flush=True)
    print(f"cache stats: {stats}", flush=True)
    return payload


def format_record(task, delta):
    return {
        "pdb": task["pdb"],
        "chain": task["chain"],
        "mutation": task["mutation"],
        "exp_ddg": task["exp_ddg"],
        "mpnn_score": float(delta),
        "reference_score": task.get("score_reference", np.nan),
        "pos": task["pos"],
    }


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
    return format_record(task, float(np.mean(deltas)))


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
        deltas = deltas.view(batch_size, REPEAT_NUM).mean(dim=1).detach().cpu().tolist()
    return [format_record(task, delta) for task, delta in zip(batch_tasks, deltas)]


def initial_batch_size(seq_len):
    if seq_len >= 1500:
        return 1
    if seq_len >= 1000:
        return min(INFER_BATCH_SIZE, 2)
    return max(1, INFER_BATCH_SIZE)


def run_batched_inference(model, tasks):
    records = []
    length_to_tasks = {}
    for task in tasks:
        length_to_tasks.setdefault(int(task["S_wt"].shape[1]), []).append(task)

    total = len(tasks)
    done = 0
    for seq_len, same_len_tasks in sorted(length_to_tasks.items()):
        current_batch_size = initial_batch_size(seq_len)
        start = 0
        print(f"seq_len={seq_len} | samples={len(same_len_tasks)} | batch_size={current_batch_size}", flush=True)
        while start < len(same_len_tasks):
            batch_tasks = same_len_tasks[start:start + current_batch_size]
            try:
                if seq_len >= 2000:
                    batch_records = [infer_one_task(model, task) for task in batch_tasks]
                else:
                    batch_records = infer_batch(model, batch_tasks)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if current_batch_size > 1:
                    current_batch_size = max(1, current_batch_size // 2)
                    print(f"OOM at seq_len={seq_len}; retrying batch_size={current_batch_size}", flush=True)
                    continue
                batch_records = [infer_one_task(model, batch_tasks[0])]

            records.extend(batch_records)
            start += len(batch_tasks)
            done += len(batch_tasks)
            if done % 128 == 0 or done == total:
                print(f"inference progress: {done}/{total}", flush=True)
    return pd.DataFrame(records)


def compute_metrics(res_df):
    y_true = (res_df["exp_ddg"].to_numpy() > 0).astype(int)
    y_score = res_df["mpnn_score"].to_numpy()
    y_pred = (y_score > 0).astype(int)
    pearson, _ = pearsonr(res_df["mpnn_score"], res_df["exp_ddg"])
    spearman, _ = spearmanr(res_df["mpnn_score"], res_df["exp_ddg"])
    return {
        "Dataset": "s2648_rcsb",
        "Samples": len(res_df),
        "Positives_DDG_gt_0": int(y_true.sum()),
        "Negatives_DDG_le_0": int((y_true == 0).sum()),
        "Spearman": round(spearman, 4),
        "Pearson": round(pearson, 4),
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "F1score": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "AUROC": round(roc_auc_score(y_true, y_score), 4) if len(np.unique(y_true)) == 2 else float("nan"),
        "AUPRC": round(average_precision_score(y_true, y_score), 4) if len(np.unique(y_true)) == 2 else float("nan"),
    }


def main():
    torch.manual_seed(EVAL_SEED)
    np.random.seed(EVAL_SEED)
    print("=" * 70, flush=True)
    print("Evaluate scale=0.56 LoRA ProteinMPNN on S2648 RCSB structures", flush=True)
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    print(f"torch logical device: {DEVICE}", flush=True)
    print(f"checkpoint: {TRAINED_CKPT_PATH}", flush=True)
    print(f"csv: {S2648_CSV}", flush=True)
    print(f"pdb dir: {S2648_PDB_DIR}", flush=True)
    print("=" * 70, flush=True)

    rebuild_cache = os.environ.get("REBUILD_CACHE", "0") == "1"
    payload = build_eval_cache(rebuild=rebuild_cache)
    tasks = payload["tasks"] if isinstance(payload, dict) else payload
    if MAX_SAMPLES > 0:
        tasks = tasks[:MAX_SAMPLES]
    if len(tasks) <= 1:
        raise RuntimeError("Not enough valid S2648 RCSB samples to evaluate.")

    model = build_model()
    res_df = run_batched_inference(model, tasks)
    if len(res_df) <= 1:
        raise RuntimeError("Inference produced too few predictions.")

    res_df["true_label_ddg_gt_0"] = (res_df["exp_ddg"] > 0).astype(int)
    res_df["pred_label_score_gt_0"] = (res_df["mpnn_score"] > 0).astype(int)
    os.makedirs(os.path.dirname(PREDICTION_CSV), exist_ok=True)
    os.makedirs(os.path.dirname(SUMMARY_CSV), exist_ok=True)
    res_df.to_csv(PREDICTION_CSV, index=False)
    summary_df = pd.DataFrame([compute_metrics(res_df)])
    summary_df.to_csv(SUMMARY_CSV, index=False)
    print("\n" + "=" * 70, flush=True)
    print("S2648 RCSB evaluation result", flush=True)
    print("=" * 70, flush=True)
    print(summary_df.to_string(index=False), flush=True)
    print(f"\npredictions: {PREDICTION_CSV}", flush=True)
    print(f"summary: {SUMMARY_CSV}", flush=True)


if __name__ == "__main__":
    main()
