#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
纯 3D 端到端打分测试 (ProteinMPNN + LoRA)
完全移除本地特征缓存！每次强制根据 CSV 和 PDB 实时提取特征！
S669 启用严谨 AFv3 映射，其他 10 个数据集使用标准原生 PDB 映射。
"""

import os
import sys
from pathlib import Path
import numpy as np

# Select the visible GPU before importing torch. Override CUDA_VISIBLE_DEVICES as needed.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch
import torch.nn as nn
import math
import pandas as pd
import re
import tempfile
import gzip
import warnings
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score

# ================= ⚙️ 配置区 =================
CUDA_DEVICE_INDEX = int(os.environ.get("CUDA_DEVICE_INDEX", "0"))
if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is not available; refusing to run SSYM evaluation on CPU. "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}"
    )
if CUDA_DEVICE_INDEX >= torch.cuda.device_count():
    raise RuntimeError(
        f"CUDA_DEVICE_INDEX={CUDA_DEVICE_INDEX} 超出可见 GPU 数量 "
        f"({torch.cuda.device_count()}); 当前 CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}"
    )
torch.cuda.set_device(CUDA_DEVICE_INDEX)
device = torch.device(f"cuda:{CUDA_DEVICE_INDEX}")
warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
MPNN_REPO_PATH = os.environ.get(
    "PROTEINMPNN_REPO_PATH",
    str(REPO_ROOT / "external" / "ProteinMPNN" / "ProteinMPNN"),
)
MODEL_WEIGHTS_PATH = os.environ.get(
    "PROTEINMPNN_WEIGHTS",
    str(Path(MPNN_REPO_PATH) / "soluble_model_weights" / "v_48_020.pt"),
)

# Scale-calibrated LoRA checkpoint.
GOLDEN_CKPT = os.environ.get(
    "STABIF_SCALED_CKPT",
    str(REPO_ROOT / "checkpoints" / "ckpt_mpnn_lora_pure_epoch_6_scale_0.56.pth"),
)

# PDB directory configuration.
S669_AF_DIR = os.environ.get("S669_AF_DIR", str(REPO_ROOT / "data" / "s669_AF_PDBs"))
S669_RCSB_DIR = os.environ.get("S669_RCSB_DIR", str(REPO_ROOT / "data" / "s669_RCSB_PDBs"))
GENERAL_PDB_DIR = os.environ.get("GENERAL_PDB_DIR", str(REPO_ROOT / "data" / "pdbs"))

S669_CSV_PATH = os.environ.get("S669_CSV_PATH", str(REPO_ROOT / "data" / "s669_clean_dir.csv"))
S669_CACHE_PATH = os.environ.get(
    "S669_CACHE_PATH",
    str(REPO_ROOT / "outputs" / "cache" / "s669_eval_cache_v3_mapping.pt"),
)
SSYM_CSV_PATHS = [
    x.strip()
    for x in os.environ.get(
        "SSYM_CSV_PATHS",
        os.pathsep.join([
            str(REPO_ROOT / "data" / "ssym-5fold_clean_dir.csv"),
            str(REPO_ROOT / "data" / "ssym-5fold_clean_inv.csv"),
        ]),
    ).split(os.pathsep)
    if x.strip()
]
SSYM_OUTPUT_DIR = os.environ.get("OUTPUT_DIR", str(REPO_ROOT / "outputs"))
SSYM_SUMMARY_CSV = os.path.join(SSYM_OUTPUT_DIR, "evaluation_summary_scale_0.56_SSYM.csv")

LORA_RANK = 32
LORA_ALPHA = 32
REPEAT_NUM = 10
INFER_BATCH_SIZE = int(os.environ.get("INFER_BATCH_SIZE", "16"))

if MPNN_REPO_PATH not in sys.path:
    sys.path.append(MPNN_REPO_PATH)
try:
    from protein_mpnn_utils import ProteinMPNN, tied_featurize, parse_PDB
except ImportError as e:
    print(f"Error: Import failed. \nDetails: {e}")
    sys.exit(1)

# ==================================================================
# 1. 模型架构定义 (LoRA 注入)
# ==================================================================
class LoRALayer(nn.Module):
    def __init__(self, original_layer, rank=8, alpha=32):
        super().__init__()
        self.original_layer = original_layer
        for param in self.original_layer.parameters(): param.requires_grad = False
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.zeros(rank, original_layer.in_features))
        self.lora_B = nn.Parameter(torch.zeros(original_layer.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        original_out = self.original_layer(x)
        dtype = original_out.dtype
        lora_out = (x.to(torch.float32) @ self.lora_A.to(torch.float32).T @ self.lora_B.to(torch.float32).T) * self.scaling
        return original_out + lora_out.to(dtype)

def inject_lora_recursive(module, rank, alpha):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear): setattr(module, name, LoRALayer(child, rank, alpha))
        else: inject_lora_recursive(child, rank, alpha)

def inject_lora_mpnn(model, rank, alpha):
    for layer in model.encoder_layers: inject_lora_recursive(layer, rank, alpha)
    for layer in model.decoder_layers: inject_lora_recursive(layer, rank, alpha)
    if hasattr(model, 'W_e') and isinstance(model.W_e, nn.Linear): model.W_e = LoRALayer(model.W_e, rank, alpha)
    if hasattr(model, 'W_s') and isinstance(model.W_s, nn.Linear): model.W_s = LoRALayer(model.W_s, rank, alpha)
    if hasattr(model, 'W_out') and isinstance(model.W_out, nn.Linear): model.W_out = LoRALayer(model.W_out, rank, alpha)
    if hasattr(model, 'features'): inject_lora_recursive(model.features, rank, alpha)
    return model

class PureLoRAMPNN(nn.Module):
    def __init__(self, mpnn_model):
        super().__init__()
        self.mpnn = mpnn_model

    def forward(self, X, S, mask, chain_M, residue_idx, chain_enc, override_randn=None):
        randn = override_randn if override_randn is not None else torch.randn(chain_M.shape, device=X.device)
        return self.mpnn(X, S, mask, chain_M, residue_idx, chain_enc, randn, use_input_decoding_order=False)

def build_model():
    mpnn_model = ProteinMPNN(num_letters=21, node_features=128, edge_features=128, hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3, vocab=21, k_neighbors=48, augment_eps=0.0, dropout=0.1).to(device)
    if os.path.exists(MODEL_WEIGHTS_PATH):
        mpnn_model.load_state_dict(torch.load(MODEL_WEIGHTS_PATH, map_location=device)['model_state_dict'], strict=False)
    mpnn_model = inject_lora_mpnn(mpnn_model, rank=LORA_RANK, alpha=LORA_ALPHA)
    model = PureLoRAMPNN(mpnn_model).to(device)
    
    if os.path.exists(GOLDEN_CKPT):
        print(f"[{device}] 成功加载模型权重: {GOLDEN_CKPT}")
        ckpt = torch.load(GOLDEN_CKPT, map_location=device)
        missing, unexpected = model.load_state_dict(ckpt['model_state'], strict=False)
        print(f"权重加载诊断: missing={len(missing)}, unexpected={len(unexpected)}")
    else:
        raise FileNotFoundError(f"❌ 找不到权重文件: {GOLDEN_CKPT}")
    model.eval()
    return model

# ==================================================================
# 2. 映射引擎核心工具
# ==================================================================
def split_pdb_chain(pdb_field):
    s = str(pdb_field).strip()
    return (s[:4], s[4]) if len(s) >= 5 else (s, None)

def infer_pdb_id_and_chain(pdb_field, dataset_name):
    raw_id = str(pdb_field).strip()
    pdb4, chain_id = split_pdb_chain(raw_id)
    if "s669" in dataset_name.lower():
        return raw_id, pdb4, chain_id
    # Some datasets contain de novo design names such as HEEH_* and HHH_*.
    # Only interpret the 5th character as a chain for standard 4-letter PDB ids.
    if re.match(r"^[0-9][A-Za-z0-9]{3}[A-Za-z]$", raw_id):
        return raw_id, pdb4, chain_id
    return raw_id, raw_id, None

def extract_sequence_from_pdb(pdb_path, chain_id=None):
    is_gz = pdb_path.endswith(".gz")
    temp_pdb = None
    try:
        if is_gz:
            fd, temp_pdb = tempfile.mkstemp(suffix=".pdb")
            os.close(fd)
            with gzip.open(pdb_path, 'rb') as f_in, open(temp_pdb, 'wb') as f_out:
                import shutil; shutil.copyfileobj(f_in, f_out)
            parse_path = temp_pdb
        else: parse_path = pdb_path
        
        sequence, residue_map = [], {}
        AA_3TO1 = {'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L', 'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R', 'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'}
        with open(parse_path, 'r') as f:
            for line in f:
                if line.startswith('ATOM'):
                    chain = line[21]
                    if chain_id is not None and chain.upper() != chain_id.upper(): continue
                    res_name = line[17:20].strip()
                    res_num = int(line[22:26].strip())
                    if res_num not in residue_map:
                        aa = AA_3TO1.get(res_name, 'X')
                        residue_map[res_num] = aa
                        sequence.append(aa)
        return ''.join(sequence), residue_map
    finally:
        if temp_pdb and os.path.exists(temp_pdb): os.remove(temp_pdb)

def build_residue_mapping(rcsb_pdb_path, af_pdb_path, rcsb_chain_id):
    rcsb_seq, rcsb_res_map = extract_sequence_from_pdb(rcsb_pdb_path, rcsb_chain_id)
    af_seq, af_res_map = extract_sequence_from_pdb(af_pdb_path, None)
    if not rcsb_seq or not af_seq: return None
    rcsb_res_nums, af_res_nums = sorted(rcsb_res_map.keys()), sorted(af_res_map.keys())
    mapping = {}
    if rcsb_seq == af_seq:
        for i, rcsb_num in enumerate(rcsb_res_nums):
            if i < len(af_res_nums): mapping[rcsb_num] = af_res_nums[i]
        return mapping
    best_offset, best_match = 0, 0
    for offset in range(-len(rcsb_seq), len(af_seq)):
        match_count = sum(1 for i, aa in enumerate(rcsb_seq) if 0 <= i + offset < len(af_seq) and aa == af_seq[i + offset])
        if match_count > best_match: best_match, best_offset = match_count, offset
    if (best_match / len(rcsb_seq)) < 0.8: return None
    for i, rcsb_num in enumerate(rcsb_res_nums):
        af_i = i + best_offset
        if 0 <= af_i < len(af_res_nums): mapping[rcsb_num] = af_res_nums[af_i]
    return mapping

def find_pdb_file(pdb_dir, pdb_id):
    if not pdb_id:
        return None
    raw_id = str(pdb_id).strip()
    pdb4 = raw_id[:4].upper()
    candidates = [
        f"{raw_id}.pdb", f"{raw_id}.pdb.gz", f"{raw_id.lower()}.pdb", f"{raw_id.lower()}.pdb.gz",
        f"{pdb4}.pdb", f"{pdb4}.pdb.gz", f"{pdb4.lower()}.pdb", f"{pdb4.lower()}.pdb.gz",
    ]
    for name in candidates:
        path = os.path.join(pdb_dir, name)
        if os.path.exists(path): return path
    try:
        for f in os.listdir(pdb_dir):
            f_upper = f.upper()
            if (raw_id.upper() in f_upper or pdb4 in f_upper) and (f.endswith('.pdb') or f.endswith('.pdb.gz')):
                return os.path.join(pdb_dir, f)
    except: pass
    return None

# ==================================================================
# 3. 核心评估循环 (彻底无缓存版)
# ==================================================================
def compute_binary_metrics(res_df):
    y_true = (res_df["exp_ddg"].to_numpy() > 0).astype(int)
    y_score = res_df["mpnn_score"].to_numpy()
    y_pred = (y_score > 0).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auroc": float("nan"),
        "auprc": float("nan"),
        "positives": int(y_true.sum()),
        "negatives": int((y_true == 0).sum()),
    }
    if len(np.unique(y_true)) == 2:
        metrics["auroc"] = roc_auc_score(y_true, y_score)
        metrics["auprc"] = average_precision_score(y_true, y_score)
    return metrics

def run_batched_inference(model, tasks):
    epoch_scores = []
    length_to_tasks = {}
    for task in tasks:
        seq_len = int(task["S_wt"].shape[1])
        length_to_tasks.setdefault(seq_len, []).append(task)

    total = len(tasks)
    done = 0
    for seq_len, same_len_tasks in sorted(length_to_tasks.items()):
        for start in range(0, len(same_len_tasks), INFER_BATCH_SIZE):
            batch_tasks = same_len_tasks[start:start + INFER_BATCH_SIZE]
            batch_size = len(batch_tasks)

            X = torch.cat([t["feat"]["X"].clone() for t in batch_tasks], dim=0).to(device)
            mask = torch.cat([t["feat"]["mask"].clone() for t in batch_tasks], dim=0).to(device)
            chain_enc = torch.cat([t["feat"]["chain_encoding_all"].clone() for t in batch_tasks], dim=0).to(device)
            residue_idx = torch.cat([t["feat"]["residue_idx"].clone() for t in batch_tasks], dim=0).to(device)
            S_input = torch.cat([t["S_wt"].clone() for t in batch_tasks], dim=0).to(device)

            pos = torch.tensor([t["pos"] for t in batch_tasks], dtype=torch.long, device=device)
            wt_idx = torch.tensor([t["wt_idx"] for t in batch_tasks], dtype=torch.long, device=device)
            mut_idx = torch.tensor([t["mut_idx"] for t in batch_tasks], dtype=torch.long, device=device)

            row_idx = torch.arange(batch_size, device=device)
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
                eval_randn = torch.randn(chain_M.shape, device=device)
                eval_randn[torch.arange(batch_size * REPEAT_NUM, device=device), pos_rep] = 10000.0
                log_probs = model(X, S_input, mask, chain_M, residue_idx, chain_enc, override_randn=eval_randn)
                flat_idx = torch.arange(batch_size * REPEAT_NUM, device=device)
                deltas = log_probs[flat_idx, pos_rep, mut_rep] - log_probs[flat_idx, pos_rep, wt_rep]
                deltas = deltas.view(batch_size, REPEAT_NUM).mean(dim=1).detach().cpu().tolist()

            for task, delta in zip(batch_tasks, deltas):
                epoch_scores.append({
                    "pdb": task["pdb"],
                    "mutation": task["mutation"],
                    "exp_ddg": task["ddg"],
                    "mpnn_score": float(delta)
                })

            done += batch_size
            if done % 64 == 0 or done == total:
                print(f"   推理进度: {done} / {total}", flush=True)

    return epoch_scores

def prediction_csv_for(dataset_name):
    safe_name = dataset_name.replace("-", "_").replace(".", "_")
    return os.path.join(SSYM_OUTPUT_DIR, f"{safe_name}_scale_0.56_predictions.csv")


def evaluate_csv(model, csv_path):
    dataset_name = os.path.basename(csv_path).replace(".csv", "")
    print(f"\n正在解析数据集: {dataset_name} ...", flush=True)
    
    valid_task_list = None
    pdb_feature_cache = {}

    if "s669" in dataset_name.lower() and os.path.exists(S669_CACHE_PATH):
        print(f"使用 S669 结构缓存: {S669_CACHE_PATH}", flush=True)
        valid_task_list = torch.load(S669_CACHE_PATH, map_location="cpu")
        for i, task in enumerate(valid_task_list):
            task.setdefault("pdb", f"sample_{i}")
            task.setdefault("mutation", "")

    if valid_task_list is None:
        valid_task_list = []
    
    df = pd.read_csv(csv_path)
    df = df.rename(columns={c: str(c).strip().upper() for c in df.columns if str(c).strip().upper() in ["PDB", "MUT", "DDG"]})
    if "DDG" not in df.columns:
        return None
    df["DDG"] = pd.to_numeric(df["DDG"], errors="coerce")
    df = df.dropna(subset=["PDB", "MUT", "DDG"]).reset_index(drop=True)

    if valid_task_list and len(valid_task_list) == len(df):
        for i, row in df.iterrows():
            valid_task_list[i]["pdb"] = row["PDB"]
            valid_task_list[i]["mutation"] = row["MUT"]
    
    MUT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")
    AA_TO_INDEX_20 = {aa: i for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}
    
    missing_pdb_count = 0
    if valid_task_list:
        print(f"缓存中有效突变数: {len(valid_task_list)}", flush=True)
    else:
        print(f"正在现场提取 {dataset_name} 3D 特征 (共 {len(df)} 条)，请耐心等待...", flush=True)
    
    for idx, row in ([] if valid_task_list else df.iterrows()):
        raw_pdb_id, pdb_lookup_id, chain_id = infer_pdb_id_and_chain(row["PDB"], dataset_name)
        pdb4, _ = split_pdb_chain(raw_pdb_id)
        is_s669 = "s669" in dataset_name.lower()
        
        # 1. 定位 PDB 文件
        if is_s669:
            af_pdb = find_pdb_file(S669_AF_DIR, pdb4)
            rcsb_pdb = find_pdb_file(S669_RCSB_DIR, pdb4)
            if not af_pdb or not rcsb_pdb: 
                missing_pdb_count += 1
                continue
            parse_pdb_target = af_pdb
        else:
            pdb_path = find_pdb_file(GENERAL_PDB_DIR, pdb_lookup_id)
            if not pdb_path and pdb_lookup_id != pdb4:
                pdb_path = find_pdb_file(GENERAL_PDB_DIR, pdb4)
            if not pdb_path and os.path.exists(str(row.get('PDB_PATH', ''))):
                pdb_path = row['PDB_PATH']
            if not pdb_path:
                missing_pdb_count += 1
                continue
            parse_pdb_target = pdb_path

        # 2. 解析突变信息
        m = MUT_RE.match(str(row["MUT"]).strip().upper())
        if not m: continue
        wt_aa, res_num, mut_aa = m.group(1), int(m.group(2)), m.group(3)
        
        # 3. 提取特征并建立映射
        try:
            cache_key = (dataset_name, pdb_lookup_id, chain_id)
            if cache_key not in pdb_feature_cache:
                pdb_dict_list = parse_PDB(parse_pdb_target, ca_only=False)
                if not pdb_dict_list: continue
                target_pdb = pdb_dict_list[0]
                
                chains = [k.split('_')[-1] for k in target_pdb.keys() if k.startswith('seq_chain_')]
                target_chain = chain_id if chain_id and chain_id in chains else ("A" if "A" in chains else chains[0])
                
                out = tied_featurize([target_pdb], torch.device("cpu"), {target_pdb['name']: ([], [target_chain])}, ca_only=False)
                X, S, mask, chain_M, chain_enc, residue_idx = out[0], out[1], out[2], out[4], out[5], out[12]
                feat = {'X': X, 'mask': mask, 'chain_M': chain_M, 'residue_idx': residue_idx, 'chain_encoding_all': chain_enc}

                cache_data = {"feat": feat, "S": S, "target_chain": target_chain}
                if is_s669:
                    cache_data["af_map"] = {i+1: i for i in range(S.shape[1])}
                    cache_data["rcsb_to_af"] = build_residue_mapping(rcsb_pdb, af_pdb, chain_id)
                else:
                    _, res_map = extract_sequence_from_pdb(parse_pdb_target, target_chain)
                    cache_data["res_nums"] = list(res_map.keys())
                pdb_feature_cache[cache_key] = cache_data

            cache_data = pdb_feature_cache[cache_key]
            feat = cache_data["feat"]
            S = cache_data["S"]
            
            if is_s669:
                rcsb_to_af = cache_data["rcsb_to_af"]
                if rcsb_to_af is None or res_num not in rcsb_to_af: continue
                af_res_num = rcsb_to_af[res_num]
                af_map = cache_data["af_map"]
                if af_res_num not in af_map: continue
                pos = af_map[af_res_num]
            else:
                res_nums = cache_data["res_nums"]
                if res_num not in res_nums: continue
                pos = res_nums.index(res_num)
            
            wt_idx, mut_idx = AA_TO_INDEX_20.get(wt_aa), AA_TO_INDEX_20.get(mut_aa)
            if wt_idx is None or mut_idx is None: continue
            
            valid_task_list.append({
                "pdb": row["PDB"],
                "mutation": row["MUT"],
                "ddg": row["DDG"],
                "feat": feat,
                "S_wt": S,
                "pos": pos,
                "wt_idx": wt_idx,
                "mut_idx": mut_idx
            })
        except Exception: continue
        
        if (idx + 1) % 200 == 0:
            print(f"   已解析: {idx + 1} / {len(df)} ...", flush=True)
            
    if missing_pdb_count > 0:
        print(f"找不到 {missing_pdb_count} 个 PDB 文件，已跳过这些突变。", flush=True)

    print(f"开始对 {len(valid_task_list)} 个有效突变进行 REPEAT_NUM={REPEAT_NUM} 的推理打分...", flush=True)
    epoch_scores = run_batched_inference(model, valid_task_list)
            
    if len(epoch_scores) <= 1:
        return None
    res_df = pd.DataFrame(epoch_scores)
    p_corr, _ = pearsonr(res_df["mpnn_score"], res_df["exp_ddg"])
    s_corr, _ = spearmanr(res_df["mpnn_score"], res_df["exp_ddg"])
    binary_metrics = compute_binary_metrics(res_df)
    
    res_df["true_label_ddg_gt_0"] = (res_df["exp_ddg"] > 0).astype(int)
    res_df["pred_label_score_gt_0"] = (res_df["mpnn_score"] > 0).astype(int)
    prediction_csv = prediction_csv_for(dataset_name)
    os.makedirs(os.path.dirname(prediction_csv), exist_ok=True)
    res_df.to_csv(prediction_csv, index=False)
    print(f"预测明细已保存: {prediction_csv}", flush=True)

    return {
        "dataset": dataset_name,
        "samples": len(epoch_scores),
        "pearson": p_corr,
        "spearman": s_corr,
        **binary_metrics,
    }

def main():
    print("="*60)
    print("开始 SSYM 测试 (LoRA Epoch 6 scale=0.56)")
    print(f"权重: {GOLDEN_CKPT}")
    print("分类定义: 正类为 DDG > 0；accuracy/F1 使用 mpnn_score > 0；AUROC/AUPRC 使用连续 mpnn_score。")
    print("="*60)
    
    model = build_model()

    rows = []
    for csv_path in SSYM_CSV_PATHS:
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"找不到 SSYM CSV: {csv_path}")
        metrics = evaluate_csv(model, csv_path)
        if metrics is None:
            print(f"警告: {csv_path} 有效推理样本不足，跳过。", flush=True)
            continue
        rows.append({
            "Dataset": metrics["dataset"],
            "Samples": metrics["samples"],
            "Spearman": round(metrics["spearman"], 4),
            "Pearson": round(metrics["pearson"], 4),
        })

    if not rows:
        raise RuntimeError("SSYM 没有任何有效结果，无法计算指标。")

    summary = pd.DataFrame(rows)

    print("\n" + "="*60)
    print("SSYM 评估结果")
    print("="*60)
    print(summary.to_string(index=False))
    os.makedirs(os.path.dirname(SSYM_SUMMARY_CSV), exist_ok=True)
    summary.to_csv(SSYM_SUMMARY_CSV, index=False)
    print(f"指标汇总已保存: {SSYM_SUMMARY_CSV}")

if __name__ == "__main__":
    main()
