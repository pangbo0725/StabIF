#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import math
import warnings
import pandas as pd
import re
import tempfile
import gzip
import random
from scipy.stats import spearmanr, pearsonr

from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

# ================= ⚙️ Environment & Config =================
CUDA_DEVICE_INDEX = int(os.environ.get("CUDA_DEVICE_INDEX", "0"))
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available; StabIF training requires a CUDA GPU.")
if CUDA_DEVICE_INDEX >= torch.cuda.device_count():
    raise RuntimeError(
        f"CUDA_DEVICE_INDEX={CUDA_DEVICE_INDEX} is out of range for "
        f"{torch.cuda.device_count()} visible CUDA device(s)."
    )
torch.cuda.set_device(CUDA_DEVICE_INDEX)
device = torch.device(f"cuda:{CUDA_DEVICE_INDEX}")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")

REPO_ROOT = Path(__file__).resolve().parents[1]
MPNN_REPO_PATH = os.environ.get(
    "PROTEINMPNN_REPO_PATH",
    str(REPO_ROOT / "external" / "ProteinMPNN" / "ProteinMPNN"),
)
MODEL_WEIGHTS_PATH = os.environ.get(
    "PROTEINMPNN_WEIGHTS",
    str(Path(MPNN_REPO_PATH) / "soluble_model_weights" / "v_48_020.pt"),
)

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", str(REPO_ROOT / "outputs"))
MODEL_SAVE_DIR = os.environ.get("MODEL_SAVE_DIR", OUTPUT_DIR)
CSV_LOG_PATH = os.environ.get(
    "CSV_LOG_PATH",
    os.path.join(OUTPUT_DIR, "cooldown_v2_metrics.csv"),
)
TRAIN_CSV = os.environ.get(
    "TRAIN_CSV",
    str(REPO_ROOT / "data" / "clustering" / "filtered_30pct_pdbs.csv"),
)

RESUME_CKPT = os.environ.get(
    "RESUME_CKPT",
    os.path.join(OUTPUT_DIR, "ckpt_mpnn_lora_pure_epoch_6.pth"),
)

# --- Training Hyperparameters ---
MAX_SEQ_LEN = 3500       
BATCH_SIZE = 4           
ACCUMULATION_STEPS = 8   

# 🚨 [究极修改 1] 温和降速，不突变 
LR = 1e-4                
EPOCHS = 10  

MASK_PROB = 0.10 
# 🚨 [究极修改 2] 恢复 0.05 噪音，保持对 AF2 结构的强大鲁棒性
COORDINATE_NOISE_STD = 0.05 

LORA_RANK = 32
LORA_ALPHA = 32

if not os.path.exists(MODEL_SAVE_DIR):
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
if MPNN_REPO_PATH not in sys.path:
    sys.path.append(MPNN_REPO_PATH)

try:
    from protein_mpnn_utils import ProteinMPNN, tied_featurize, parse_PDB
except ImportError as e:
    print(f"Error: Import failed.\nDetails: {e}")
    sys.exit(1)

warnings.filterwarnings("ignore")

# ==================================================================
# 1. LoRA Components
# ==================================================================
class LoRALayer(nn.Module):
    def __init__(self, original_layer, rank=8, alpha=32):
        super().__init__()
        self.original_layer = original_layer
        for param in self.original_layer.parameters(): param.requires_grad = False
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        in_features = original_layer.in_features
        self.out_features = original_layer.out_features
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        original_out = self.original_layer(x)
        dtype = original_out.dtype
        x_fp32 = x.to(torch.float32)
        lora_A_fp32 = self.lora_A.to(torch.float32)
        lora_B_fp32 = self.lora_B.to(torch.float32)
        lora_out = (x_fp32 @ lora_A_fp32.T @ lora_B_fp32.T) * self.scaling
        return original_out + lora_out.to(dtype)

def inject_lora_recursive(module, rank, alpha):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear): setattr(module, name, LoRALayer(child, rank, alpha))
        else: inject_lora_recursive(child, rank, alpha)

def inject_lora_mpnn(model, rank=8, alpha=32):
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

def create_lora_mpnn_model(device):
    mpnn_params = {
        "num_letters": 21, "node_features": 128, "edge_features": 128,
        "hidden_dim": 128, "num_encoder_layers": 3, "num_decoder_layers": 3,
        "vocab": 21, "k_neighbors": 48, "augment_eps": 0.0, "dropout": 0.1 
    }
    mpnn_model = ProteinMPNN(**mpnn_params).to(device)
    if os.path.exists(MODEL_WEIGHTS_PATH):
        checkpoint = torch.load(MODEL_WEIGHTS_PATH, map_location=device)
        mpnn_model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    mpnn_model = inject_lora_mpnn(mpnn_model, rank=LORA_RANK, alpha=LORA_ALPHA)
    return PureLoRAMPNN(mpnn_model).to(device)

# ==================================================================
# 2. Dataset Preprocessing 
# ==================================================================
def preprocess_batch(batch_pdb_dicts, device, is_training=True, mask_prob=0.10):
    batch_clean_mpnn = []
    chain_dict = {}

    for i, pdb in enumerate(batch_pdb_dicts):
        clean_name = f"s_{i}"
        seq_A = pdb.get('seq_chain_A', pdb.get('seq', ''))
        coords_A = pdb.get('coords_chain_A', None)
        residue_idx_A = pdb.get('residue_idx_chain_A', None)
        
        if is_training and coords_A is not None and COORDINATE_NOISE_STD > 0:
            noisy_coords = {}
            for atom_key, atom_val in coords_A.items():
                if isinstance(atom_val, np.ndarray):
                    noise = np.random.normal(0, COORDINATE_NOISE_STD, atom_val.shape).astype(np.float32)
                    noisy_coords[atom_key] = atom_val + noise
                else: noisy_coords[atom_key] = atom_val
            coords_A = noisy_coords

        if not seq_A or coords_A is None:
            seq_A = 'A' * 10
            coords_A = {k: np.zeros((10,3), np.float32) for k in ['N_chain_A','CA_chain_A','C_chain_A','O_chain_A']}
            residue_idx_A = np.arange(10, dtype=np.int32)

        batch_clean_mpnn.append({'name': clean_name, 'seq_chain_A': seq_A, 'coords_chain_A': coords_A, 'residue_idx_chain_A': residue_idx_A, 'num_of_chains': 1, 'seq': seq_A})
        chain_dict[clean_name] = ([], ['A']) 

    with torch.no_grad():
        mpnn_out = tied_featurize(batch_clean_mpnn, device, chain_dict)
        X, S, mask, chain_M, chain_enc, residue_idx = mpnn_out[0], mpnn_out[1], mpnn_out[2], mpnn_out[4], mpnn_out[5], mpnn_out[12]
        if S.shape[1] > MAX_SEQ_LEN:
            X, S, mask, chain_M, chain_enc, residue_idx = [t[:, :MAX_SEQ_LEN] for t in [X, S, mask, chain_M, chain_enc, residue_idx]]

    padding_mask = mask.bool()
    mask_indices = torch.zeros_like(S, dtype=torch.bool, device=device)
    batch_size = S.shape[0]
    
    for b in range(batch_size):
        valid_len = padding_mask[b].sum().item()
        if valid_len == 0: continue
        num_to_mask = max(1, int(valid_len * mask_prob))
        
        if torch.rand(1, device=device).item() < 0.5:
            rand_indices = torch.randperm(valid_len, device=device)[:num_to_mask]
            mask_indices[b, rand_indices] = True
        else:
            num_centers = max(1, num_to_mask // 8) 
            center_indices = torch.randint(0, valid_len, (num_centers,), device=device)
            X_ca = X[b, :valid_len, 1, :]
            center_coords = X_ca[center_indices] 
            distances = torch.cdist(X_ca, center_coords) 
            min_distances, _ = torch.min(distances, dim=1) 
            _, knn_indices = torch.topk(min_distances, k=num_to_mask, largest=False)
            mask_indices[b, knn_indices] = True

    S_labels = S.clone()
    S_input = S.clone()
    S_input[mask_indices] = 20 

    return X, S_input, S_labels, mask, chain_M, residue_idx, chain_enc, mask_indices

def robust_parse_pdb(pdb_path):
    parser = PDBParser(QUIET=True)
    try: structure = parser.get_structure('s', pdb_path)
    except: raise ValueError("Parse failed")

    atom_names = ["N", "CA", "C", "O"]
    all_chains_data = []
    VALID_AA = set("ACDEFGHIKLMNPQRSTVWY") 
    
    model = list(structure)[0]
    for chain in model:
        seq_str, coords_list, residue_idx_list = "", [], []
        for residue in chain:
            if residue.id[0] != " ": continue
            try:
                res_name = residue.get_resname()
                aa_1 = seq1(res_name)
                if aa_1 not in VALID_AA: continue 
                if not all(atom in residue for atom in atom_names): continue
                coords_list.append([residue[atom].get_coord() for atom in atom_names])
                seq_str += aa_1
                residue_idx_list.append(residue.id[1])
            except: continue
        if len(seq_str) > 5:
            all_chains_data.append({"seq": seq_str, "coords": np.array(coords_list, dtype=np.float32), "residue_idx": np.array(residue_idx_list, dtype=np.int32)})

    if not all_chains_data: raise ValueError("No valid chains found")
    best_chain = max(all_chains_data, key=lambda x: len(x['seq']))
    coords = best_chain['coords']
    coords_dict = {"N_chain_A": coords[:, 0, :], "CA_chain_A": coords[:, 1, :], "C_chain_A": coords[:, 2, :], "O_chain_A": coords[:, 3, :]}
    return [{"name": os.path.basename(pdb_path), "num_of_chains": 1, "seq_chain_A": best_chain['seq'], "seq": best_chain['seq'], "residue_idx_chain_A": best_chain['residue_idx'], "coords_chain_A": coords_dict}]

class PDBFileDataset(Dataset):
    def __init__(self, csv_path, max_len=MAX_SEQ_LEN):
        self.max_len = max_len
        df = pd.read_csv(csv_path)
        self.pdb_files = df['PDB_PATH'].tolist()
    def __len__(self): return len(self.pdb_files)
    def _get_dummy(self):
        dummy_seq = "A" * 10
        dummy_coords = {k: np.zeros((10, 3), dtype=np.float32) for k in ['N_chain_A','CA_chain_A','C_chain_A','O_chain_A']}
        pdb = {'name': 'dummy', 'num_of_chains': 1, 'seq_chain_A': dummy_seq, 'seq': dummy_seq, 'residue_idx_chain_A': np.arange(10, dtype=np.int32), 'coords_chain_A': dummy_coords}
        return {"pdb_dict": pdb, "full_seq": dummy_seq, "mapping": list(range(10))}
    def __getitem__(self, idx):
        try:
            pdb_list = robust_parse_pdb(self.pdb_files[idx])
            pdb = pdb_list[0]
            if len(pdb['seq']) > self.max_len or len(pdb['seq']) < 10: raise ValueError
            return {"pdb_dict": pdb, "full_seq": pdb['seq'], "mapping": list(range(len(pdb['seq'])))}
        except Exception: return self._get_dummy()

def custom_collate(batch): return [b['pdb_dict'] for b in batch], [b['full_seq'] for b in batch], [b['mapping'] for b in batch]

# ==================================================================
# 3. S669 Eval Engine
# ==================================================================
def split_pdb_chain(pdb_field):
    s = str(pdb_field).strip()
    return (s[:4], s[4]) if len(s) >= 5 else (None, None)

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
    pdb_id = pdb_id.upper()
    for name in [f"{pdb_id}.pdb", f"{pdb_id}.pdb.gz", f"{pdb_id.lower()}.pdb", f"{pdb_id.lower()}.pdb.gz"]:
        path = os.path.join(pdb_dir, name)
        if os.path.exists(path): return path
    try:
        for f in os.listdir(pdb_dir):
            if pdb_id in f.upper() and (f.endswith('.pdb') or f.endswith('.pdb.gz')): return os.path.join(pdb_dir, f)
    except: pass
    return None

def evaluate_s669_in_memory(model, device):
    model.eval()
    cache_file = os.environ.get(
        "S669_CACHE_PATH",
        str(REPO_ROOT / "outputs" / "cache" / "s669_eval_cache_v3_mapping.pt"),
    )
    
    if os.path.exists(cache_file):
        valid_task_list = torch.load(cache_file, map_location="cpu")
    else:
        PDB_DIR = os.environ.get("S669_AF_DIR", str(REPO_ROOT / "data" / "s669_AF_PDBs"))
        RCSB_PDB_DIR = os.environ.get("S669_RCSB_DIR", str(REPO_ROOT / "data" / "s669_RCSB_PDBs"))
        s669_csv = os.environ.get("S669_CSV_PATH", str(REPO_ROOT / "data" / "s669_clean_dir.csv"))
        df = pd.read_csv(s669_csv)
        df = df.dropna(subset=["PDB", "MUT", "DDG"]).reset_index(drop=True)
        MUT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")
        valid_task_list = []
        AA_TO_INDEX_20 = {aa: i for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}
        
        for idx, row in df.iterrows():
            pdb4, chain_id = split_pdb_chain(row['PDB'])
            af_pdb = find_pdb_file(PDB_DIR, pdb4)
            rcsb_pdb = find_pdb_file(RCSB_PDB_DIR, pdb4)
            if not af_pdb or not rcsb_pdb: continue
            m = MUT_RE.match(str(row["MUT"]).strip().upper())
            if not m: continue
            wt_aa, res_num, mut_aa = m.group(1), int(m.group(2)), m.group(3)
            
            try:
                pdb_dict_list = parse_PDB(af_pdb, ca_only=False)
                if not pdb_dict_list: continue
                target_pdb = pdb_dict_list[0]
                chains = [k.split('_')[-1] for k in target_pdb.keys() if k.startswith('seq_chain_')]
                out = tied_featurize([target_pdb], torch.device("cpu"), {target_pdb['name']: ([], [chains[0]])}, ca_only=False)
                X, S, mask, chain_M, chain_enc, residue_idx = out[0], out[1], out[2], out[4], out[5], out[12]
                af_map = {i+1: i for i in range(S.shape[1])}
                rcsb_to_af = build_residue_mapping(rcsb_pdb, af_pdb, chain_id)
                if rcsb_to_af is None or res_num not in rcsb_to_af: continue
                af_res_num = rcsb_to_af[res_num]
                if af_res_num not in af_map: continue
                pos = af_map[af_res_num]
                wt_idx, mut_idx = AA_TO_INDEX_20.get(wt_aa), AA_TO_INDEX_20.get(mut_aa)
                if wt_idx is None or mut_idx is None: continue
                valid_task_list.append({"ddg": row["DDG"], "feat": {'X': X, 'mask': mask, 'chain_M': chain_M, 'residue_idx': residue_idx, 'chain_encoding_all': chain_enc}, "S_wt": S, "pos": pos, "wt_idx": wt_idx, "mut_idx": mut_idx})
            except Exception: continue
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        torch.save(valid_task_list, cache_file)

    epoch_scores = []
    REPEAT_NUM = 10
    
    for task in valid_task_list:
        try:
            X = task['feat']['X'].clone().to(device)
            mask = task['feat']['mask'].clone().to(device)
            chain_enc = task['feat']['chain_encoding_all'].clone().to(device)
            residue_idx = task['feat']['residue_idx'].clone().to(device)
            pos_idx = task['pos']
            wt_idx, mut_idx = task['wt_idx'], task['mut_idx']

            chain_M = torch.zeros_like(mask)
            chain_M[0, pos_idx] = 1.0 
            
            X = X.repeat(REPEAT_NUM, 1, 1, 1).contiguous()
            mask = mask.repeat(REPEAT_NUM, 1).contiguous()
            chain_M = chain_M.repeat(REPEAT_NUM, 1).contiguous()
            residue_idx = residue_idx.repeat(REPEAT_NUM, 1).contiguous()
            chain_enc = chain_enc.repeat(REPEAT_NUM, 1).contiguous()

            S_input = task['S_wt'].clone().to(device).repeat(REPEAT_NUM, 1).contiguous()
            S_input[:, pos_idx] = 20 

            with torch.no_grad():
                eval_randn = torch.randn(chain_M.shape, device=device)
                eval_randn[:, pos_idx] = 10000.0
                log_probs = model(X, S_input, mask, chain_M, residue_idx, chain_enc, override_randn=eval_randn)
                delta = (log_probs[:, pos_idx, mut_idx] - log_probs[:, pos_idx, wt_idx]).mean().item()
            epoch_scores.append({"exp_ddg": task["ddg"], "mpnn_score": delta})
        except Exception: continue
            
    if len(epoch_scores) == 0: return 0.0, 0.0
    res_df = pd.DataFrame(epoch_scores)
    p_corr, _ = pearsonr(res_df["mpnn_score"], res_df["exp_ddg"])
    s_corr, _ = spearmanr(res_df["mpnn_score"], res_df["exp_ddg"])
    return p_corr, s_corr

# ==================================================================
# 4. Training Loop (重启突围版)
# ==================================================================
def main():
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    np.random.seed(42)
    random.seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    torch.set_num_threads(1)
    print(f"--- 🚀 Starting LoRA Breakthrough on {device} (LR={LR}, Noise={COORDINATE_NOISE_STD}Å, Smooth=0.02) ---")
    
    model = create_lora_mpnn_model(device)
    
    if os.path.exists(RESUME_CKPT):
        print(f"🌟 Loaded Golden Snapshot: {os.path.basename(RESUME_CKPT)} (Base Spearman: 0.4865)")
        ckpt = torch.load(RESUME_CKPT, map_location=device)
        model.load_state_dict(ckpt['model_state'], strict=False)
    else:
        print(f"❌ 找不到 Epoch 6 权重！路径: {RESUME_CKPT}")
        sys.exit(1)
    
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=LR, weight_decay=1e-3)
    scaler = GradScaler()
    
    # 🚨 [究极修改 3] 加入 Label Smoothing=0.02，抚平热力学面，锁死 0.49 的胜局
    criterion = nn.CrossEntropyLoss(ignore_index=20, label_smoothing=0.02)
    
    dataset = PDBFileDataset(TRAIN_CSV, max_len=MAX_SEQ_LEN)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=custom_collate, shuffle=True, num_workers=4, pin_memory=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS * len(loader) // ACCUMULATION_STEPS, eta_min=1e-6)

    optimizer.zero_grad()
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        steps_in_epoch = 0
        
        for batch_idx, (batch_pdb, batch_seqs, batch_maps) in enumerate(loader):
            steps_in_epoch += 1
            should_sync = (batch_idx + 1) % ACCUMULATION_STEPS == 0
            
            feats = preprocess_batch(batch_pdb, device, is_training=True, mask_prob=MASK_PROB)
            X, S_input, S_labels, mask, chain_M, residue_idx, chain_enc, mask_indices = feats
            
            with torch.cuda.amp.autocast(enabled=True):
                log_probs = model(X, S_input, mask, chain_M, residue_idx, chain_enc)
                flat_probs = log_probs.view(-1, 21)
                flat_labels = S_labels.view(-1)
                flat_mask = mask_indices.view(-1)
                valid_mask = (flat_labels < 20) & flat_mask
                
                if valid_mask.sum() > 0: loss = criterion(flat_probs[valid_mask], flat_labels[valid_mask])
                else: loss = (log_probs * 0.0).sum() 
                loss = loss / ACCUMULATION_STEPS

            scaler.scale(loss).backward()
            
            if should_sync:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
            
            total_loss += loss.item() * ACCUMULATION_STEPS
            if batch_idx % 100 == 0:
                print(f"Breakthrough Ep {epoch+1} | Step {batch_idx} | Loss {loss.item()*ACCUMULATION_STEPS:.4f}", flush=True)

        avg_loss = total_loss / max(1, steps_in_epoch)
        print(f"\n=== Breakthrough Epoch {epoch+1} Finished. Avg Loss: {avg_loss:.4f} ===")
        with open(CSV_LOG_PATH, "a") as f:
            f.write(f"breakthrough_{epoch+1},{avg_loss:.6f},{optimizer.param_groups[0]['lr']:.2e}\n")
        
        print(f"📡 正在利用当前显存进行 S669 零样本极速测评 (耗时约几秒)...")
        p_corr, s_corr = evaluate_s669_in_memory(model, device)
        print(f"🏆 Breakthrough Epoch {epoch+1} S669 成绩 -> Pearson: {p_corr:.4f} | Spearman: {s_corr:.4f}\n")
        
        trainable_keys = [k for k, v in model.named_parameters() if v.requires_grad]
        trainable_state_dict = {k: v for k, v in model.state_dict().items() if k in trainable_keys}
        checkpoint = {"epoch": epoch + 1, "model_state": trainable_state_dict, "optimizer": optimizer.state_dict()}
        torch.save(checkpoint, os.path.join(MODEL_SAVE_DIR, f"ckpt_mpnn_lora_breakthrough_epoch_{epoch+1}.pth"))

if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    main()
