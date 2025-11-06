# fed_global_recon_from_B_improved.py
# 改进版：全局重建时先用 FedAvg 初始化（保留参数具体值），再可选地用 B 约束
# 框架：①每轮本地任务训练(MSE) → ②联合谱聚合构建 B → ③ FedAvg + 可选B正则化 → 评估
# 关键改进：全局模型从本地模型的加权平均开始，而不是纯粹的无数据子空间重建
# -*- coding: utf-8 -*-

import os
import random
from typing import Dict, List, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn

from model import TCNRegressor
from data_process import get_data
from ult import get_all_csv_paths

# =======================
# Utils
# =======================
def to_tensor(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x
    import numpy as _np
    if isinstance(x, _np.ndarray):
        return torch.from_numpy(x)
    return torch.tensor(x)

def iterate_minibatches(X: torch.Tensor, y: Optional[torch.Tensor], batch_size: int):
    N = X.shape[0]
    for i in range(0, N, batch_size):
        j = min(i + batch_size, N)
        if y is None:
            yield X[i:j], None, i, j
        else:
            yield X[i:j], y[i:j], i, j

# =======================
# Validation (FedAvg-aligned: per-user mean)
# =======================
@torch.no_grad()
def calc_mse(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    t = y_true.view(-1).double()
    p = y_pred.view(-1).double()
    return float(torch.mean((p - t) ** 2).item())

@torch.no_grad()
def eval_global_per_user_mean(model: nn.Module,
                              device: torch.device,
                              USERS: List[str],
                              val_start: str,
                              val_end: str,
                              batch_size_eval: int = 1024) -> Tuple[Dict[str, float], float]:
    """
    与 FedAvg 保持一致的验证口径：
      - 对每个用户单独评估全局模型的 MSE
      - 返回 per_user_mse 与 "用户均值" avg_mse（对用户均匀加权，不看样本量）
    """
    per_user_mse: Dict[str, float] = {}
    all_mses: List[float] = []
    model.eval()

    for u in USERS:
        Xn, Yn = get_data(u, val_start, val_end)
        if len(Xn) == 0:
            continue

        X = to_tensor(Xn).float().to(device)
        y = to_tensor(Yn).float().to(device)
        if y.ndim == 1:
            y = y.unsqueeze(-1)

        preds = []
        for xb, _, _, _ in iterate_minibatches(X, y, batch_size_eval):
            preds.append(model(xb).detach())
        if len(preds) == 0:
            continue
        y_hat = torch.cat(preds, dim=0)

        mse_u = calc_mse(y, y_hat)
        per_user_mse[u] = mse_u
        if np.isfinite(mse_u):
            all_mses.append(mse_u)

    avg_mse = float(np.nanmean(all_mses)) if len(all_mses) > 0 else float('nan')
    return per_user_mse, avg_mse

# =======================
# Spectral tools
# =======================
def _is_linear_weight(t: torch.Tensor) -> bool:
    return t.ndim == 2  # [Cout, Cin]

def _is_conv1d_weight(t: torch.Tensor) -> bool:
    return t.ndim == 3  # [Cout, Cin, K]

def _nan_guard(x: torch.Tensor, big: float = 1e6) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=big, neginf=-big)

def _flatten_for_svd(W: torch.Tensor):
    if _is_conv1d_weight(W):
        Cout, Cin, K = W.shape
        Wf = W.reshape(Cout, Cin * K)
        meta = {"is_conv": True, "Cout": Cout, "Cin": Cin, "K": K, "n": Cin * K}
        return Wf, meta
    elif _is_linear_weight(W):
        Cout, Cin = W.shape
        Wf = W
        meta = {"is_conv": False, "Cout": Cout, "Cin": Cin, "K": 1, "n": Cin}
        return Wf, meta
    else:
        raise ValueError(f"Only Linear/Conv1d supported, got shape={tuple(W.shape)}")

@torch.no_grad()
def _svd_weight(W: torch.Tensor):
    Wf, meta = _flatten_for_svd(W)                         # [Cout, n]
    Wf = _nan_guard(Wf)
    try:
        U, S, Vh = torch.linalg.svd(Wf, full_matrices=False)
    except RuntimeError:
        U, S, Vh = torch.linalg.svd(Wf.cpu(), full_matrices=False)
        U, S, Vh = U.to(Wf.device), S.to(Wf.device), Vh.to(Wf.device)
    V = Vh.transpose(-2, -1).contiguous()                  # [n, d]
    V = torch.nn.functional.normalize(_nan_guard(V), dim=0, eps=1e-12)
    S = _nan_guard(S); U = _nan_guard(U)
    return U, S, V, meta

def _zero_embed_cols(M: torch.Tensor, d_star: int) -> torch.Tensor:
    n_i, q = M.shape
    Z = M.new_zeros(d_star, q)
    Z[:n_i, :q] = M
    return Z

@torch.no_grad()
def _safe_eigh(P_bar: torch.Tensor, r: int) -> Tuple[torch.Tensor, torch.Tensor]:
    P_bar = 0.5 * (P_bar + P_bar.transpose(0, 1))
    P_bar = _nan_guard(P_bar)
    eye = torch.eye(P_bar.size(0), device=P_bar.device, dtype=P_bar.dtype)
    P_bar = P_bar + (1e-6) * eye
    def _eigh_device(t: torch.Tensor, use_cpu: bool):
        X = t.to(torch.float64)
        if use_cpu:
            X = X.cpu()
        evals, evecs = torch.linalg.eigh(X)
        evals = evals.to(t.device, dtype=t.dtype)
        evecs = evecs.to(t.device, dtype=t.dtype)
        return evals, evecs
    try:
        evals, evecs = _eigh_device(P_bar, use_cpu=False)
    except Exception:
        try:
            evals, evecs = _eigh_device(P_bar, use_cpu=True)
        except Exception:
            U, S, _ = torch.linalg.svd(P_bar.to(torch.float64), full_matrices=False)
            U = U.to(P_bar.device, dtype=P_bar.dtype)
            S = S.to(P_bar.device, dtype=P_bar.dtype)
            idx = torch.argsort(S, descending=True)
            evecs = U[:, idx]; evals = S[idx]
    idx = torch.argsort(evals, descending=True)
    return evals[idx[:r]], evecs[:, idx[:r]]

@torch.no_grad()
def _grassmann_mean_basis(V_list: List[torch.Tensor],
                          q_per_client: List[int],
                          d_star: int,
                          weights: Optional[List[float]],
                          top_r: int) -> torch.Tensor:
    """
    投影矩阵平均（Fréchet/Karcher 近似）：取前 r 特征向量作为 B
    """
    assert len(V_list) == len(q_per_client)
    if weights is None:
        weights = [1.0] * len(V_list)
    ws = torch.tensor(weights, dtype=V_list[0].dtype, device=V_list[0].device)
    ws = ws / (ws.sum() + 1e-12)

    P_bar = V_list[0].new_zeros(d_star, d_star)
    for Vi, qi, wi in zip(V_list, q_per_client, ws):
        Qi = Vi[:, :qi]
        Qi, _ = torch.linalg.qr(_nan_guard(Qi), mode='reduced')  # [n_i, qi]
        Qi_z = _zero_embed_cols(Qi, d_star)                      # [d_star, qi]
        Pi = Qi_z @ Qi_z.transpose(0, 1)
        P_bar = P_bar + wi * _nan_guard(Pi)

    r = min(top_r, d_star)
    _, B = _safe_eigh(P_bar, r=r)                                # [d_star, r]
    B = torch.nn.functional.normalize(_nan_guard(B), dim=0, eps=1e-12)
    return B

@torch.no_grad()
def build_shared_basis_B(state_dicts_by_user: List[Tuple[Dict[str, torch.Tensor], int]],
                         energy_topk: Optional[int],
                         energy_ratio: float,
                         joint_q: Optional[int],
                         joint_r: Optional[int]) -> Dict[str, torch.Tensor]:
    """
    返回每层的共享谱基： B_dict[layer_key] = B ∈ R^{d_star × r_B}
    """
    assert len(state_dicts_by_user) > 0
    ref_sd = state_dicts_by_user[0][0]
    keys = list(ref_sd.keys())

    total = sum(n for _, n in state_dicts_by_user)
    sd_list = [sd for sd, _ in state_dicts_by_user]
    n_list = [n for _, n in state_dicts_by_user]
    weights_user = [float(n) / float(max(1, total)) for n in n_list]

    B_dict: Dict[str, torch.Tensor] = {}
    for k in keys:
        t0 = sd_list[0][k]
        if not (k.endswith(".weight") and (_is_linear_weight(t0) or _is_conv1d_weight(t0))):
            continue
        try:
            V_list, n_rows_list, q_list = [], [], []
            for sd in sd_list:
                W = sd[k]
                _, S, V, meta = _svd_weight(W)
                if energy_topk is not None:
                    qi = min(energy_topk, S.numel())
                else:
                    csum = torch.cumsum(_nan_guard(S), dim=0)
                    thr = energy_ratio * float(csum[-1].item() if csum.numel() > 0 else 0.0)
                    qi = int(torch.searchsorted(csum, thr).item() + 1) if csum.numel() > 0 else 1
                qi = max(1, min(qi, V.size(1)))
                V_list.append(V)
                n_rows_list.append(meta["n"])
                q_list.append(qi)

            d_star = max(n_rows_list)
            r_cap = min(q_list) if len(q_list) > 0 else 1
            q_for_B = joint_q or min(r_cap, 64)
            r_for_B = joint_r or min(r_cap, d_star, 64)

            B = _grassmann_mean_basis(
                V_list=V_list,
                q_per_client=[min(qi, q_for_B) for qi in q_list],
                d_star=d_star,
                weights=weights_user,
                top_r=r_for_B
            )
            B_dict[k] = B
        except Exception as e:
            print(f"[Build-B WARN] layer='{k}' failed: {type(e).__name__}: {e}. Skip.")
    print(f"[Build-B] built B for {len(B_dict)} layers.")
    return B_dict

# =======================
# Dist(span(W), B) penalty
# =======================
def strict_subspace_distance_penalty(model: nn.Module,
                                     B_dict: Dict[str, torch.Tensor],
                                     cap_with_B_rank: bool = True) -> torch.Tensor:
    """
    Dist^2(span(W), B) = q + r - 2 ||Q_W^T B_cut||_F^2    （等价数值形式）
    """
    device = next(model.parameters()).device
    total_pen = torch.zeros([], device=device)

    for name, param in model.named_parameters():
        if (not name.endswith(".weight")) or (name not in B_dict):
            continue
        if not (_is_linear_weight(param) or _is_conv1d_weight(param)):
            continue

        B_full = B_dict[name].to(param.device, dtype=param.dtype)  # [d_star, r_B]
        if _is_conv1d_weight(param):
            Cout, Cin, K = param.shape
            n_i = Cin * K
            W_flat = param.view(Cout, -1)
        else:
            Cout, Cin = param.shape
            n_i = Cin
            W_flat = param

        r_B = B_full.shape[1]
        B_cut = B_full[:n_i, :r_B]                                  # [n_i, r_B]

        Q_full, _ = torch.linalg.qr(W_flat.transpose(0, 1), mode='reduced')  # [n_i, min(n_i, Cout)]
        if cap_with_B_rank:
            q_w = min(Q_full.shape[1], r_B)
            Q_W = Q_full[:, :q_w]
        else:
            q_w = Q_full.shape[1]
            Q_W = Q_full

        r = B_cut.shape[1]
        M = Q_W.transpose(0, 1) @ B_cut
        fro2 = torch.sum(M * M)
        dist2 = q_w + r - 2.0 * fro2
        total_pen = total_pen + dist2

    return total_pen

# =======================
# FedAvg aggregation (核心改进)
# =======================
@torch.no_grad()
def fedavg_aggregate(global_model: nn.Module,
                     local_models_dict: Dict[str, nn.Module],
                     weights_dict: Dict[str, float]):
    """
    标准 FedAvg：按样本数加权平均本地模型参数
    这是改进的关键：保留本地模型学到的具体参数值！
    """
    total_weight = sum(weights_dict.values())
    if total_weight == 0:
        return

    # 归一化权重
    norm_weights = {u: w / total_weight for u, w in weights_dict.items()}

    global_dict = global_model.state_dict()

    for key in global_dict.keys():
        # 加权平均
        global_dict[key] = sum(
            norm_weights[u] * local_models_dict[u].state_dict()[key].to(global_dict[key].device)
            for u in local_models_dict.keys()
        )

    global_model.load_state_dict(global_dict)
    print(f"[FedAvg] Aggregated {len(local_models_dict)} local models")

# =======================
# Optional: Refine with B regularization
# =======================
def refine_with_B_regularization(model: nn.Module,
                                 B_dict: Dict[str, torch.Tensor],
                                 train_data_loader: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
                                 steps: int = 50,
                                 lr: float = 1e-4,
                                 lambda_B: float = 0.01,
                                 weight_decay: float = 0.0) -> float:
    """
    可选的微调步骤：用 B 正则化来约束模型
    - 如果有 train_data_loader：MSE + lambda_B * Dist(W, B)
    - 如果没有数据：仅 Dist(W, B)
    """
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    loss_fn = nn.MSELoss()
    last_loss = 0.0

    for step in range(max(1, steps)):
        opt.zero_grad()

        # B 正则化项
        B_penalty = strict_subspace_distance_penalty(model, B_dict, cap_with_B_rank=True)

        if train_data_loader is not None and len(train_data_loader) > 0:
            # 有数据：MSE + B 正则
            X, y = random.choice(train_data_loader)
            y_hat = model(X)
            mse_loss = loss_fn(y_hat, y)
            total_loss = mse_loss + lambda_B * B_penalty
        else:
            # 无数据：仅 B 正则
            total_loss = B_penalty

        total_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(total_loss.detach().cpu().item())

    return last_loss

# =======================
# Local task training (per user)
# =======================
def local_task_train_once(model: nn.Module,
                          device: torch.device,
                          train_x: torch.Tensor,
                          train_y: torch.Tensor,
                          lr: float = 1e-3,
                          local_epochs: int = 1,
                          batch_size: int = 128) -> float:
    """仅 MSE 任务训练（个性化拟合阶段）"""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    X = to_tensor(train_x).float().to(device)
    y = to_tensor(train_y).float().to(device)
    if y.ndim == 1:
        y = y.unsqueeze(-1)

    last_epoch_loss = 0.0
    for _ in range(local_epochs):
        epoch_loss = 0.0; count = 0
        for xb, yb, _, _ in iterate_minibatches(X, y, batch_size):
            opt.zero_grad()
            y_hat = model(xb)
            loss = loss_fn(y_hat, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            epoch_loss += loss.item() * xb.size(0); count += xb.size(0)
        last_epoch_loss = epoch_loss / max(1, count)
    return last_epoch_loss

# =======================
# Training loop (IMPROVED: FedAvg + optional B regularization)
# =======================
def train_global_recon_from_B_improved(
    TRAIN_USERS: List[str],
    rounds: int = 20,

    # ① 本地任务训练
    local_epochs: int = 1,
    lr_task: float = 1e-3,
    batch_size: int = 128,

    # ③ 全局模型重建策略（改进）
    use_fedavg: bool = True,           # 【核心改进】先用 FedAvg
    use_B_regularization: bool = False, # 是否在 FedAvg 后用 B 正则化微调
    B_refine_steps: int = 50,          # B 正则化步数
    B_refine_lr: float = 1e-4,
    lambda_B: float = 0.01,            # B 正则化权重
    refine_weight_decay: float = 0.0,

    # 验证
    batch_size_eval: int = 1024,

    # 模型结构
    hid: int = 64,
    levels: int = 5,
    ksize: int = 3,
    dropout: float = 0.1,
    device: Optional[str] = None,

    # 数据时间窗
    train_start: str = '2013-01-01',
    train_end: str = '2013-03-31',
    val_start: str = '2013-03-31',
    val_end: str = '2013-04-30',

    # 客户端采样比例（用于①本地任务训练）
    frac: float = 1.0,

    # 构建 B 的超参（可选，仅当 use_B_regularization=True 时使用）
    energy_topk: Optional[int] = None,
    energy_ratio: float = 0.90,
    joint_q: Optional[int] = None,
    joint_r: Optional[int] = None,

    # 保存
    save_root: str = "./checkpoints_global_improved",
):
    """
    改进版全局重建流程：
      ① 各用户本地任务训练（仅 MSE）
      ② 【核心改进】FedAvg 聚合本地模型 → 得到全局模型
      ③ 【可选】从本地模型构建共享谱基 B，用 B 正则化微调全局模型

    关键优势：
      - FedAvg 保留了本地模型学到的具体参数值（不仅是子空间方向）
      - 每一轮都能直接获得较好的全局模型
      - B 正则化作为可选的额外约束，进一步对齐子空间
    """
    os.makedirs(os.path.abspath(save_root), exist_ok=True)
    device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 初始化：本地模型（同结构）和全局模型
    global_template = TCNRegressor(hid=hid, levels=levels, ksize=ksize, dropout=dropout).to(device)
    local_models: Dict[str, nn.Module] = {
        u: TCNRegressor(hid=hid, levels=levels, ksize=ksize, dropout=dropout).to(device)
        for u in TRAIN_USERS
    }
    for u in TRAIN_USERS:
        local_models[u].load_state_dict(global_template.state_dict())

    global_model = TCNRegressor(hid=hid, levels=levels, ksize=ksize, dropout=dropout).to(device)
    global_model.load_state_dict(global_template.state_dict())

    # 缓存训练数据
    user_train_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for u in TRAIN_USERS:
        tx, ty = get_data(u, train_start, train_end)
        user_train_cache[u] = (tx, ty)

    best_val_mse: Optional[float] = None
    best_round: int = -1
    best_path: Optional[str] = None

    for r in range(1, rounds + 1):
        # 采样活跃客户端用于①本地训练
        if frac >= 1.0:
            active_users = TRAIN_USERS
        else:
            m = max(1, int(round(len(TRAIN_USERS) * frac)))
            active_users = random.sample(TRAIN_USERS, m)

        # ① 本地任务训练（仅 MSE）
        task_loss_sum, task_count = 0.0, 0
        user_sample_counts: Dict[str, int] = {}

        for u in active_users:
            tx, ty = user_train_cache[u]
            loss_u = local_task_train_once(local_models[u], device, tx, ty,
                                           lr=lr_task, local_epochs=local_epochs, batch_size=batch_size)
            n_u = int(to_tensor(tx).shape[0])
            user_sample_counts[u] = n_u
            task_loss_sum += loss_u * n_u
            task_count += n_u
        avg_task_loss = task_loss_sum / max(1, task_count)

        # ② 【核心改进】FedAvg 聚合
        if use_fedavg:
            fedavg_aggregate(
                global_model=global_model,
                local_models_dict={u: local_models[u] for u in active_users},
                weights_dict=user_sample_counts
            )

        # ③ 【可选】构建 B 并用 B 正则化微调
        if use_B_regularization:
            # 构建共享 B
            all_states_and_sizes: List[Tuple[Dict[str, torch.Tensor], int]] = []
            for u in TRAIN_USERS:
                tx, _ = user_train_cache[u]
                n_u = int(to_tensor(tx).shape[0])
                all_states_and_sizes.append(
                    ({k: v.detach().clone() for k, v in local_models[u].state_dict().items()}, n_u)
                )
            B_dict = build_shared_basis_B(
                state_dicts_by_user=all_states_and_sizes,
                energy_topk=energy_topk, energy_ratio=energy_ratio,
                joint_q=joint_q, joint_r=joint_r
            )

            # B 正则化微调
            last_B_loss = refine_with_B_regularization(
                model=global_model,
                B_dict=B_dict,
                train_data_loader=None,  # 无数据微调
                steps=B_refine_steps,
                lr=B_refine_lr,
                lambda_B=lambda_B,
                weight_decay=refine_weight_decay
            )
        else:
            last_B_loss = 0.0

        # FedAvg 对齐口径的验证（逐用户 MSE -> 取平均）
        _, val_mse = eval_global_per_user_mean(
            model=global_model, device=device,
            USERS=TRAIN_USERS, val_start=val_start, val_end=val_end,
            batch_size_eval=batch_size_eval
        )

        status = "FedAvg" if use_fedavg else "Random"
        if use_B_regularization:
            status += f"+B(λ={lambda_B})"

        print(f"[Round {r:02d}] Task(MSE)_avg={avg_task_loss:.6f} | B_loss={last_B_loss:.6f} | "
              f"Global VAL(per-user mean) MSE={val_mse:.6f} | Method={status} | act={len(active_users)}/{len(TRAIN_USERS)}")

        # 保存最佳全局模型
        if (best_val_mse is None) or (np.isfinite(val_mse) and val_mse < best_val_mse):
            best_val_mse = val_mse
            best_round = r
            path = os.path.join(save_root, f"best_global_round_{r:02d}.pth")
            torch.save({"state_dict": global_model.state_dict(),
                        "round": r,
                        "val_mse": best_val_mse}, path)
            best_path = os.path.abspath(path)

    print(f"\n{'='*60}")
    print(f"[DONE] Best Global VAL (per-user mean) MSE={best_val_mse:.6f} at round {best_round:02d}")
    if best_path:
        print(f"[SAVED] Best global model: {best_path}")
    print(f"{'='*60}\n")

    return {
        "global_model": global_model,
        "best_val_mse": best_val_mse,
        "best_round": best_round,
        "save_path": best_path,
    }

# =======================
# Entry
# =======================
if __name__ == "__main__":
    root = 'E:/new data/PycharmProjects/poisoned_model/data/trainable'
    all_paths = get_all_csv_paths(root)
    TRAIN_USERS = all_paths[0:10]
    print(f"Users: {len(TRAIN_USERS)}")

    print("\n" + "="*60)
    print("改进版全局重建：FedAvg + 可选B正则化")
    print("="*60 + "\n")

    train_global_recon_from_B_improved(
        TRAIN_USERS=TRAIN_USERS,
        rounds=100,

        # ① 本地任务训练
        local_epochs=5,
        lr_task=1e-3,
        batch_size=64,

        # ③ 全局重建策略（改进）
        use_fedavg=True,              # 【推荐】使用 FedAvg，每轮都能直接重建得很好
        use_B_regularization=False,   # 可选：是否额外用 B 正则化（通常 FedAvg 已经足够好）
        B_refine_steps=50,            # B 正则化步数（仅当 use_B_regularization=True）
        B_refine_lr=1e-4,
        lambda_B=0.01,                # B 正则化权重
        refine_weight_decay=0.0,

        # 评估（与 FedAvg 口径一致：逐用户均值）
        batch_size_eval=64,

        # 模型结构
        hid=128, levels=7, ksize=5, dropout=0.1,

        # 数据时间窗
        train_start='2013-01-01', train_end='2013-02-01',
        val_start='2013-02-01',   val_end='2013-03-01',

        # 客户端采样比例
        frac=1.0,

        # B 构建超参（仅当 use_B_regularization=True 时使用）
        energy_topk=None,
        energy_ratio=0.90,
        joint_q=None,
        joint_r=None,

        # 保存
        save_root="./checkpoints_global_improved",
    )
