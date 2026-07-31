# train.py
# MVIB-PoE + (soft-label) prototype alignment + OSD-like quota unknown detection (Epoch-Quota, ORACLE lambda)
# - Classifier head is K+1 (unknown logit at index K_known)
# - Unknown selection: bottom quota of max_prob_over_known (same rule for train/val/test)
# - TRAIN unknown selection is epoch-level (global over target-train set)
# - lambda is ORACLE: computed from target-train mapped labels (known ratio)
# - Open-set loss:
#     (1) original: suppress confidence on selected-unknown + boost confidence on selected-known
#     (2) added:   Rt_u,K+1 - lam_known * Rs_u,K+1
#                 where risks are CE-to-unknown: -log p_unk(x) with p_unk clamped to (eps,1)

import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from utils import (
    set_seed,
    load_mat_X_gnd,
    fit_normalizers,
    SourceDataset,
    TargetDataset,
    TargetEvalDataset,
    to_device,
    split_osda_baseline_protocol,
    print_osda_split_stats,
    split_target_train_val_test,
)
from model import MVIBPoEVAE, MVIBConfig


# -------------------------
# pretty printing (percent, 4 decimals)
# -------------------------
def _pct(x: float) -> float:
    return 100.0 * float(x)

def fmt_pct(x: float) -> str:
    return f"{_pct(x):.4f}%"

def fmt_f(x: float, nd: int = 4) -> str:
    return f"{float(x):.{nd}f}"


# -------------------------
# wrappers
# -------------------------
class SourceDatasetWithPos(Dataset):
    """
    Wrap SourceDataset to also return a stable position index 'pos'
    so we can use epoch-level masks (unk_mask_s_epoch[pos]).
    """
    def __init__(self, base_ds: Dataset):
        self.base = base_ds

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i: int):
        xsA, xsB, ys = self.base[i]
        return xsA, xsB, ys, torch.tensor(i).long()


# -------------------------
# helpers
# -------------------------
def compute_source_prototypes(mu_s: torch.Tensor, y_s: torch.Tensor, K_known: int, eps: float = 1e-12):
    onehot = F.one_hot(y_s, num_classes=K_known).float()  # [Bs,K]
    cnt = onehot.sum(dim=0) + eps                         # [K]
    proto = (onehot.t() @ mu_s) / cnt.unsqueeze(1)        # [K,z]
    return proto


def proto_align_loss(mu_s: torch.Tensor, y_s: torch.Tensor,
                     mu_t: torch.Tensor, p_t_known: torch.Tensor,
                     K_known: int, loss_type: str = "mse", eps: float = 1e-12):
    # p_t_known: [Bt, K_known]
    proto_s = compute_source_prototypes(mu_s, y_s, K_known, eps=eps)

    w = p_t_known[:, :K_known]
    cnt_t = w.sum(dim=0) + eps
    proto_t = (w.t() @ mu_t) / cnt_t.unsqueeze(1)

    if loss_type == "mse":
        return ((proto_t - proto_s) ** 2).mean()
    elif loss_type == "cos":
        a = F.normalize(proto_s, dim=1)
        b = F.normalize(proto_t, dim=1)
        return (1.0 - (a * b).sum(dim=1)).mean()
    else:
        raise ValueError("proto_loss must be mse or cos")


def _compute_quota(N: int,
                   lam: float,
                   min_abs: int,
                   max_abs: int,
                   min_ratio: float,
                   max_ratio: float):
    if N <= 0:
        return 0, 0, 0, 0

    quota_hat = int(round((1.0 - float(lam)) * N))

    min_by_ratio = int(round(float(min_ratio) * N))
    max_by_ratio = int(round(float(max_ratio) * N))

    q_min = max(int(min_abs), int(min_by_ratio))
    q_max = min(int(max_abs), int(max_by_ratio))

    q_max = min(q_max, N)
    q_min = min(q_min, q_max)

    quota = int(np.clip(quota_hat, q_min, q_max))
    return quota, quota_hat, q_min, q_max


def select_unknown_by_quota(max_prob: torch.Tensor,
                            lam: float,
                            min_abs: int,
                            max_abs: int,
                            min_ratio: float,
                            max_ratio: float,
                            exclude_conf: float = 1.0):
    """
    Select unknown mask by picking smallest max_prob (over known classes).
    """
    device = max_prob.device
    N = int(max_prob.numel())
    if N == 0:
        return torch.zeros((0,), dtype=torch.bool, device=device), 0, {
            "N": 0, "pool": 0, "quota_hat": 0, "quota": 0, "qmin": 0, "qmax": 0
        }

    if float(exclude_conf) < 1.0:
        pool_mask = (max_prob < float(exclude_conf))
    else:
        pool_mask = torch.ones((N,), dtype=torch.bool, device=device)

    idx_pool = torch.where(pool_mask)[0]
    pool_n = int(idx_pool.numel())

    quota, quota_hat, qmin, qmax = _compute_quota(
        N=N, lam=lam,
        min_abs=min_abs, max_abs=max_abs,
        min_ratio=min_ratio, max_ratio=max_ratio,
    )

    # Anti-forcing
    if pool_n < int(min_abs):
        return torch.zeros((N,), dtype=torch.bool, device=device), 0, {
            "N": N, "pool": pool_n, "quota_hat": quota_hat, "quota": 0, "qmin": qmin, "qmax": qmax
        }

    quota = min(quota, pool_n)
    if quota <= 0:
        return torch.zeros((N,), dtype=torch.bool, device=device), 0, {
            "N": N, "pool": pool_n, "quota_hat": quota_hat, "quota": 0, "qmin": qmin, "qmax": qmax
        }

    mp_pool = max_prob[idx_pool]
    _, rel_idx = torch.topk(mp_pool, k=quota, largest=False)  # smallest max_prob
    sel_idx = idx_pool[rel_idx]

    unk_mask = torch.zeros((N,), dtype=torch.bool, device=device)
    unk_mask[sel_idx] = True

    return unk_mask, int(unk_mask.sum().item()), {
        "N": N, "pool": pool_n, "quota_hat": int(quota_hat), "quota": int(quota), "qmin": int(qmin), "qmax": int(qmax)
    }


# -------------------------
# epoch-level scoring
# -------------------------
@torch.no_grad()
def score_target_epoch(model: MVIBPoEVAE,
                       loader_score: DataLoader,
                       device: torch.device,
                       vB: int,
                       vC: int,
                       K_known: int,
                       soft_temp: float = 1.0):
    """
    Returns:
      mp_epoch: Tensor [Nt_train] where mp_epoch[pos] = max_prob_over_known for that sample.
    """
    model.eval()
    Nt = len(loader_score.dataset)
    mp_epoch = torch.zeros((Nt,), dtype=torch.float32, device=device)

    for xtB, xtC, pos in loader_score:
        xtB, xtC, pos = to_device((xtB, xtC, pos), device)
        mu_t, _, _ = model.joint_posterior({vB: xtB, vC: xtC})
        logits = model.classifier(mu_t)  # [B, K+1]
        if soft_temp != 1.0:
            logits = logits / soft_temp
        p = torch.softmax(logits, dim=1)
        p_known = p[:, :K_known]  # only known dims
        mp, _ = p_known.max(dim=1)
        mp_epoch[pos] = mp.detach()

    return mp_epoch


@torch.no_grad()
def score_source_epoch(model: MVIBPoEVAE,
                       loader_score: DataLoader,
                       device: torch.device,
                       vA: int,
                       vB: int,
                       K_known: int,
                       soft_temp: float = 1.0):
    """
    Returns:
      mp_epoch: Tensor [Ns] where mp_epoch[pos] = max_prob_over_known for that source sample.
    """
    model.eval()
    Ns = len(loader_score.dataset)
    mp_epoch = torch.zeros((Ns,), dtype=torch.float32, device=device)

    for xsA, xsB, ys, pos in loader_score:
        xsA, xsB, ys, pos = to_device((xsA, xsB, ys, pos), device)
        mu_s, _, _ = model.joint_posterior({vA: xsA, vB: xsB})
        logits = model.classifier(mu_s)  # [B, K+1]
        if soft_temp != 1.0:
            logits = logits / soft_temp
        p = torch.softmax(logits, dim=1)
        p_known = p[:, :K_known]
        mp, _ = p_known.max(dim=1)
        mp_epoch[pos] = mp.detach()

    return mp_epoch


# -------------------------
# Unified eval (same rule as training)
# -------------------------
@torch.no_grad()
def evaluate_osda_quota(model: MVIBPoEVAE,
                        loader_eval: DataLoader,
                        device: torch.device,
                        vB: int,
                        vC: int,
                        K_known: int,
                        lam_eval: float,
                        min_abs: int,
                        max_abs: int,
                        min_ratio: float,
                        max_ratio: float,
                        exclude_conf: float):
    """
    Evaluation uses the SAME quota rule:
      - compute max_prob over KNOWN dims only
      - argmax over KNOWN dims only
      - then assign unknown_id to selected quota samples
    """
    model.eval()
    unknown_id = K_known

    all_maxprob, all_argmax, all_y = [], [], []

    for xb, xc, y in loader_eval:
        xb, xc, y = to_device((xb, xc, y), device)
        mu, _, _ = model.joint_posterior({vB: xb, vC: xc})
        logits = model.classifier(mu)  # [B, K+1]
        p = torch.softmax(logits, dim=1)
        p_known = p[:, :K_known]
        mp, am = p_known.max(dim=1)
        all_maxprob.append(mp)
        all_argmax.append(am)
        all_y.append(y)

    if len(all_y) == 0:
        return 0.0, 0.0, 0.0, 0, 0, 0, 0, 0

    maxprob = torch.cat(all_maxprob, dim=0)
    argmax = torch.cat(all_argmax, dim=0)
    ytrue = torch.cat(all_y, dim=0)

    unk_mask, predUNK, info = select_unknown_by_quota(
        max_prob=maxprob,
        lam=lam_eval,
        min_abs=min_abs,
        max_abs=max_abs,
        min_ratio=min_ratio,
        max_ratio=max_ratio,
        exclude_conf=exclude_conf,
    )

    ypred = argmax.clone()
    ypred[unk_mask] = unknown_id

    correct_k = torch.zeros(K_known, dtype=torch.long, device=device)
    total_k = torch.zeros(K_known, dtype=torch.long, device=device)

    for k in range(K_known):
        mk = (ytrue == k)
        if mk.any():
            total_k[k] += mk.sum()
            correct_k[k] += (ypred[mk] == ytrue[mk]).sum()

    acc_k = correct_k.float() / torch.clamp(total_k.float(), min=1.0)
    OS_macro = float(acc_k.mean().item())

    mu_unk = (ytrue == unknown_id)
    unk_total = int(mu_unk.sum().item())
    unk_correct = int((ypred[mu_unk] == unknown_id).sum().item()) if unk_total > 0 else 0
    UNK = float(unk_correct / max(1, unk_total))

    HOS = 0.0 if (OS_macro + UNK) == 0 else float(2 * OS_macro * UNK / (OS_macro + UNK))

    known_total = int(total_k.sum().item())
    return OS_macro, UNK, HOS, known_total, unk_total, int(predUNK), int(info["pool"]), int(info["quota_hat"])


def main(args):
    set_seed(args.split_seed)

    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    if args.device == "cuda" and device.type != "cuda":
        print("[Warn] CUDA not available, using CPU instead.\n")

    # -------------------------
    # load data
    # -------------------------
    views_all, labels0 = load_mat_X_gnd(args.mat_path)
    C = int(labels0.max() + 1)

    vA, vB, vC = args.views
    view_input_dims = {
        vA: views_all[vA].shape[1],
        vB: views_all[vB].shape[1],
        vC: views_all[vC].shape[1],
    }

    print(f"Selected views: {args.views} dims: {[view_input_dims[vA], view_input_dims[vB], view_input_dims[vC]]}")
    print(f"Num samples: {labels0.shape[0]}, Num original classes: {C}\n")

    # -------------------------
    # OSDA base split (fixed)
    # -------------------------
    src_idx, tgt_idx_all, y_tgt_eval_all, K_known, unknown_id = split_osda_baseline_protocol(
        labels0=labels0,
        seed=args.split_seed,
        known_max_label_1based=args.unk_th,
        base_src_frac=args.base_src_frac,
    )
    print_osda_split_stats(labels0, src_idx, tgt_idx_all, y_tgt_eval_all, K_known, unknown_id)

    # -------------------------
    # Strict target train/val/test split (fixed)
    # -------------------------
    train_frac = 1.0 - args.val_frac - args.test_frac
    if train_frac <= 0:
        raise ValueError("val_frac + test_frac must be < 1.0")

    tgt_idx_train, y_train, tgt_idx_val, y_val, tgt_idx_test, y_test = split_target_train_val_test(
        tgt_idx_all=tgt_idx_all,
        y_tgt_eval=y_tgt_eval_all,
        train_frac=train_frac,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        seed=args.split_seed,
    )

    print("========== Strict Target Split ==========")
    print(f"Target all: {len(tgt_idx_all)} (train={len(tgt_idx_train)}, val={len(tgt_idx_val)}, test={len(tgt_idx_test)})")
    if len(y_train) > 0:
        print(f"unk ratio train={fmt_pct((y_train==unknown_id).mean())}")
    if len(y_val) > 0:
        print(f"unk ratio val  ={fmt_pct((y_val==unknown_id).mean())}")
    if len(y_test) > 0:
        print(f"unk ratio test ={fmt_pct((y_test==unknown_id).mean())}")
    print("========================================\n")

    # -------------------------
    # ORACLE lambda (known ratio) computed from target-train mapped labels
    # -------------------------
    if len(y_train) == 0:
        lam_oracle = 1.0
    else:
        unk_ratio_train = float((y_train == unknown_id).mean())
        lam_oracle = float(np.clip(1.0 - unk_ratio_train, 0.0, 1.0))
    print(f"[Oracle lambda] lambda_known_ratio={fmt_pct(lam_oracle)} (computed from target-train mapped labels)\n")

    # -------------------------
    # normalization (fit on source only)
    # -------------------------
    norms = fit_normalizers(views_all, selected_views=[vA, vB, vC], fit_idx=src_idx)

    # -------------------------
    # datasets / loaders (fixed splits)
    # -------------------------
    ds_s_base = SourceDataset(views_all, labels0, src_idx, view_a=vA, view_b=vB, normalizers=norms)
    ds_s = SourceDatasetWithPos(ds_s_base)  # add pos

    ds_t_train = TargetDataset(views_all, tgt_idx_train, view_b=vB, view_c=vC, normalizers=norms)
    ds_val = TargetEvalDataset(views_all, y_val, tgt_idx_val, view_b=vB, view_c=vC, normalizers=norms)
    ds_test = TargetEvalDataset(views_all, y_test, tgt_idx_test, view_b=vB, view_c=vC, normalizers=norms)

    # training loaders
    loader_s = DataLoader(ds_s, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)
    loader_t = DataLoader(ds_t_train, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)

    # scoring loaders (epoch-level)
    loader_s_score = DataLoader(ds_s, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=0)
    loader_t_score = DataLoader(ds_t_train, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=0)

    loader_val = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=0)
    loader_test = DataLoader(ds_test, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=0)

    # -------------------------
    # multi-run
    # -------------------------
    run_records = []  # list of dict: {run_seed, OS, UNK, HOS, best_epoch}

    for run in range(args.n_runs):
        run_seed = args.seed0 + run
        set_seed(run_seed)

        enc_hidden = {vA: [512, 256], vB: [256, 128], vC: [256, 128]}
        dec_hidden = {vA: [256, 512], vB: [128, 256], vC: [128, 256]}
        mcfg = MVIBConfig(z_dim=args.z_dim, beta=args.beta, recon_type={vA: "mse", vB: "mse", vC: "mse"})

        model = MVIBPoEVAE(
            view_input_dims=view_input_dims,
            enc_hidden=enc_hidden,
            dec_hidden=dec_hidden,
            num_classes=K_known + 1,
            cfg=mcfg,
        ).to(device)

        optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        it_t = iter(loader_t)

        best_val_hos = -1.0
        best_epoch = -1
        best_state = None
        best_val_metrics = None

        for epoch in range(1, args.epochs + 1):

            # =========================================================
            # (A) Epoch-level scoring -> epoch-level unknown masks
            # =========================================================
            do_open = (args.lambda_open > 0) and (epoch >= args.open_warmup)

            # --- target epoch mask ---
            unk_mask_t_epoch = torch.zeros((len(ds_t_train),), dtype=torch.bool, device=device)
            unk_n_t_epoch = 0
            sel_info_t = {"pool": 0, "quota_hat": 0, "quota": 0}

            if do_open and len(ds_t_train) > 0:
                mp_t_epoch = score_target_epoch(
                    model=model,
                    loader_score=loader_t_score,
                    device=device,
                    vB=vB,
                    vC=vC,
                    K_known=K_known,
                    soft_temp=args.soft_temp,
                )
                unk_mask_t_epoch, unk_n_t_epoch, sel_info_t = select_unknown_by_quota(
                    max_prob=mp_t_epoch.detach(),
                    lam=lam_oracle,
                    min_abs=args.open_min_target,
                    max_abs=args.open_max_target,
                    min_ratio=args.open_min_ratio,
                    max_ratio=args.open_max_ratio,
                    exclude_conf=args.unk_exclude_conf,
                )

            # --- source epoch mask ---
            unk_mask_s_epoch = torch.zeros((len(ds_s),), dtype=torch.bool, device=device)
            unk_n_s_epoch = 0
            sel_info_s = {"pool": 0, "quota_hat": 0, "quota": 0}

            if do_open and len(ds_s) > 0:
                mp_s_epoch = score_source_epoch(
                    model=model,
                    loader_score=loader_s_score,
                    device=device,
                    vA=vA,
                    vB=vB,
                    K_known=K_known,
                    soft_temp=args.soft_temp,
                )
                unk_mask_s_epoch, unk_n_s_epoch, sel_info_s = select_unknown_by_quota(
                    max_prob=mp_s_epoch.detach(),
                    lam=lam_oracle,
                    min_abs=0,
                    max_abs=args.open_max_target,
                    min_ratio=args.open_min_ratio,
                    max_ratio=args.open_max_ratio,
                    exclude_conf=1.0,
                )

            # =========================================================
            # (B) Training
            # =========================================================
            model.train()

            for step, batch_s in enumerate(loader_s):
                try:
                    batch_t = next(it_t)
                except StopIteration:
                    it_t = iter(loader_t)
                    batch_t = next(it_t)

                xsA, xsB, ys, pos_s = to_device(batch_s, device)
                xtB, xtC, pos_t = to_device(batch_t, device)

                view_x_s = {vA: xsA, vB: xsB}
                view_x_t = {vB: xtB, vC: xtC}

                optim.zero_grad()

                # IB losses
                L_ib_s, _ = model.loss_ib(view_x_s)
                L_ib_t, _ = model.loss_ib(view_x_t)

                # source cls
                L_cls, log_c = model.loss_cls_source(view_x_s, ys, use_mu=True)

                # posteriors
                mu_s, _, _ = model.joint_posterior(view_x_s)
                mu_t, _, _ = model.joint_posterior(view_x_t)

                # logits / probs
                logits_s = model.classifier(mu_s)  # [Bs, K+1]
                logits_t = model.classifier(mu_t)  # [Bt, K+1]
                if args.soft_temp != 1.0:
                    logits_s = logits_s / args.soft_temp
                    logits_t = logits_t / args.soft_temp

                p_s = torch.softmax(logits_s, dim=1)
                p_t = torch.softmax(logits_t, dim=1)

                # max_prob over KNOWN dims only
                p_s_known = p_s[:, :K_known]
                p_t_known = p_t[:, :K_known]
                max_prob_s, _ = p_s_known.max(dim=1)
                max_prob_t, _ = p_t_known.max(dim=1)

                # ------------------------- proto alignment -------------------------
                L_proto = torch.zeros([], device=device)
                lam_proto = 0.0
                proto_n = 0

                known_mask_conf = (max_prob_t >= args.proto_conf)
                proto_n = int(known_mask_conf.sum().item())

                if (args.lambda_proto > 0) and (epoch >= args.proto_warmup) and (proto_n >= args.proto_min_target):
                    ramp = min(1.0, float(epoch - args.proto_warmup) / float(max(1, args.proto_ramp)))
                    lam_proto = args.lambda_proto * ramp

                    p_sel = p_t_known[known_mask_conf]
                    mu_t_sel = mu_t[known_mask_conf]
                    if args.detach_soft:
                        p_sel = p_sel.detach()

                    L_proto = proto_align_loss(mu_s, ys, mu_t_sel, p_sel, K_known, loss_type=args.proto_loss)

                # ------------------------- OPEN -------------------------
                L_open = torch.zeros([], device=device)
                lam_open = 0.0

                if do_open:
                    ramp = min(1.0, float(epoch - args.open_warmup) / float(max(1, args.open_ramp)))
                    lam_open = args.lambda_open * ramp

                    # (1) original open loss
                    if unk_n_t_epoch >= args.open_min_target:
                        unk_mask_t = unk_mask_t_epoch[pos_t]  # [Bt]
                        kn_mask_t = ~unk_mask_t
                        if unk_mask_t.any() and kn_mask_t.any():
                            mp_unk = max_prob_t[unk_mask_t]
                            L_unk = mp_unk.mean()

                            mp_kn = torch.clamp(max_prob_t[kn_mask_t], 1e-6, 1.0)
                            L_kn = (-torch.log(mp_kn)).mean()

                            L_open = L_unk + args.osd_known_weight * L_kn

                    # (2) risk difference (batch proxy with epoch-level masks)
                    eps = 1e-12
                    unk_idx = K_known

                    if unk_n_t_epoch >= args.open_min_target:
                        unk_mask_t = unk_mask_t_epoch[pos_t]
                        if unk_mask_t.any():
                            p_unk_t = torch.clamp(p_t[:, unk_idx], min=eps, max=1.0)
                            Rt_u_batch = (-torch.log(p_unk_t[unk_mask_t])).mean()
                        else:
                            Rt_u_batch = torch.zeros([], device=device)
                    else:
                        Rt_u_batch = torch.zeros([], device=device)

                    if unk_n_s_epoch > 0:
                        unk_mask_s = unk_mask_s_epoch[pos_s]
                        if unk_mask_s.any():
                            p_unk_s = torch.clamp(p_s[:, unk_idx], min=eps, max=1.0)
                            Rs_u_batch = (-torch.log(p_unk_s[unk_mask_s])).mean()
                        else:
                            Rs_u_batch = torch.zeros([], device=device)
                    else:
                        Rs_u_batch = torch.zeros([], device=device)

                    risk_diff_batch = Rt_u_batch - float(lam_oracle) * Rs_u_batch
                    L_open = L_open + 0.1 * risk_diff_batch

                # ------------------------- total -------------------------
                loss = (
                    L_ib_s + L_ib_t
                    + args.lambda_cls * L_cls
                    + lam_proto * L_proto
                    + lam_open * L_open
                )
                loss.backward()
                optim.step()

                if step % args.log_interval == 0:
                    cls_acc = float(log_c["cls_acc"].item()) if "cls_acc" in log_c else 0.0
                    print(
                        f"[run_seed={run_seed}] [E{epoch:03d} S{step:05d}] "
                        f"loss={fmt_f(loss.item())} "
                        f"L_cls={fmt_f(L_cls.item())} accS={fmt_pct(cls_acc)} "
                        f"open_t_unk_epoch={unk_n_t_epoch} qhat_t={sel_info_t.get('quota_hat', 0)} "
                        f"open_s_unk_epoch={unk_n_s_epoch} qhat_s={sel_info_s.get('quota_hat', 0)} "
                        f"lam_open={fmt_pct(lam_open)} L_open={fmt_f(L_open.item())} "
                        f"lam_proto={fmt_pct(lam_proto)} L_proto={fmt_f(L_proto.item())} proto_n={proto_n}"
                    )

            # ------------------------- VAL -------------------------
            if epoch % args.eval_every == 0:
                OSv, UNKv, HOSv, known_nv, unk_nv, predUNKv, poolv, qhatv = evaluate_osda_quota(
                    model=model,
                    loader_eval=loader_val,
                    device=device,
                    vB=vB,
                    vC=vC,
                    K_known=K_known,
                    lam_eval=lam_oracle,
                    min_abs=args.eval_min_unk,
                    max_abs=args.eval_max_unk,
                    min_ratio=args.eval_min_ratio,
                    max_ratio=args.eval_max_ratio,
                    exclude_conf=args.unk_exclude_conf,
                )

                if HOSv > best_val_hos:
                    best_val_hos = HOSv
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_val_metrics = (OSv, UNKv, HOSv, known_nv, unk_nv, predUNKv)

        # ------------------------- BEST@VAL + TEST -------------------------
        if best_state is None:
            print(f"[Error] best_state is None for run_seed={run_seed} (val set may be empty).")
            continue

        OSv, UNKv, HOSv, known_nv, unk_nv, predUNKv = best_val_metrics
        print(
            f"[BEST@VAL run_seed={run_seed}] epoch={best_epoch} | "
            f"OS={fmt_pct(OSv)} UNK={fmt_pct(UNKv)} HOS={fmt_pct(HOSv)} "
            f"(known={known_nv}, unk={unk_nv}, predUNK={predUNKv}, lam_oracle={fmt_pct(lam_oracle)})"
        )

        model.load_state_dict(best_state, strict=True)
        OSt, UNKt, HOSt, known_nt, unk_nt, predUNKt, poolt, qhatt = evaluate_osda_quota(
            model=model,
            loader_eval=loader_test,
            device=device,
            vB=vB,
            vC=vC,
            K_known=K_known,
            lam_eval=lam_oracle,
            min_abs=args.eval_min_unk,
            max_abs=args.eval_max_unk,
            min_ratio=args.eval_min_ratio,
            max_ratio=args.eval_max_ratio,
            exclude_conf=args.unk_exclude_conf,
        )
        print(
            f"[TEST run_seed={run_seed}] best@E{best_epoch} | "
            f"OS={fmt_pct(OSt)} UNK={fmt_pct(UNKt)} HOS={fmt_pct(HOSt)} "
            f"(known={known_nt}, unk={unk_nt}, predUNK={predUNKt}, pool={poolt}, qhat={qhatt}, lam_oracle={fmt_pct(lam_oracle)})\n"
        )

        run_records.append({
            "run_seed": int(run_seed),
            "best_epoch": int(best_epoch),
            "OS": float(OSt),
            "UNK": float(UNKt),
            "HOS": float(HOSt),
        })

    # -------------------------
    # final report (drop 2 lowest HOS, report remaining 8)
    # -------------------------
    if len(run_records) == 0:
        print("[Error] No successful runs.")
        return

    drop_k = 0
    rec_sorted = sorted(run_records, key=lambda r: r["HOS"])  # asc HOS

    if len(rec_sorted) >= drop_k + 1:
        dropped = rec_sorted[:drop_k]
        kept = rec_sorted[drop_k:]
    else:
        dropped = []
        kept = rec_sorted

    kept_arr = np.array([[r["OS"], r["UNK"], r["HOS"]] for r in kept], dtype=np.float64)
    mean = kept_arr.mean(axis=0)
    std = kept_arr.std(axis=0, ddof=1) if kept_arr.shape[0] > 1 else np.zeros_like(mean)

    kept_seeds = [r["run_seed"] for r in kept]
    kept_best_epochs = [r["best_epoch"] for r in kept]

    print("========== Final Report (fixed split, multi-seed) ==========")
    print(f"Experiment id: {args.experiment_id}")
    print(f"Runs requested: n_runs={args.n_runs}, seeds={[args.seed0 + i for i in range(args.n_runs)]}")
    print(f"Runs succeeded: {len(run_records)}")
    print(f"Split seed: {args.split_seed}")
    print(f"Oracle lambda (known ratio on target-train): {fmt_pct(lam_oracle)}")
    print(f"Target fractions: train={fmt_pct(1.0-args.val_frac-args.test_frac)}, val={fmt_pct(args.val_frac)}, test={fmt_pct(args.test_frac)}")

    if len(dropped) > 0:
        drop_str = ", ".join(
            [f"(seed={r['run_seed']}, HOS={fmt_pct(r['HOS'])}, OS={fmt_pct(r['OS'])}, UNK={fmt_pct(r['UNK'])})"
             for r in dropped]
        )
        print(f"Dropped (lowest HOS) k={drop_k}: {drop_str}")
    else:
        print(f"Dropped (lowest HOS) k={drop_k}: none (not enough successful runs)")

    print(f"Kept runs: n={len(kept)} seeds={kept_seeds}")
    print(f"OS  (macro): {fmt_pct(mean[0])} ± {fmt_pct(std[0])}")
    print(f"UNK (acc)  : {fmt_pct(mean[1])} ± {fmt_pct(std[1])}")
    print(f"HOS        : {fmt_pct(mean[2])} ± {fmt_pct(std[2])}")
    print(f"Best epochs (val-HOS, kept): {kept_best_epochs}")
    print("============================================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # data
    parser.add_argument("--mat_path", type=str, default=r"data/Handwritten.mat")
    parser.add_argument("--views", type=int, nargs=3, default=[0, 2, 1])

    # OSDA base split
    parser.add_argument("--unk_th", type=int, default=5)
    parser.add_argument("--base_src_frac", type=float, default=0.5)

    # strict target split
    parser.add_argument("--val_frac", type=float, default=0.1)
    parser.add_argument("--test_frac", type=float, default=0.2)

    # seeds
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--seed0", type=int, default=0)
    parser.add_argument("--n_runs", type=int, default=10)

    # model
    parser.add_argument("--z_dim", type=int, default=256)
    parser.add_argument("--beta", type=float, default=1.0)

    # train
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--eval_every", type=int, default=1)

    # losses
    parser.add_argument("--lambda_cls", type=float, default=20.0)

    # proto alignment
    parser.add_argument("--lambda_proto", type=float, default=10)
    parser.add_argument("--proto_warmup", type=int, default=50)
    parser.add_argument("--proto_ramp", type=int, default=30)
    parser.add_argument("--proto_conf", type=float, default=0.85)
    parser.add_argument("--proto_min_target", type=int, default=8)
    parser.add_argument("--proto_loss", type=str, default="mse", choices=["mse", "cos"])
    parser.add_argument("--soft_temp", type=float, default=1.0)
    parser.add_argument("--detach_soft", action="store_true")
    parser.set_defaults(detach_soft=True)

    # open-set schedule
    parser.add_argument("--lambda_open", type=float, default=1)
    parser.add_argument("--open_warmup", type=int, default=50)
    parser.add_argument("--open_ramp", type=int, default=30)

    # ---- Unified quota controls (TRAIN, epoch-level selection) ----
    parser.add_argument("--open_min_target", type=int, default=8)
    parser.add_argument("--open_max_target", type=int, default=10**9)
    parser.add_argument("--open_min_ratio", type=float, default=0.0)
    parser.add_argument("--open_max_ratio", type=float, default=1.0)

    # ---- Unified quota controls (EVAL) ----
    parser.add_argument("--eval_min_unk", type=int, default=1)
    parser.add_argument("--eval_max_unk", type=int, default=10**9)
    parser.add_argument("--eval_min_ratio", type=float, default=0.0)
    parser.add_argument("--eval_max_ratio", type=float, default=1.0)

    # Optional safety valve (default 1.0 disables)
    parser.add_argument("--unk_exclude_conf", type=float, default=1.0)

    # known confidence weight inside open loss
    parser.add_argument("--osd_known_weight", type=float, default=0.3)

    # experiment id (for sweep)
    parser.add_argument("--experiment_id", type=str, default="")

    args = parser.parse_args()

    print(f"[Experiment] id={args.experiment_id}\n")

    main(args)
