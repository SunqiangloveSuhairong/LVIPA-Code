# model.py
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# Gaussian utilities
# -------------------------
def kl_diag_gaussians_params(mu_p: torch.Tensor, var_p: torch.Tensor,
                            mu_q: torch.Tensor, var_q: torch.Tensor) -> torch.Tensor:
    return 0.5 * (
        torch.log(var_q) - torch.log(var_p) +
        (var_p + (mu_p - mu_q).pow(2)) / var_q - 1.0
    ).sum(dim=-1)


def poe_diagonal_gaussians(mus: List[torch.Tensor], logvars: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    device = mus[0].device
    B, z = mus[0].shape
    mu0 = torch.zeros((B, z), device=device)
    logvar0 = torch.zeros((B, z), device=device)

    all_mus = [mu0] + mus
    all_logvars = [logvar0] + logvars

    precisions = []
    precision_mus = []
    for mu, logvar in zip(all_mus, all_logvars):
        var = torch.exp(logvar)
        prec = 1.0 / (var + 1e-12)
        precisions.append(prec)
        precision_mus.append(prec * mu)

    T = torch.stack(precisions, dim=0).sum(dim=0)
    mu_joint = torch.stack(precision_mus, dim=0).sum(dim=0) / (T + 1e-12)
    var_joint = 1.0 / (T + 1e-12)
    logvar_joint = torch.log(var_joint + 1e-12)
    return mu_joint, logvar_joint


# -------------------------
# MLP blocks
# -------------------------
def make_mlp(in_dim: int, hidden: List[int], out_dim: int, act=nn.ReLU) -> nn.Sequential:
    layers = []
    last = in_dim
    for h in hidden:
        layers += [nn.Linear(last, h), act()]
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class ViewEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: List[int], z_dim: int):
        super().__init__()
        self.net = make_mlp(in_dim, hidden, 2 * z_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        mu, logvar = torch.chunk(h, 2, dim=1)
        return mu, logvar


class ViewDecoder(nn.Module):
    def __init__(self, z_dim: int, hidden: List[int], out_dim: int):
        super().__init__()
        self.net = make_mlp(z_dim, hidden, out_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


# -------------------------
# Config
# -------------------------
@dataclass
class MVIBConfig:
    z_dim: int = 64
    beta: float = 1.0
    recon_type: Dict[int, str] = None


# -------------------------
# MVIB PoE VAE
# -------------------------
class MVIBPoEVAE(nn.Module):
    def __init__(
        self,
        view_input_dims: Dict[int, int],
        enc_hidden: Dict[int, List[int]],
        dec_hidden: Dict[int, List[int]],
        num_classes: int,
        cfg: MVIBConfig,
    ):
        super().__init__()
        self.view_input_dims = view_input_dims
        self.num_classes = num_classes
        self.cfg = cfg

        self.encoders = nn.ModuleDict()
        self.decoders = nn.ModuleDict()
        for vid, d_in in view_input_dims.items():
            self.encoders[str(vid)] = ViewEncoder(d_in, enc_hidden[vid], cfg.z_dim)
            self.decoders[str(vid)] = ViewDecoder(cfg.z_dim, dec_hidden[vid], d_in)

        self.classifier = nn.Sequential(
            nn.Linear(cfg.z_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

    def encode_view(self, vid: int, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encoders[str(vid)](x)

    def decode_view(self, vid: int, z: torch.Tensor) -> torch.Tensor:
        return self.decoders[str(vid)](z)

    def joint_posterior(self, view_x: Dict[int, torch.Tensor]):
        mus, logvars = [], []
        per_view = {}
        for vid, x in view_x.items():
            mu, logvar = self.encode_view(vid, x)
            mus.append(mu)
            logvars.append(logvar)
            per_view[vid] = {"mu": mu, "logvar": logvar}

        mu_j, logvar_j = poe_diagonal_gaussians(mus, logvars)
        return mu_j, logvar_j, per_view

    def loss_ib(self, view_x: Dict[int, torch.Tensor]):
        mu_j, logvar_j, per_view = self.joint_posterior(view_x)
        z = mu_j

        recon_losses = []
        for vid, x in view_x.items():
            x_hat = self.decode_view(vid, z)
            recon = F.mse_loss(x_hat, x, reduction="mean")
            recon_losses.append(recon)
        recon_loss = torch.stack(recon_losses, dim=0).mean()

        kl_list = []
        var_j = torch.exp(logvar_j)
        for vid in view_x.keys():
            mu_v = per_view[vid]["mu"]
            logvar_v = per_view[vid]["logvar"]
            var_v = torch.exp(logvar_v)
            kl = kl_diag_gaussians_params(mu_j, var_j, mu_v, var_v)
            kl_list.append(kl.mean())
        kl_joint_to_view = torch.stack(kl_list, dim=0).mean()

        loss = recon_loss + self.cfg.beta * kl_joint_to_view
        logs = {"recon": recon_loss.detach(), "kl_joint_to_view": kl_joint_to_view.detach()}
        return loss, logs

    def loss_cls_source(self, view_x_s: Dict[int, torch.Tensor], y: torch.Tensor, use_mu: bool = True):
        mu, logvar, _ = self.joint_posterior(view_x_s)
        z = mu if use_mu else (mu + torch.randn_like(mu) * torch.exp(0.5 * logvar))
        logits = self.classifier(z)
        loss = F.cross_entropy(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        return loss, {"cls_acc": acc.detach()}
