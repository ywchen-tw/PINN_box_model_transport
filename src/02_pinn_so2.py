"""
pinn_so2.py

0D SO2 Physics-Informed Neural Network (PINN) implementation in pure PyTorch.

Goal 2 requirements:
- Non-negative architecture (Softplus final activation)
- Manual autograd residual for dc/dt
- Adaptive loss weighting between IC and physics residual
- Sequential refinement: Level 1 (steady) then Level 2 (diurnal)
- Hybrid Adam + L-BFGS training

Governing equation:
dc/dt = (u/L) (c_in - c) + E(t)/H - k_total * c
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim


# -----------------------------
# Configuration / Parameters
# -----------------------------
@dataclass(frozen=True)
class ModelParams:
    # Transport and geometry
    u: float = 2.0  # m/s
    L: float = 5000.0  # m
    H: float = 500.0  # m

    # Background concentration
    c_in: float = 5.0  # ppb

    # Combined first-order loss rate
    k_total: float = 2.0e-5  # s^-1

    # Emissions
    E_base: float = 0.5  # ppb·m/s


# -----------------------------
# Emissions
# -----------------------------
def emissions_level_1(t: torch.Tensor, params: ModelParams) -> torch.Tensor:
    """Constant emission rate (Level 1)."""
    return torch.full_like(t, params.E_base)


def emissions_level_2(t: torch.Tensor, params: ModelParams) -> torch.Tensor:
    """Diurnal emission rate (Level 2, 24h sinusoid)."""
    return params.E_base * (1.0 + torch.sin(2.0 * math.pi * t / 86400.0))


# -----------------------------
# PINN Model
# -----------------------------
class MLP(nn.Module):
    def __init__(self, layers: Tuple[int, ...], activation: nn.Module = nn.Tanh()):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Linear(layers[i], layers[i + 1]) for i in range(len(layers) - 1)]
        )
        self.activation = activation
        self.output_activation = nn.Softplus()  # enforce non-negative concentration

        # Xavier initialization for stability
        for layer in self.layers:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.activation(x)
        return self.output_activation(x)


# -----------------------------
# Physics Residual
# -----------------------------
def so2_residual(
    model: nn.Module,
    t: torch.Tensor,
    params: ModelParams,
    emission_fn: Callable[[torch.Tensor, ModelParams], torch.Tensor],
    t_max: float,
    c_scale: float,
) -> torch.Tensor:
    """
    Compute the ODE residual at collocation points using autograd.

    t: shape [N, 1], requires_grad=True
    """
    t_norm = t / t_max
    c_pred = model(t_norm) * c_scale

    dc_dt = torch.autograd.grad(
        c_pred,
        t,
        grad_outputs=torch.ones_like(c_pred),
        create_graph=True,
    )[0]

    adv = (params.u / params.L) * (params.c_in - c_pred)
    emis = emission_fn(t, params) / params.H
    residual = dc_dt - (adv + emis - params.k_total * c_pred)
    return residual


# -----------------------------
# Loss with adaptive weighting
# -----------------------------
def pinn_loss(
    model: nn.Module,
    t_colloc: torch.Tensor,
    params: ModelParams,
    emission_fn: Callable[[torch.Tensor, ModelParams], torch.Tensor],
    t_max: float,
    c_scale: float,
    ic_value: float,
    adaptive_state: Dict[str, float],
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Total loss = physics_loss + w_ic * ic_loss
    w_ic adaptively updated to balance terms.
    """
    residual = so2_residual(model, t_colloc, params, emission_fn, t_max, c_scale)
    physics_loss = torch.mean(residual**2)

    t0 = torch.zeros((t_colloc.shape[0], 1), device=t_colloc.device, requires_grad=True)
    c0_pred = model(t0 / t_max) * c_scale
    ic_target = torch.full_like(c0_pred, ic_value)
    ic_loss = torch.mean((c0_pred - ic_target) ** 2)

    eps = 1e-12
    w_ic = physics_loss.detach() / (ic_loss.detach() + eps)
    w_ic = torch.clamp(w_ic, 1e-3, 1e3).item()
    adaptive_state["w_ic"] = w_ic

    total_loss = physics_loss + w_ic * ic_loss
    return total_loss, {
        "physics_loss": physics_loss.item(),
        "ic_loss": ic_loss.item(),
        "w_ic": w_ic,
        "total_loss": total_loss.item(),
    }


# -----------------------------
# Training
# -----------------------------
def train_stage(
    model: nn.Module,
    params: ModelParams,
    emission_fn: Callable[[torch.Tensor, ModelParams], torch.Tensor],
    t_max: float,
    c_scale: float,
    ic_value: float,
    epochs_adam: int,
    epochs_lbfgs: int,
    n_colloc: int,
    lr_adam: float = 1e-3,
    device: torch.device | str = "cpu",
) -> Dict[str, list]:
    """
    Train with Adam then L-BFGS for a single stage (Level 1 or Level 2).
    """
    model.train()
    history = {"total_loss": [], "physics_loss": [], "ic_loss": [], "w_ic": []}
    adaptive_state = {"w_ic": 1.0}

    optimizer = optim.Adam(model.parameters(), lr=lr_adam)

    for epoch in range(epochs_adam):
        t_colloc = (torch.rand(n_colloc, 1, device=device) * t_max).requires_grad_(True)

        optimizer.zero_grad()
        loss, metrics = pinn_loss(
            model=model,
            t_colloc=t_colloc,
            params=params,
            emission_fn=emission_fn,
            t_max=t_max,
            c_scale=c_scale,
            ic_value=ic_value,
            adaptive_state=adaptive_state,
        )
        loss.backward()
        optimizer.step()

        history["total_loss"].append(metrics["total_loss"])
        history["physics_loss"].append(metrics["physics_loss"])
        history["ic_loss"].append(metrics["ic_loss"])
        history["w_ic"].append(metrics["w_ic"])

        if epoch % 500 == 0:
            print(
                f"[Adam] Epoch {epoch:5d} | "
                f"Loss={metrics['total_loss']:.4e} | "
                f"Phys={metrics['physics_loss']:.4e} | "
                f"IC={metrics['ic_loss']:.4e} | "
                f"w_ic={metrics['w_ic']:.2e}"
            )

    if epochs_lbfgs > 0:
        optimizer_lbfgs = optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=epochs_lbfgs,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            t_colloc = (torch.rand(n_colloc, 1, device=device) * t_max).requires_grad_(
                True
            )
            optimizer_lbfgs.zero_grad()
            loss, metrics = pinn_loss(
                model=model,
                t_colloc=t_colloc,
                params=params,
                emission_fn=emission_fn,
                t_max=t_max,
                c_scale=c_scale,
                ic_value=ic_value,
                adaptive_state=adaptive_state,
            )
            loss.backward()
            return loss

        optimizer_lbfgs.step(closure)

    return history


# -----------------------------
# Utilities
# -----------------------------
def predict_time_series(
    model: nn.Module,
    t_max: float,
    c_scale: float,
    n_points: int,
    device: torch.device | str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate model predictions over time."""
    model.eval()
    with torch.no_grad():
        t = torch.linspace(0.0, t_max, n_points, device=device).view(-1, 1)
        t_norm = t / t_max
        c_pred = model(t_norm) * c_scale
    return t.cpu().numpy().flatten(), c_pred.cpu().numpy().flatten()


def save_time_series_csv(
    time_s: np.ndarray, so2_ppb: np.ndarray, out_path: str
) -> None:
    df = pd.DataFrame({"time_s": time_s, "so2_ppb": so2_ppb})
    df.to_csv(out_path, index=False)


def plot_time_series(level_1_csv: str, level_2_csv: str, out_path: str) -> None:
    level_1 = pd.read_csv(level_1_csv)
    level_2 = pd.read_csv(level_2_csv)

    plt.figure(figsize=(8, 5))
    plt.plot(level_1["time_s"], level_1["so2_ppb"], label="Level 1 (constant E)")
    plt.plot(level_2["time_s"], level_2["so2_ppb"], label="Level 2 (diurnal E)")
    plt.xlabel("Time (s)")
    plt.ylabel("SO2 (ppb)")
    plt.title("SO2 0D PINN Time Series")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_comparison(
    pinn_csv: str, numerical_csv: str, out_path: str, title: str
) -> None:
    pinn = pd.read_csv(pinn_csv)
    numerical = pd.read_csv(numerical_csv)

    plt.figure(figsize=(8, 5))
    plt.plot(numerical["time_s"], numerical["so2_ppb"], label="Numerical (Radau)")
    plt.plot(pinn["time_s"], pinn["so2_ppb"], label="PINN")
    plt.xlabel("Time (s)")
    plt.ylabel("SO2 (ppb)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_loss_curves(
    hist_level_1: Dict[str, list],
    hist_level_2: Dict[str, list],
    out_path: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)

    for ax, hist, title in [
        (axes[0], hist_level_1, "Level 1 Losses"),
        (axes[1], hist_level_2, "Level 2 Losses"),
    ]:
        ax.plot(hist["total_loss"], label="Total")
        ax.plot(hist["physics_loss"], label="Physics")
        ax.plot(hist["ic_loss"], label="IC")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_yscale("log")
        ax.grid(True)
        ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def ensure_dirs() -> None:
    os.makedirs("../data", exist_ok=True)
    os.makedirs("../models", exist_ok=True)
    os.makedirs("../log", exist_ok=True)
    os.makedirs("../fig", exist_ok=True)


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params = ModelParams()

    # Training setup
    t_max = 12.0 * 3600.0  # 12 hours (aligns with Goal 1 time window)
    c_scale = 50.0  # output scaling to stabilize training
    ic_value = params.c_in

    model = MLP(layers=(1, 64, 64, 64, 1), activation=nn.Tanh()).to(device)

    ensure_dirs()

    # Level 1: constant emissions
    print("=== Level 1: Constant Emissions ===")
    hist_level_1 = train_stage(
        model=model,
        params=params,
        emission_fn=emissions_level_1,
        t_max=t_max,
        c_scale=c_scale,
        ic_value=ic_value,
        epochs_adam=50000,
        epochs_lbfgs=200,
        n_colloc=2048,
        lr_adam=1e-3,
        device=device,
    )

    t_series_level1, c_pred_level1 = predict_time_series(
        model=model, t_max=t_max, c_scale=c_scale, n_points=400, device=device
    )
    save_time_series_csv(t_series_level1, c_pred_level1, "../data/so2_pinn_level1.csv")

    # Level 2: diurnal emissions (fine-tune from Level 1)
    print("=== Level 2: Diurnal Emissions ===")
    hist_level_2 = train_stage(
        model=model,
        params=params,
        emission_fn=emissions_level_2,
        t_max=t_max,
        c_scale=c_scale,
        ic_value=ic_value,
        epochs_adam=50000,
        epochs_lbfgs=200,
        n_colloc=2048,
        lr_adam=1e-3,
        device=device,
    )

    # Save model
    torch.save(model.state_dict(), "../models/pinn_so2_0d.pth")

    # Save time series for both levels
    t_series, c_pred = predict_time_series(
        model=model, t_max=t_max, c_scale=c_scale, n_points=400, device=device
    )
    save_time_series_csv(t_series, c_pred, "../data/so2_pinn_level2.csv")

    plot_time_series(
        "../data/so2_pinn_level1.csv",
        "../data/so2_pinn_level2.csv",
        "../fig/so2_time_series_pinn_goal2.png",
    )

    plot_comparison(
        "../data/so2_pinn_level1.csv",
        "../data/so2_conc_numerical_level1.csv",
        "../fig/so2_pinn_vs_numerical_level1.png",
        "PINN vs Numerical (Level 1)",
    )
    plot_comparison(
        "../data/so2_pinn_level2.csv",
        "../data/so2_conc_numerical_level2.csv",
        "../fig/so2_pinn_vs_numerical_level2.png",
        "PINN vs Numerical (Level 2)",
    )

    # Save training histories
    pd.DataFrame(hist_level_1).to_csv("../data/pinn_loss_level1.csv", index=False)
    pd.DataFrame(hist_level_2).to_csv("../data/pinn_loss_level2.csv", index=False)

    plot_loss_curves(
        hist_level_1,
        hist_level_2,
        "../fig/so2_pinn_loss_curves_goal2.png",
    )

    with open("../log/summary.log", "a") as log_file:
        log_file.write("Goal 2 PINN Summary:\n")
        log_file.write("Model: ../models/pinn_so2_0d.pth\n")
        log_file.write("Level 1 loss: ../data/pinn_loss_level1.csv\n")
        log_file.write("Level 2 loss: ../data/pinn_loss_level2.csv\n")
        log_file.write("Level 2 predictions: ../data/so2_pinn_level2.csv\n")
        log_file.write("-" * 40 + "\n")

    print("Training complete. Outputs saved to ../data and ../models.")
