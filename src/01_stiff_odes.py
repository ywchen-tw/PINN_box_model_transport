"""
stiff_odes.py

0D SO2 stiff ODE ground-truth solver for Goal 1.

Governing equation:
dc/dt = (u/L) (c_in - c) + E(t)/H - k_total * c

This script provides:
- Level 1: constant emissions, steady-state verification
- Level 2: diurnal emissions, transient response
- High-fidelity integration with Radau (atol=1e-12, rtol=1e-9)
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp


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


def emissions_level_1(t: float, params: ModelParams) -> float:
    """Constant emission rate for Level 1."""
    return params.E_base


def emissions_level_2(t: float, params: ModelParams) -> float:
    """Diurnal emission rate for Level 2 (24-hour sinusoid)."""
    return params.E_base * (1.0 + math.sin(2.0 * math.pi * t / 86400.0))


def so2_ode(
    t: float,
    y: np.ndarray,
    params: ModelParams,
    emission_fn: Callable[[float, ModelParams], float],
) -> np.ndarray:
    """0D SO2 ODE."""
    c = y[0]
    adv = (params.u / params.L) * (params.c_in - c)
    emis = emission_fn(t, params) / params.H
    dc_dt = adv + emis - params.k_total * c
    return np.array([dc_dt])


def steady_state_concentration(params: ModelParams) -> float:
    """Analytical steady-state concentration for constant emissions."""
    numerator = (params.u / params.L) * params.c_in + params.E_base / params.H
    denominator = (params.u / params.L) + params.k_total
    return numerator / denominator


def solve_ground_truth(
    params: ModelParams,
    emission_fn: Callable[[float, ModelParams], float],
    time_span: Tuple[float, float],
    y0: float,
    atol: float = 1e-12,
    rtol: float = 1e-9,
) -> "scipy.integrate._ivp.ivp.OdeResult":
    """Solve the stiff ODE with Radau."""
    return solve_ivp(
        fun=lambda t, y: so2_ode(t, y, params, emission_fn),
        t_span=time_span,
        y0=np.array([y0]),
        method="Radau",
        atol=atol,
        rtol=rtol,
    )


def save_solution_csv(
    solution: "scipy.integrate._ivp.ivp.OdeResult",
    out_path: str,
) -> None:
    """Save time series to CSV."""
    df = pd.DataFrame(
        {
            "time_s": solution.t,
            "so2_ppb": solution.y[0, :],
        }
    )
    df.to_csv(out_path, index=False)


def plot_time_series(
    level_1_csv: str,
    level_2_csv: str,
    out_path: str,
) -> None:
    """Plot Level 1 and Level 2 time series on a single figure."""
    level_1 = pd.read_csv(level_1_csv)
    level_2 = pd.read_csv(level_2_csv)

    plt.figure(figsize=(8, 5))
    plt.plot(level_1["time_s"], level_1["so2_ppb"], label="Level 1 (constant E)")
    plt.plot(level_2["time_s"], level_2["so2_ppb"], label="Level 2 (diurnal E)")
    plt.xlabel("Time (s)")
    plt.ylabel("SO2 (ppb)")
    plt.title("SO2 0D Box Model Time Series")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def ensure_dirs() -> None:
    os.makedirs("../data", exist_ok=True)
    os.makedirs("../log", exist_ok=True)
    os.makedirs("../fig", exist_ok=True)


def run_level_1(params: ModelParams) -> Dict[str, float]:
    """Level 1: constant emissions and steady-state check."""
    time_span = (0.0, 12.0 * 3600.0)  # 12 hours
    y0 = params.c_in  # start from background

    solution = solve_ground_truth(
        params=params,
        emission_fn=emissions_level_1,
        time_span=time_span,
        y0=y0,
    )

    out_path = "../data/so2_conc_numerical_level1.csv"
    save_solution_csv(solution, out_path)

    c_ss = steady_state_concentration(params)
    final_c = solution.y[0, -1]

    return {
        "steady_state_ppb": c_ss,
        "final_time_ppb": final_c,
        "csv_path": out_path,
    }


def run_level_2(params: ModelParams) -> Dict[str, float]:
    """Level 2: diurnal emissions."""
    time_span = (0.0, 12.0 * 3600.0)  # 12 hours
    y0 = params.c_in  # start from background

    solution = solve_ground_truth(
        params=params,
        emission_fn=emissions_level_2,
        time_span=time_span,
        y0=y0,
    )

    out_path = "../data/so2_conc_numerical_level2.csv"
    save_solution_csv(solution, out_path)

    min_c = float(solution.y[0, :].min())
    max_c = float(solution.y[0, :].max())

    return {
        "min_ppb": min_c,
        "max_ppb": max_c,
        "csv_path": out_path,
    }


def main() -> None:
    ensure_dirs()
    params = ModelParams()

    level_1_summary = run_level_1(params)
    level_2_summary = run_level_2(params)

    plot_time_series(
        level_1_summary["csv_path"],
        level_2_summary["csv_path"],
        "../fig/so2_time_series_goal1.png",
    )

    with open("../log/summary.log", "a") as log_file:
        log_file.write("Goal 1 Ground Truth Summary:\n")
        log_file.write(f"Level 1 CSV: {level_1_summary['csv_path']}\n")
        log_file.write(
            f"Level 1 steady state (ppb): {level_1_summary['steady_state_ppb']:.6f}\n"
        )
        log_file.write(
            "Level 1 final concentration (ppb): "
            f"{level_1_summary['final_time_ppb']:.6f}\n"
        )
        log_file.write(f"Level 2 CSV: {level_2_summary['csv_path']}\n")
        log_file.write(
            "Level 2 min/max (ppb): "
            f"{level_2_summary['min_ppb']:.6f} / "
            f"{level_2_summary['max_ppb']:.6f}\n"
        )
        log_file.write("-" * 40 + "\n")

    print("Level 1:", level_1_summary)
    print("Level 2:", level_2_summary)


if __name__ == "__main__":
    main()
