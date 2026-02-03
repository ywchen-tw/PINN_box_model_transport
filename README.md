# SO2 PINN Box Model Transport

This project implements and evaluates a 0D SO2 box model with a physics-informed neural network (PINN). It focuses on the first two goals:

## Goal 1 — Numerical Ground Truth
- Solve the stiff ODE using a high-accuracy Radau integrator.
- Produce reference time series for:
  - **Level 1:** constant emissions (steady behavior)
  - **Level 2:** diurnal emissions (transient behavior)

## Goal 2 — Pure PyTorch PINN
- Train a PINN to solve the same ODE.
- Compare PINN predictions against the numerical ground truth.
- Save predictions, loss curves, and figures.

## Key Figure: PINN vs Numerical (Level 2)

![PINN vs Numerical (Level 2)](fig/so2_pinn_vs_numerical_level2.png)

If you want the Level 1 comparison figure instead, see:
- `fig/so2_pinn_vs_numerical_level1.png`

## Outputs
- Numerical CSVs: `data/so2_conc_numerical_level1.csv`, `data/so2_conc_numerical_level2.csv`
- PINN CSVs: `data/so2_pinn_level1.csv`, `data/so2_pinn_level2.csv`
- Figures: `fig/so2_pinn_vs_numerical_level1.png`, `fig/so2_pinn_vs_numerical_level2.png`
