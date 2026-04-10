# Steady-State Field ROM — POD + Bayesian Ridge

Builds a full-field steady-state Reduced Order Model (ROM) for predicting 3D nodal temperature distributions on the CTD MWD-LTS MOSFET board using Proper Orthogonal Decomposition (POD) and Bayesian Ridge regression.

## Files

| File | Description |
|------|-------------|
| `postproc.py` | Main script — builds, evaluates, and saves the POD-Bayesian Ridge ROM |
| `postproc_copy.py` | Development version with added debug prints and POD mode visualizations |
| `pyvista_tutorial.py` | PyVista visualization reference/tutorial |
| `LHS_results.csv` | Input: LHS design points with simulation results |
| `POD_<model>_ROM.joblib` | Output: saved ROM (U, S, models, coords) |

## Method

```
Icepak steady-state snapshots
        ↓
Snapshot matrix  [n_nodes × n_train]
        ↓
SVD  →  U (spatial modes), S (singular values), Vh
        ↓
Retain top n_keep = 3 POD modes
        ↓
Project all snapshots → POD coefficients  c = Uᵀ · ΔT
        ↓
Normalize coefficients:  y = c / S
        ↓
Train one BayesianRidge per POD mode:  X → y_i
        ↓
Reconstruct:  T_pred = U · (y_pred × S) + T_ambient
```

## Model Variants

| model_name | Input features |
|------------|---------------|
| `P` | P_mosfet |
| `PT` | P_mosfet, T_ambient |
| `PTV` | P_mosfet, T_ambient, V_annulus |

Set `model_name` in `postproc.py` before running.

## Inputs

| Parameter | Symbol | Unit | Range |
|-----------|--------|------|-------|
| MOSFET power dissipation | P_mosfet | W | 1.5 – 4.5 |
| Annulus flow rate | V_annulus | GPM | 48 – 144 |
| Ambient temperature | T_ambient | °C | 87.5 – 262.5 |

Input data is read from `LHS_results.csv`. Icepak report files must be accessible at the path set in `path`.

## Outputs

| File | Description |
|------|-------------|
| `POD_<model>_ROM.joblib` | Saved ROM dictionary: `U`, `S`, `models`, `coords` |
| `POD_<model>_singular_values.png` | Log singular value decay plot |
| `POD_<model>_reconstruction_error.png` | POD projection RMSE per design point |
| `POD_<model>_prediction_error.png` | Full prediction RMSE (train + test) |
| `POD_<model>_trial_<N>_actual.svg` | 3D temperature field — CFD result |
| `POD_<model>_trial_<N>_predict.svg` | 3D temperature field — ROM prediction |
| `POD_mode_<N>.svg` | Spatial POD mode shapes |

## Key Functions

| Function | Description |
|----------|-------------|
| `read_report(filename)` | Reads a single Icepak steady-state report into a DataFrame |
| `get_snapshots(trials, path)` | Assembles snapshot matrix from multiple trial reports |
| `get_POD_projection(trial, path, U, T_ambient)` | Projects a snapshot onto POD basis; returns coefficients and RMSE |
| `get_reconstruction_error(trial, path, U, c, T_ambient)` | Computes RMSE between CFD and ROM-reconstructed field |
| `pv_plot_report(data, ...)` | 3D point-cloud temperature visualization via PyVista |
| `pv_plot_with_coords(coords, value, ...)` | Wrapper for plotting predicted fields using coordinate array |

## Usage

```bash
cd rom_field_steady
python postproc.py
```

Before running, set in `postproc.py`:
- `path` — directory containing Icepak steady-state report files
- `model_name` — one of `'P'`, `'PT'`, `'PTV'`

## Train/Test Split

- 60% training / 40% testing (`test_size=0.4`, `random_state=0`)
- SVD is computed on training snapshots only
- POD coefficients and errors are evaluated on all 60 design points

## Saved ROM Structure

```python
model_save = {
    'U':      # POD spatial modes  [n_nodes × n_keep]
    'S':      # singular values    [n_keep]
    'models': # list of BayesianRidge models, one per POD mode
    'coords': # nodal coordinates  [n_nodes × 3]
}
joblib.dump(model_save, 'POD_<model>_ROM.joblib')
```

## Dependencies

```
numpy, pandas, matplotlib, scikit-learn, joblib, pyvista
```
