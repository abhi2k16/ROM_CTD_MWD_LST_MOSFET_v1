# ROM for CTD MWD-LTS Board MOSFET Heating

A Reduced Order Model (ROM) framework for predicting thermal behavior of MOSFET components on the CTD MWD-LTS board, using Proper Orthogonal Decomposition (POD) combined with Bayesian regression and Gaussian Process Regression (GPR).

## Project Structure

```
ROM_CTD_MWD_LST_MOSFET_v1/
├── icepak_doe/          # Design of Experiments (DOE) setup for Icepak simulations
├── icepak_to_csv/       # Icepak report file parser
├── rom_scalar/          # Scalar ROM (die temperature rise prediction)
├── rom_field_steady/    # Full-field steady-state ROM (POD + Bayesian Ridge)
├── rom_field_transient/ # Full-field transient ROM (POD + GPR)
├── misc/                # GUI and utility scripts
└── Docs/                # Reference documents and presentations
```

## Modules

### `icepak_doe/` — Design of Experiments

| File | Description |
|------|-------------|
| `design_points_new.py` | Generates Latin Hypercube Sampling (LHS) design points for 3 parameters: MOSFET power (W), flow rate (GPM), and ambient temperature (°C). Computes convective HTC for each sample. |
| `convective_heat_transfer_coeff.py` | Calculates convective heat transfer coefficient for nitrogen flow in an annular duct using Dittus-Boelter correlation and CoolProp fluid properties. |
| `create_trials_icepak.py` | Converts LHS samples CSV into Icepak trial definition file (`LHS_trials.csv`). |

**Input parameters (nominal values):**
- MOSFET power dissipation: 3 W (range: 1.5–4.5 W)
- Flow rate: 96 GPM (range: 48–144 GPM)
- Ambient temperature: 175 °C (range: 87.5–262.5 °C)

---

### `icepak_to_csv/` — Report Parser

| File | Description |
|------|-------------|
| `icepakreport.py` | Parses Icepak text report files and exports nodal temperature data to CSV. |
| `icepakreport_copy.py` | Updated version with improved report filename formatting and row-by-row debug printing. |

**Key class:** `IcepakReport` — reads multi-object, multi-timestep Icepak reports into a pandas DataFrame with columns: `Node`, `X`, `Y`, `Z`, `Value`, `Time`, `Object`.

**Key function:** `icepak_to_pandas(report_dir, i_start, i_end)` — batch-processes a range of report files.

---

### `rom_scalar/` — Scalar ROM

| File | Description |
|------|-------------|
| `LHS_analysis.py` | Trains a Bayesian Ridge regression model to predict MOSFET die temperature rise (ΔT) from input parameters. Supports linear and quadratic feature expansions. Saves model as `.joblib` and `.json`. |

**Outputs:** `reg_model_<model>_noise_<amp>.joblib/.json`, fit plots.

---

### `rom_field_steady/` — Steady-State Field ROM

| File | Description |
|------|-------------|
| `postproc.py` | Builds a POD-based ROM for steady-state full-field temperature prediction. Performs SVD on snapshot matrix, trains per-mode Bayesian Ridge regressors, evaluates reconstruction and prediction errors, and saves the ROM. |

**Workflow:**
1. Load Icepak report snapshots → build snapshot matrix
2. SVD → retain top `n_keep=3` POD modes
3. Train Bayesian Ridge per POD coefficient
4. Evaluate RMSE on train/test split
5. Save ROM: `POD_<model>_ROM.joblib` containing `U`, `S`, `models`, `coords`

**Model variants:** `P` (power only), `PT` (power + temperature), `PTV` (power + temperature + velocity)

---

### `rom_field_transient/` — Transient Field ROM

| File | Description |
|------|-------------|
| `lhs_transient_ROM_GPR_1.py` | Builds a POD-GPR ROM for transient full-field temperature prediction. Uses Matérn kernel GPR to map `[P_mosfet, V_annulus, T_ambient, Time]` → POD coefficients. |

**Workflow:**
1. Load CSV reports → assemble space-time snapshot matrix
2. SVD → retain top `n_keep=4` POD modes
3. Train multi-output GPR on `(parameters, time)` → POD coefficients
4. Evaluate RMSE and plot temperature history at hottest node

---

### `misc/` — Utilities

| File | Description |
|------|-------------|
| `POD_GUI.py` | Tkinter GUI for interactive ROM predictions. Accepts P_mosfet, V_annulus, T_ambient as inputs; displays temperature statistics and 3D point-cloud visualization via PyVista. |
| `plot_history.py` | Plots transient temperature history at the hottest node and compares CFD results against Simscape lumped-capacitance model. |

---

## Dependencies

```
numpy
pandas
scipy
matplotlib
seaborn
scikit-learn
joblib
pyvista
pyvistaqt
CoolProp
pyDOE2
tkinter
```

Install with:
```bash
pip install numpy pandas scipy matplotlib seaborn scikit-learn joblib pyvista pyvistaqt CoolProp pyDOE2
```

---

## Quick Start

### 1. Generate LHS design points
```bash
cd icepak_doe
python design_points_new.py        # generates LHS_samples_2.csv
python create_trials_icepak.py     # generates LHS_trials.csv for Icepak
```

### 2. Parse Icepak reports to CSV
```python
from icepak_to_csv.icepakreport import icepak_to_pandas
icepak_to_pandas('path/to/reports/', i_start=1, i_end=60)
```

### 3. Train scalar ROM
```bash
cd rom_scalar
python LHS_analysis.py
```

### 4. Train steady-state field ROM
```bash
cd rom_field_steady
python postproc.py
```

### 5. Train transient field ROM
```bash
cd rom_field_transient
python lhs_transient_ROM_GPR_1.py
```

### 6. Launch interactive GUI
```bash
cd misc
python POD_GUI.py
```

---

## ROM Inputs / Outputs

| Parameter | Symbol | Unit | Range |
|-----------|--------|------|-------|
| MOSFET power dissipation | P_mosfet | W | 1.5 – 4.5 |
| Annulus flow rate | V_annulus | GPM | 48 – 144 |
| Ambient temperature | T_ambient | °C | 87.5 – 262.5 |
| Time (transient only) | Time | s | — |

**Output:** Full 3D nodal temperature field (°C) or scalar die temperature rise (°C).

---

## References

See `Docs/` for methodology references including POD theory, GPR-based ROM, Latin Hypercube Sampling guidelines, and project presentations.
