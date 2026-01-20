# -*- coding: utf-8 -*-
import os
import glob
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from scipy.optimize import brentq

# Configuration
DATA_DIR = "B/q3_code/材料反射折射数据"
OUT_DIR  = "q4_results"
os.makedirs(OUT_DIR, exist_ok=True)

# Materials
ML = ['Ag','PC','PET','PS','SiO2','Al2O3','PEI','PMMA','TiO2','PSDM']
PSDM_NAME = "PSDM"

# Layer counts
N_TOTAL_CHOICES = [3, 4]
MID_L_CHOICES = [n-1 for n in N_TOTAL_CHOICES]

# Search settings
N_ITER_PER_STACK = 80
PARETO_PLOT_TOPK = 12

# Environmental parameters
Ta = 288.15
eps_sky = 0.8
hc = 8.0

# Solar spectrum files
SUN_FILE_CANDIDATES = [
    os.path.join(DATA_DIR, "astmg173.xls"),
    os.path.join(DATA_DIR, "astmg173.xlsx"),
]

# Cost model parameters
d_thin = 30.0
s_soft = 5.0
gamma  = 20.0
beta   = 35.0
eta    = 0.8
K_ROB  = 30

# Solar absorption constraint
ALPHA_SOLAR_MAX = 0.10

# Helper function to guess column names
def _guess_col(df_cols, keys):
    cols_lower = {str(c).strip().lower(): c for c in df_cols}
    for k in keys:
        if k in cols_lower:
            return cols_lower[k]
    return None

# Load material data from Excel
def load_material_xlsx(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    lam_col = _guess_col(df.columns, ["lambda", "wavelength", "lam", "tabulated", "λ"])
    if lam_col is None:
        lam_col = df.columns[0]
    n_col = _guess_col(df.columns, ["n", "n(λ)", "n(lambda)"])
    k_col = _guess_col(df.columns, ["k", "k(λ)", "k(lambda)"])
    if n_col is None or k_col is None:
        for c in df.columns:
            if n_col is None and str(c).strip().lower() == "n":
                n_col = c
            if k_col is None and str(c).strip().lower() == "k":
                k_col = c
    if n_col is None or k_col is None:
        raise ValueError(f"Cannot find n/k columns in {path}")
    out = df[[lam_col, n_col, k_col]].dropna().copy()
    out.columns = ["lambda_um", "n", "k"]
    out["lambda_um"] = pd.to_numeric(out["lambda_um"], errors="coerce")
    out["n"] = pd.to_numeric(out["n"], errors="coerce")
    out["k"] = pd.to_numeric(out["k"], errors="coerce")
    out = out.dropna().sort_values("lambda_um").drop_duplicates("lambda_um").reset_index(drop=True)
    return out

# Find material file
def find_material_file(material: str) -> str:
    direct = os.path.join(DATA_DIR, f"{material}.xlsx")
    hits = glob.glob(os.path.join(DATA_DIR, f"*{material}*.xlsx"))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"Cannot find xlsx for material={material} in {DATA_DIR}")

# Load material data
mat_data = {}
for m in ML:
    mat_data[m] = load_material_xlsx(find_material_file(m))

if PSDM_NAME not in mat_data:
    raise RuntimeError(f"PSDM data not found")
if "Ag" not in mat_data:
    raise RuntimeError("Ag data not found")

# Get material wavelength range
def material_range(material: str):
    df = mat_data[material]
    return float(df["lambda_um"].min()), float(df["lambda_um"].max())

# Interpolate n and k values
def interp_nk(material: str, lam_um_grid: np.ndarray) -> np.ndarray:
    df = mat_data[material]
    n = np.interp(lam_um_grid, df["lambda_um"].values, df["n"].values)
    k = np.interp(lam_um_grid, df["lambda_um"].values, df["k"].values)
    return n + 1j * k

# Load solar spectrum
def load_astmg173_global_tilt(path: str) -> pd.DataFrame:
    xl = pd.ExcelFile(path)
    sheet = "SMARTS2" if "SMARTS2" in xl.sheet_names else xl.sheet_names[0]
    df = pd.read_excel(path, sheet_name=sheet)
    df2 = df.copy()
    for c in df2.columns:
        df2[c] = pd.to_numeric(df2[c], errors="coerce")
    start_idx = df2.dropna(how="all").index.min()
    df = df.iloc[start_idx:].copy()
    wl_col = df.columns[0]
    gt_col = df.columns[2] if len(df.columns) >= 3 else df.columns[-1]
    out = df[[wl_col, gt_col]].copy()
    out.columns = ["wl_nm", "global_tilt_W_m2_nm"]
    out["wl_nm"] = pd.to_numeric(out["wl_nm"], errors="coerce")
    out["global_tilt_W_m2_nm"] = pd.to_numeric(out["global_tilt_W_m2_nm"], errors="coerce")
    out = out.dropna().sort_values("wl_nm")
    return out

# Load solar data
sun_df = None
for p in SUN_FILE_CANDIDATES:
    sun_df = load_astmg173_global_tilt(p)
    break

# Calculate multilayer reflectance
def multilayer_reflectance_normal(lam_um: float, n_stack: list, d_stack_um: list) -> float:
    lam_m = lam_um * 1e-6
    N = len(d_stack_um)
    r_eff = (n_stack[N] - n_stack[N+1]) / (n_stack[N] + n_stack[N+1])
    for j in range(N - 1, -1, -1):
        n_prev = n_stack[j]
        n_j = n_stack[j + 1]
        r_j = (n_prev - n_j) / (n_prev + n_j)
        delta = 2 * np.pi * n_j * (d_stack_um[j] * 1e-6) / lam_m
        phase = np.exp(2j * delta)
        r_eff = (r_j + r_eff * phase) / (1 + r_j * r_eff * phase)
    return float(np.abs(r_eff) ** 2)

# Constants for thermal calculations
h = 6.62607015e-34
c = 299792458.0
kB = 1.380649e-23

# Blackbody exitance
def blackbody_exitance_per_m(lam_m: np.ndarray, T: float) -> np.ndarray:
    return (2 * np.pi * h * c**2) / (lam_m**5) / (np.exp(h * c / (lam_m * kB * T)) - 1)

# Net power calculation
def compute_pnet(Ts, Ta, lam_um, eps, eps_sky=0.8, hc=8.0, sun_W_m2_m=None):
    lam_m = lam_um * 1e-6
    M_Ts = blackbody_exitance_per_m(lam_m, Ts)
    M_Ta = blackbody_exitance_per_m(lam_m, Ta)
    P_rad = np.trapz(eps * M_Ts, lam_m)
    P_atm = np.trapz(eps * eps_sky * M_Ta, lam_m)
    P_sun = 0.0 if sun_W_m2_m is None else np.trapz(eps * sun_W_m2_m, lam_m)
    P_nonrad = hc * (Ta - Ts)
    return P_rad - P_atm - P_sun - P_nonrad

# Solve for equilibrium temperature
def solve_Ts_star(eps, lam_grid, Ta=300.0, eps_sky=0.8, hc=8.0, sun_interp=None):
    f = lambda T: compute_pnet(T, Ta, lam_grid, eps, eps_sky=eps_sky, hc=hc, sun_W_m2_m=sun_interp)
    a, b = 200.0, Ta
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        b2 = 380.0
        fb2 = f(b2)
        if fa * fb2 > 0:
            return None
        return brentq(f, a, b2, maxiter=200)
    return brentq(f, a, b, maxiter=200)

# Generate candidate mid-layer stacks
def generate_mid_stacks(mid_L_choices=(2,3), allow_repeat=False):
    DIELECTRICS = [m for m in ["SiO2", "Al2O3", "TiO2"] if m in mat_data]
    POLYMERS    = [m for m in ["PC", "PET", "PS", "PEI", "PMMA"] if m in mat_data]
    ALLOWED_MID = list(dict.fromkeys(DIELECTRICS + POLYMERS + [PSDM_NAME]))
    stacks = []
    for L in mid_L_choices:
        if allow_repeat:
            for layers in itertools.product(ALLOWED_MID, repeat=L):
                if PSDM_NAME not in layers:
                    continue
                stacks.append(list(layers))
        else:
            for layers in itertools.permutations(ALLOWED_MID, L):
                if PSDM_NAME not in layers:
                    continue
                stacks.append(list(layers))
    return stacks

MID_STACKS = generate_mid_stacks(MID_L_CHOICES, allow_repeat=False)

# Generate common wavelength grid
def common_lambda_grid(mid_layers, substrate="Ag", lam_pts=2200):
    lam_min, lam_max = 0.4, 20.0
    for m in mid_layers + [substrate]:
        a, b = material_range(m)
        lam_min = max(lam_min, a)
        lam_max = min(lam_max, b)
    lam = np.linspace(lam_min, lam_max, lam_pts)
    return lam

# Compute emissivity for stack
def compute_eps_for_stack(mid_layers, d_um_vec, lam_grid, substrate="Ag"):
    eps = np.zeros_like(lam_grid, dtype=float)
    for i, lam in enumerate(lam_grid):
        n0 = 1.0 + 0j
        n_layers = [interp_nk(layer, np.array([lam]))[0] for layer in mid_layers]
        ns = interp_nk(substrate, np.array([lam]))[0]
        n_stack = [n0] + n_layers + [ns]
        R = multilayer_reflectance_normal(lam, n_stack, d_um_vec)
        eps[i] = max(0.0, min(1.0, 1.0 - R))
    return eps

# Band average calculation
def band_avg(lam, y, a, b, weights=None):
    mask = (lam >= a) & (lam <= b)
    if mask.sum() < 2:
        return np.nan
    if weights is not None:
        w = weights[mask]
        if np.sum(w) > 0:
            return float(np.trapz(y[mask] * w, lam[mask]) / np.trapz(w, lam[mask]))
    return float(np.trapz(y[mask], lam[mask]) / (b - a))

# Thickness bounds for layer
def thickness_bounds_for_layer(material: str):
    DIELECTRICS = ["SiO2", "Al2O3", "TiO2"]
    if material in DIELECTRICS:
        return (0.05, 20.0)
    if material == PSDM_NAME:
        return (20.0, 200.0)
    return (10.0, 500.0)

# Base cost weights
W_BASE = {
    "PS": 1, "PET": 1, "PMMA": 1, "PC": 1,
    "PEI": 2,
    "SiO2": 4, "Al2O3": 4,
    "TiO2": 8,
    "PSDM": 4,
    "Ag": 16,
}

# Softplus function
def softplus(x):
    return np.log1p(np.exp(x))

# Calculate cost components
def cost_components(mid_layers, d_um_vec, N_total,
                    w_base=W_BASE, beta=beta,
                    d_thin=d_thin, s=s_soft, gamma=gamma,
                    K=K_ROB, seed=0):
    rng = np.random.default_rng(seed)
    d = np.array(d_um_vec, dtype=float)
    thin_arg = (d_thin - d) / s
    C_thin = float(gamma * np.sum(softplus(thin_arg)))
    C_N = float(beta * N_total)
    samples = []
    for k in range(K):
        C_mat = 0.0
        for m, di in zip(mid_layers, d):
            w_bar = float(w_base.get(m, 4.0))
            eps = rng.uniform(-0.1, 0.1)
            w = w_bar * (1.0 + eps)
            C_mat += w * di
        samples.append(C_mat + C_N + C_thin)
    samples = np.array(samples, dtype=float)
    return float(np.mean(samples)), float(np.std(samples)), samples

# Random search for best stack
def random_search_one_stack(mid_layers, n_iter=80, seed=0,
                            substrate="Ag", Ta=Ta, eps_sky=eps_sky, hc=hc):
    rng = np.random.default_rng(seed)
    lam_grid = common_lambda_grid(mid_layers, substrate=substrate, lam_pts=2200)
    sun_interp = None
    if sun_df is not None:
        sun_um = sun_df["wl_nm"].values / 1000.0
        sun_W_m2_m = sun_df["global_tilt_W_m2_nm"].values * 1e9
        sun_interp = np.interp(lam_grid, sun_um, sun_W_m2_m, left=0.0, right=0.0)
    bounds = [thickness_bounds_for_layer(m) for m in mid_layers]
    best = {
        "mid_layers": mid_layers,
        "N_total": len(mid_layers) + 1,
        "lam_grid": lam_grid,
        "sun_interp": sun_interp,
        "best_d_um": None,
        "eps_best": None,
        "Ts_star": None,
        "deltaT": np.nan,
        "A_solar": np.nan,
        "E_irwin": np.nan,
        "C_raw_mean": np.nan,
        "C_raw_std": np.nan,
        "C_raw_samples": None,
    }
    best_dT = -1e18
    for it in range(n_iter):
        d = np.array([rng.uniform(lo, hi) for (lo, hi) in bounds], dtype=float)
        eps = compute_eps_for_stack(mid_layers, d, lam_grid, substrate=substrate)
        Ts_star = solve_Ts_star(eps, lam_grid, Ta=Ta, eps_sky=eps_sky, hc=hc, sun_interp=sun_interp)
        if Ts_star is None:
            continue
        dT = Ta - Ts_star
        if dT > best_dT:
            A_solar = band_avg(lam_grid, eps, 0.3, 2.5, weights=sun_interp)
            E_irwin = band_avg(lam_grid, eps, 8.0, 13.0, weights=None)
            C_mean, C_std, C_samples = cost_components(
                mid_layers, d, N_total=len(mid_layers)+1, seed=seed*1000 + it
            )
            best_dT = dT
            best.update({
                "best_d_um": d,
                "eps_best": eps,
                "Ts_star": float(Ts_star),
                "deltaT": float(dT),
                "A_solar": float(A_solar),
                "E_irwin": float(E_irwin),
                "C_raw_mean": float(C_mean),
                "C_raw_std": float(C_std),
                "C_raw_samples": C_samples,
            })
    return best

# Calculate Pareto front
def pareto_front(records):
    objs = []
    idxs = []
    for i, r in enumerate(records):
        if np.isnan(r["deltaT"]) or np.isnan(r["C_rob"]) or np.isnan(r["A_solar"]):
            continue
        if r["A_solar"] > ALPHA_SOLAR_MAX:
            continue
        objs.append([r["deltaT"], r["C_rob"], r["A_solar"]])
        idxs.append(i)
    if not objs:
        return np.zeros(len(records), dtype=bool)
    X = np.array(objs, dtype=float)
    is_p = np.ones(len(objs), dtype=bool)
    for i in range(len(objs)):
        if not is_p[i]:
            continue
        for j in range(len(objs)):
            if i == j:
                continue
            better_or_equal = (X[j,0] >= X[i,0]) and (X[j,1] <= X[i,1]) and (X[j,2] <= X[i,2])
            strictly_better = (X[j,0] >  X[i,0]) or  (X[j,1] <  X[i,1]) or  (X[j,2] <  X[i,2])
            if better_or_equal and strictly_better:
                is_p[i] = False
                break
    out = np.zeros(len(records), dtype=bool)
    for flag, orig_i in zip(is_p, idxs):
        out[orig_i] = flag
    return out

# Main execution
results = []
for idx, mid_layers in enumerate(MID_STACKS):
    r = random_search_one_stack(
        mid_layers,
        n_iter=N_ITER_PER_STACK,
        seed=idx,
        substrate="Ag",
        Ta=Ta, eps_sky=eps_sky, hc=hc
    )
    results.append(r)

# Global cost normalization
raw_means = np.array([r["C_raw_mean"] for r in results if not np.isnan(r["C_raw_mean"])], dtype=float)
if len(raw_means) == 0:
    raise RuntimeError("No valid candidates found")
Cmin, Cmax = float(np.min(raw_means)), float(np.max(raw_means))
den = (Cmax - Cmin) if (Cmax > Cmin) else 1.0

for r in results:
    if np.isnan(r["C_raw_mean"]):
        r["C_rob"] = np.nan
        continue
    hat_mean = (r["C_raw_mean"] - Cmin) / den
    hat_std  = (r["C_raw_std"]) / den
    r["C_rob"] = float(hat_mean + eta * hat_std)

# Calculate Pareto front
is_pareto = pareto_front(results)
for r, f in zip(results, is_pareto):
    r["is_pareto"] = bool(f)

# Generate stack string
def stack_str(r):
    return "/".join(r["mid_layers"] + ["Ag"])

# Prepare output data
rows = []
for r in results:
    rows.append({
        "stack_layers_no_air": stack_str(r),
        "N_total_including_Ag": r["N_total"],
        "best_d_um_mid": "" if r["best_d_um"] is None else ",".join([f"{x:.6g}" for x in r["best_d_um"]]),
        "deltaT_K": r["deltaT"],
        "Ts_star_K": r["Ts_star"],
        "A_solar_0p3_2p5": r["A_solar"],
        "E_ir_8_13": r["E_irwin"],
        "C_raw_mean": r["C_raw_mean"],
        "C_raw_std": r["C_raw_std"],
        "C_rob": r["C_rob"],
        "is_pareto": r["is_pareto"],
    })

# Save CSV files
df_all = pd.DataFrame(rows)
df_all.to_csv(os.path.join(OUT_DIR, "all_candidates.csv"), index=False, encoding="utf-8-sig")
df_pf = df_all[df_all["is_pareto"]].copy()
df_pf.to_csv(os.path.join(OUT_DIR, "pareto_front.csv"), index=False, encoding="utf-8-sig")

# Save Pareto scatter plot
def save_pareto_scatter(df_all, out_png):
    df = df_all.dropna(subset=["deltaT_K", "C_rob", "A_solar_0p3_2p5"]).copy()
    df = df[df["A_solar_0p3_2p5"] <= ALPHA_SOLAR_MAX].copy()
    pf = df[df["is_pareto"] == True]
    plt.figure(figsize=(8.6, 5.4))
    sc = plt.scatter(df["C_rob"], df["deltaT_K"], c=df["A_solar_0p3_2p5"], s=18)
    plt.scatter(pf["C_rob"], pf["deltaT_K"], facecolors="none", edgecolors="k", s=70, linewidths=1.2)
    plt.xlabel("Robust normalized cost  $C_{rob}$")
    plt.ylabel(r"Cooling performance  $\Delta T$ (K)")
    plt.title("Candidates scatter (color=A_solar), Pareto front highlighted")
    plt.grid(True, linestyle=":")
    cb = plt.colorbar(sc)
    cb.set_label(r"$A_{solar}$ (0.3–2.5 μm)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=240)
    plt.close()

save_pareto_scatter(df_all, os.path.join(OUT_DIR, "pareto_scatter.png"))

# Save emissivity plots for top Pareto candidates
pareto_idx = [i for i, r in enumerate(results) if r.get("is_pareto", False)]
pareto_sorted = sorted(
    [results[i] for i in pareto_idx],
    key=lambda r: (r["deltaT"] if not np.isnan(r["deltaT"]) else -1e9),
    reverse=True
)

def plot_eps_record(r, rank_id, out_png):
    lam = r["lam_grid"]
    eps = r["eps_best"]
    if eps is None:
        return
    plt.figure(figsize=(9.2, 4.8))
    plt.plot(lam, eps)
    plt.axvspan(0.3, 2.5, alpha=0.12)
    plt.axvspan(8.0, 13.0, alpha=0.12)
    plt.ylim(0, 1.02)
    plt.xlabel("Wavelength λ (μm)")
    plt.ylabel("Emissivity ε(λ)")
    title = f"Pareto Rank {rank_id}: " + "/".join(r["mid_layers"] + ["Ag"])
    subtitle = f"ΔT={r['deltaT']:.2f}K,  Crob={r['C_rob']:.3f},  A_solar={r['A_solar']:.3f}"
    plt.title(title + "\n" + subtitle)
    plt.grid(True, linestyle=":")
    plt.tight_layout()
    plt.savefig(out_png, dpi=240)
    plt.close()

for i, r in enumerate(pareto_sorted[:PARETO_PLOT_TOPK], start=1):
    plot_eps_record(r, i, os.path.join(OUT_DIR, f"eps_pareto_rank_{i:02d}.png"))
