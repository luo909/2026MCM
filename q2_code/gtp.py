# -*- coding: utf-8 -*-
"""
Figures for Q2 (excluding Fig 6.1): Fig2, Fig3, Fig4, Fig5
Data format expected (tab-separated is fine):
Wavelength (μm) | Emissivity (d=1μm) | Emissivity (d=10μm) | ... | Emissivity (d=500μm)

How to use:
1) Save your full table as a TSV (recommended) named: emissivity_data.tsv
2) Run this script.
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------
# 0) Load emissivity table
# ---------------------------
# Get the directory of the current script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Construct the path to the data file relative to the script's location
DATA_PATH = os.path.join(SCRIPT_DIR, "../q1_code/spectral_emissivity_data.xlsx")  # <- change if needed

# If your file is tab-separated, this works. If it’s comma-separated, change sep=','.
df = pd.read_excel(DATA_PATH)

# Identify wavelength column
wl_col_candidates = [c for c in df.columns if "Wavelength" in c]
if not wl_col_candidates:
    raise ValueError("Cannot find wavelength column. Expected something like 'Wavelength (μm)'.")
wl_col = wl_col_candidates[0]

wl_um = df[wl_col].astype(float).to_numpy()

# Extract thicknesses from emissivity columns
def extract_thickness_um(col_name: str):
    # Works for: "Emissivity (d=1μm)" or "Emissivity (d=1um)" or similar
    m = re.search(r"d\s*=\s*([0-9.]+)\s*(?:μm|um)", col_name)
    return float(m.group(1)) if m else None

emis_cols = [c for c in df.columns if "Emissivity" in c]
thickness_um = []
for c in emis_cols:
    t = extract_thickness_um(c)
    if t is None:
        raise ValueError(f"Cannot parse thickness from column: {c}")
    thickness_um.append(t)

# Sort by thickness ascending
order = np.argsort(thickness_um)
thickness_um = np.array(thickness_um)[order]
emis_cols = np.array(emis_cols)[order].tolist()

# Emissivity matrix: shape (n_lambda, n_thickness)
E = df[emis_cols].astype(float).to_numpy()

# Convenience map: thickness -> emissivity vector
E_by_d = {float(d): E[:, i] for i, d in enumerate(thickness_um)}


# ---------------------------
# 1) Physics helpers
# ---------------------------
h = 6.62607015e-34      # Planck constant (J s)
c = 299792458.0         # speed of light (m/s)
kB = 1.380649e-23       # Boltzmann constant (J/K)

def planck_M_lambda_W_m2_um(lam_um: np.ndarray, T: float) -> np.ndarray:
    """
    Spectral exitance (hemispherical), M_lambda, in W/m^2/um
    using Planck law: M_lambda = pi * B_lambda
    """
    lam_m = lam_um * 1e-6
    # Avoid divide-by-zero
    lam_m = np.clip(lam_m, 1e-12, None)
    # B_lambda (W sr^-1 m^-3)
    B = (2*h*c**2) / (lam_m**5) / (np.exp((h*c)/(lam_m*kB*T)) - 1.0)
    M = np.pi * B  # W m^-3
    return M * 1e-6  # -> W m^-2 um^-1

def normalize_solar_spectrum_to_1000W(lam_um: np.ndarray,
                                      lam_min=0.3, lam_max=2.5,
                                      T_sun=5778.0,
                                      target_irradiance=1000.0) -> np.ndarray:
    """
    EASY-GET DATA option: approximate solar spectrum by a 5778K blackbody SHAPE,
    then scale so that integral over [lam_min, lam_max] equals 1000 W/m^2.
    Returns E_sun(lam) in W/m^2/um defined on lam_um grid.
    """
    S = planck_M_lambda_W_m2_um(lam_um, T_sun)  # shape only
    mask = (lam_um >= lam_min) & (lam_um <= lam_max)
    area = np.trapz(S[mask], lam_um[mask])
    if area <= 0:
        raise ValueError("Solar spectrum normalization failed (area <= 0).")
    scale = target_irradiance / area
    return S * scale

# Solar spectrum (easy-get, no external files)
E_sun = normalize_solar_spectrum_to_1000W(wl_um, lam_min=0.3, lam_max=2.5,
                                          T_sun=5778.0, target_irradiance=1000.0)

def integrate_over(lam_um: np.ndarray, y: np.ndarray, a: float, b: float) -> float:
    mask = (lam_um >= a) & (lam_um <= b)
    if mask.sum() < 2:
        return float("nan")
    return float(np.trapz(y[mask], lam_um[mask]))

def window_mean_emissivity(eps_lam: np.ndarray, lam_um: np.ndarray, a=8.0, b=13.0) -> float:
    return integrate_over(lam_um, eps_lam, a, b) / (b - a)

def solar_absorbed_power(eps_lam: np.ndarray, lam_um: np.ndarray, E_sun_lam: np.ndarray,
                         a=0.4, b=2.5) -> float:
    # P_sun = ∫ eps(λ) * E_sun(λ) dλ
    mask = (lam_um >= a) & (lam_um <= b)
    return float(np.trapz(eps_lam[mask] * E_sun_lam[mask], lam_um[mask]))

def solar_weighted_absorptance(eps_lam: np.ndarray, lam_um: np.ndarray, E_sun_lam: np.ndarray,
                               a=0.4, b=2.5) -> float:
    mask = (lam_um >= a) & (lam_um <= b)
    num = np.trapz(eps_lam[mask] * E_sun_lam[mask], lam_um[mask])
    den = np.trapz(E_sun_lam[mask], lam_um[mask])
    return float(num / den) if den > 0 else float("nan")


# ---------------------------
# 2) Build Q2 metrics for each thickness
# ---------------------------
Ta = 300.0  # K (baseline ambient temperature)

# Parameters for sensitivity (gray sky + convective coefficient)
eps_sky_list = [0.7, 0.8, 0.9]
hc_list = [5.0, 8.0, 12.0]  # W/m^2/K

# Precompute sky-integral kernel at Ta
M_Ta = planck_M_lambda_W_m2_um(wl_um, Ta)

# Precompute P_sun(d), alpha_solar(d), window_mean(d)
P_sun_by_d = {}
alpha_solar_by_d = {}
eps_win_by_d = {}
for d in thickness_um:
    eps = E_by_d[float(d)]
    P_sun_by_d[float(d)] = solar_absorbed_power(eps, wl_um, E_sun, a=0.4, b=2.5)
    alpha_solar_by_d[float(d)] = solar_weighted_absorptance(eps, wl_um, E_sun, a=0.4, b=2.5)
    eps_win_by_d[float(d)] = window_mean_emissivity(eps, wl_um, a=8.0, b=13.0)

# Solve equilibrium temperature Ts*: P_net(Ts)=0 for each (d, eps_sky, hc)
def P_net(Ts: float, eps_lam: np.ndarray, P_sun: float, eps_sky_eff: float, hc: float,
          lam_um: np.ndarray, M_Ta: np.ndarray) -> float:
    M_Ts = planck_M_lambda_W_m2_um(lam_um, Ts)
    P_rad = np.trapz(eps_lam * M_Ts, lam_um)
    P_atm = eps_sky_eff * np.trapz(eps_lam * M_Ta, lam_um)
    P_nonrad = hc * (Ta - Ts)
    return float(P_rad - P_atm - P_sun - P_nonrad)

def solve_equilibrium_Ts(eps_lam: np.ndarray, P_sun: float, eps_sky_eff: float, hc: float,
                         lam_um: np.ndarray, M_Ta: np.ndarray,
                         T_low: float, T_high: float, n_grid=2001):
    """
    Robust bracket search + linear interpolation root.
    If no sign change, returns np.nan.
    """
    Ts_grid = np.linspace(T_low, T_high, n_grid)
    vals = np.array([P_net(Ts, eps_lam, P_sun, eps_sky_eff, hc, lam_um, M_Ta) for Ts in Ts_grid])
    s = np.sign(vals)
    idx = np.where(s[:-1] * s[1:] <= 0)[0]  # sign change or exact zero
    if len(idx) == 0:
        return np.nan
    i = idx[0]
    x0, x1 = Ts_grid[i], Ts_grid[i+1]
    y0, y1 = vals[i], vals[i+1]
    if y1 == y0:
        return float(x0)
    return float(x0 - y0 * (x1 - x0) / (y1 - y0))

Ts_star = {}   # (d, eps_sky, hc) -> Ts*
DeltaT = {}    # (d, eps_sky, hc) -> Ta - Ts*

for d in thickness_um:
    eps = E_by_d[float(d)]
    Ps = P_sun_by_d[float(d)]
    for eps_sky in eps_sky_list:
        for hc in hc_list:
            Ts_eq = solve_equilibrium_Ts(
                eps_lam=eps, P_sun=Ps, eps_sky_eff=eps_sky, hc=hc,
                lam_um=wl_um, M_Ta=M_Ta,
                T_low=Ta-60.0, T_high=Ta+20.0
            )
            Ts_star[(float(d), eps_sky, hc)] = Ts_eq
            DeltaT[(float(d), eps_sky, hc)] = float(Ta - Ts_eq) if np.isfinite(Ts_eq) else np.nan


# ---------------------------
# 3) FIG2: window mean emissivity vs thickness
# ---------------------------
fig = plt.figure()
x = thickness_um
y = np.array([eps_win_by_d[float(d)] for d in x])
plt.plot(x, y, marker="o")
plt.xscale("log")
plt.xlabel("Film thickness d (um)")
plt.ylabel("Mean emissivity in 8–13 um")
plt.grid(True, which="both", linestyle="--", linewidth=0.5)
# Save the figure instead of showing it
plt.savefig(os.path.join(SCRIPT_DIR, "fig2_window_mean_emissivity_vs_thickness.png"), dpi=300, bbox_inches='tight')
plt.close()


# ---------------------------
# 4) FIG3: solar absorbed power vs thickness
# ---------------------------
fig = plt.figure()
y3 = np.array([P_sun_by_d[float(d)] for d in x])
plt.plot(x, y3, marker="o")
plt.xscale("log")
plt.xlabel("Film thickness d (um)")
plt.ylabel("Solar absorbed power P_sun (W/m^2)")
plt.grid(True, which="both", linestyle="--", linewidth=0.5)
# Save the figure instead of showing it
plt.savefig(os.path.join(SCRIPT_DIR, "fig3_solar_absorbed_power_vs_thickness.png"), dpi=300, bbox_inches='tight')
plt.close()

# (Optional) If you also want alpha_solar as a separate figure:
fig = plt.figure()
y3b = np.array([alpha_solar_by_d[float(d)] for d in x])
plt.plot(x, y3b, marker="o")
plt.xscale("log")
plt.xlabel("Film thickness d (um)")
plt.ylabel("Solar-weighted absorptance alpha_solar (-)")
plt.grid(True, which="both", linestyle="--", linewidth=0.5)
# Save the figure instead of showing it
plt.savefig(os.path.join(SCRIPT_DIR, "fig3b_solar_weighted_absorptance_vs_thickness.png"), dpi=300, bbox_inches='tight')
plt.close()


# ---------------------------
# 5) FIG4: P_net(Ts) curves for baseline parameters
# ---------------------------
eps_sky_baseline = 0.8
hc_baseline = 8.0
Ts_grid = np.linspace(Ta-40.0, Ta+10.0, 600)

fig = plt.figure()
for d in thickness_um:
    eps = E_by_d[float(d)]
    Ps = P_sun_by_d[float(d)]
    vals = [P_net(Ts, eps, Ps, eps_sky_baseline, hc_baseline, wl_um, M_Ta) for Ts in Ts_grid]
    plt.plot(Ts_grid, vals, label=f"d={int(d)} um")
plt.axhline(0.0)
plt.axvline(Ta, linestyle="--")
plt.xlabel("Surface temperature Ts (K)")
plt.ylabel("Net cooling power P_net (W/m^2)")
plt.grid(True, linestyle="--", linewidth=0.5)
plt.legend(ncol=2, fontsize=8)
# Save the figure instead of showing it
plt.savefig(os.path.join(SCRIPT_DIR, "fig4_p_net_vs_ts_baseline.png"), dpi=300, bbox_inches='tight')
plt.close()


# ---------------------------
# 6) FIG5: DeltaT vs thickness with bands (sensitivity over hc for each eps_sky)
# ---------------------------
fig = plt.figure()
for eps_sky in eps_sky_list:
    # For each thickness, take min/max over hc_list
    dt_min = []
    dt_max = []
    dt_mid = []
    for d in thickness_um:
        vals = np.array([DeltaT[(float(d), eps_sky, hc)] for hc in hc_list], dtype=float)
        dt_min.append(np.nanmin(vals))
        dt_max.append(np.nanmax(vals))
        dt_mid.append(np.nanmean(vals))
    dt_min = np.array(dt_min)
    dt_max = np.array(dt_max)
    dt_mid = np.array(dt_mid)

    # Line + uncertainty band (no manual colors)
    plt.plot(thickness_um, dt_mid, marker="o", label=f"eps_sky={eps_sky}")
    plt.fill_between(thickness_um, dt_min, dt_max, alpha=0.2)

plt.xscale("log")
plt.xlabel("Film thickness d (um)")
plt.ylabel("Temperature drop DeltaT = Ta - Ts* (K)")
plt.grid(True, which="both", linestyle="--", linewidth=0.5)
plt.legend()
# Save the figure instead of showing it
plt.savefig(os.path.join(SCRIPT_DIR, "fig5_delta_t_vs_thickness.png"), dpi=300, bbox_inches='tight')
plt.close()


# ---------------------------
# 7) (Optional) Export a summary table for the paper
# ---------------------------
rows = []
for d in thickness_um:
    rows.append({
        "d_um": float(d),
        "eps_win_8_13": eps_win_by_d[float(d)],
        "P_sun_W_m2": P_sun_by_d[float(d)],
        "alpha_solar": alpha_solar_by_d[float(d)],
        "DeltaT_baseline_K": DeltaT[(float(d), 0.8, 8.0)],
        "Ts_star_baseline_K": Ts_star[(float(d), 0.8, 8.0)]
    })
summary = pd.DataFrame(rows)
print(summary.to_string(index=False))
# Save summary table
summary.to_csv(os.path.join(SCRIPT_DIR, "q2_summary.csv"), index=False)


# ---------------------------
# 8) Save plotting data as tables
# ---------------------------
print("\nSaving plotting data tables...")

# Fig2 data: Window mean emissivity vs thickness
fig2_data = pd.DataFrame({
    "d_um": thickness_um,
    "eps_win_8_13": [eps_win_by_d[float(d)] for d in thickness_um]
})
fig2_data.to_csv(os.path.join(SCRIPT_DIR, "fig2_data.csv"), index=False)
print("✓ Fig2 data saved: fig2_data.csv")

# Fig3 data: Solar absorbed power vs thickness
fig3_data = pd.DataFrame({
    "d_um": thickness_um,
    "P_sun_W_m2": [P_sun_by_d[float(d)] for d in thickness_um],
    "alpha_solar": [alpha_solar_by_d[float(d)] for d in thickness_um]
})
fig3_data.to_csv(os.path.join(SCRIPT_DIR, "fig3_data.csv"), index=False)
print("✓ Fig3 data saved: fig3_data.csv")

# Fig4 data: P_net(Ts) curves for baseline parameters
eps_sky_baseline = 0.8
hc_baseline = 8.0
Ts_grid = np.linspace(Ta-40.0, Ta+10.0, 600)
fig4_data = pd.DataFrame({"Ts_K": Ts_grid})
for d in thickness_um:
    eps = E_by_d[float(d)]
    Ps = P_sun_by_d[float(d)]
    vals = [P_net(Ts, eps, Ps, eps_sky_baseline, hc_baseline, wl_um, M_Ta) for Ts in Ts_grid]
    fig4_data[f"P_net_W_m2_d_{int(d)}um"] = vals
fig4_data.to_csv(os.path.join(SCRIPT_DIR, "fig4_data.csv"), index=False)
print("✓ Fig4 data saved: fig4_data.csv")

# Fig5 data: DeltaT vs thickness with bands
fig5_data_rows = []
for d in thickness_um:
    for eps_sky in eps_sky_list:
        for hc in hc_list:
            fig5_data_rows.append({
                "d_um": float(d),
                "eps_sky": eps_sky,
                "hc_W_m2_K": hc,
                "DeltaT_K": DeltaT[(float(d), eps_sky, hc)],
                "Ts_star_K": Ts_star[(float(d), eps_sky, hc)]
            })
fig5_data = pd.DataFrame(fig5_data_rows)
fig5_data.to_csv(os.path.join(SCRIPT_DIR, "fig5_data.csv"), index=False)
print("✓ Fig5 data saved: fig5_data.csv")

print("\nAll plotting data tables saved successfully!")
