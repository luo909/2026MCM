import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import brentq
import subprocess

# =========================
# 0) User settings
# =========================
# Use absolute path based on script location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "材料反射折射数据")
SUN_FILE_XLS = os.path.join(SCRIPT_DIR, "astmg173.xls")

# 你的材料清单（你给的 ml），这里额外含 PSDM（你也上传了）
ml = ['Ag','PC','PET','PS','SiO2','Al2O3','PEI','PMMA','TiO2','PSDM']

# 输出图文件名
FIG_DIR = os.path.join(os.getcwd(), "figure")
os.makedirs(FIG_DIR, exist_ok=True)
OUT_FIG_61 = os.path.join(FIG_DIR, "fig6_1_material_nk.png")
OUT_FIG_62 = os.path.join(FIG_DIR, "fig6_2_emissivity_with_sun.png")
OUT_FIG_63 = os.path.join(FIG_DIR, "fig6_3_pnet_curve_with_sun.png")
OUT_FIG_64 = os.path.join(FIG_DIR, "fig6_4_convergence_with_sun.png")

# =========================
# 1) Load material n,k data
# =========================
def load_material_xlsx(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    # guess columns
    lam_col = None
    for c in df.columns:
        if str(c).lower() in ['lambda', 'wavelength', 'lam', 'tabulated']:
            lam_col = c
            break
    if lam_col is None:
        lam_col = df.columns[0]

    n_col = None
    k_col = None
    for c in df.columns:
        if str(c).lower() == 'n':
            n_col = c
        if str(c).lower() == 'k':
            k_col = c
    if n_col is None or k_col is None:
        raise ValueError(f"Cannot find n/k columns in {path}, columns={df.columns}")

    df = df[[lam_col, n_col, k_col]].dropna()
    df.columns = ['lambda_um', 'n', 'k']
    df = df.sort_values('lambda_um').reset_index(drop=True)
    return df

mat_data = {}
for m in ml:
    f = os.path.join(DATA_DIR, f"{m}.xlsx")
    if not os.path.exists(f):
        raise FileNotFoundError(f"Missing material file: {f}")
    mat_data[m] = load_material_xlsx(f)

ranges = {m: (df.lambda_um.min(), df.lambda_um.max()) for m, df in mat_data.items()}

def interp_nk(material: str, lam_um_grid: np.ndarray) -> np.ndarray:
    df = mat_data[material]
    n = np.interp(lam_um_grid, df.lambda_um.values, df.n.values)
    k = np.interp(lam_um_grid, df.lambda_um.values, df.k.values)
    return n + 1j * k

# =========================
# 2) Load ASTM G173 solar spectrum (Global tilt)
#    - .xls needs xlrd; so we convert to xlsx via libreoffice/soffice
# =========================
def load_astmg173_global_tilt(xls_path: str) -> pd.DataFrame:
    if not os.path.exists(xls_path):
        raise FileNotFoundError(f"Missing solar spectrum file: {xls_path}")

    # Try to read xls directly with pandas
    try:
        xls = pd.ExcelFile(xls_path)
        if "SMARTS2" not in xls.sheet_names:
            raise ValueError(f"SMARTS2 sheet not found, sheets={xls.sheet_names}")

        raw = pd.read_excel(xls_path, sheet_name="SMARTS2")
        # first row is header text
        hdr = raw.iloc[0].tolist()
        df = raw.iloc[1:].copy()
        df.columns = ['wl_nm', 'Etr', 'Global_tilt', 'Direct']
        df = df.apply(pd.to_numeric, errors='coerce').dropna()
        return df
    except Exception as e:
        print(f"Error reading xls directly: {e}")
        print("Attempting xlsx conversion...")
        
        # Fallback to conversion if direct read fails
        xlsx_path = os.path.splitext(xls_path)[0] + ".xlsx"
        if not os.path.exists(xlsx_path):
            # convert using libreoffice/soffice
            cmd = (
                f'(soffice --headless --convert-to xlsx --outdir "{os.path.dirname(xls_path)}" "{xls_path}" '
                f'2>/dev/null || libreoffice --headless --convert-to xlsx --outdir "{os.path.dirname(xls_path)}" "{xls_path}" 2>/dev/null)'
            )
            subprocess.run(["bash", "-lc", cmd], check=True)

        xls = pd.ExcelFile(xlsx_path)
        if "SMARTS2" not in xls.sheet_names:
            raise ValueError(f"SMARTS2 sheet not found, sheets={xls.sheet_names}")

        raw = pd.read_excel(xlsx_path, sheet_name="SMARTS2")
        # first row is header text
        hdr = raw.iloc[0].tolist()
        df = raw.iloc[1:].copy()
        df.columns = ['wl_nm', 'Etr', 'Global_tilt', 'Direct']
        df = df.apply(pd.to_numeric, errors='coerce').dropna()
        return df

sun_df = load_astmg173_global_tilt(SUN_FILE_XLS)

# Convert to (um, W/m^2/m)
sun_um = sun_df.wl_nm.values / 1000.0
sun_W_m2_nm = sun_df.Global_tilt.values
sun_W_m2_m = sun_W_m2_nm * 1e9  # per nm -> per m

# sanity check total irradiance ~ 1000 W/m^2
total_irr = np.trapz(sun_W_m2_m, sun_df.wl_nm.values * 1e-9)
print("ASTM G173 Global tilt total irradiance (approx):", total_irr, "W/m^2")

# =========================
# 3) Optics: multilayer reflectance (normal incidence, recursive)
# =========================
def multilayer_reflectance_recursive(lam_um: float, n_stack: list, d_stack_um: list) -> float:
    """
    n_stack: [n0, n1, ..., nN, ns] complex
    d_stack_um: [d1,...,dN] thickness in um
    """
    lam = lam_um * 1e-6
    N = len(d_stack_um)
    # start from last interface between layer N and substrate
    r_eff = (n_stack[N] - n_stack[N+1]) / (n_stack[N] + n_stack[N+1])
    for j in range(N - 1, -1, -1):
        n_j = n_stack[j + 1]
        n_prev = n_stack[j]
        r_j = (n_prev - n_j) / (n_prev + n_j)
        delta = 2 * np.pi * n_j * (d_stack_um[j] * 1e-6) / lam
        phase = np.exp(2j * delta)
        r_eff = (r_j + r_eff * phase) / (1 + r_j * r_eff * phase)
    return float(np.abs(r_eff) ** 2)

# =========================
# 4) Thermal: net cooling power
# =========================
h = 6.62607015e-34
c = 299792458.0
kB = 1.380649e-23

def blackbody_exitance_per_m(lam_m: np.ndarray, T: float) -> np.ndarray:
    # spectral exitance per wavelength (W/m^3) = pi*B_lambda
    return (2 * np.pi * h * c**2) / (lam_m**5) / (np.exp(h * c / (lam_m * kB * T)) - 1)

def P_net(Ts, Ta, lam_um_grid, eps_lambda, eps_sky=0.8, hc=8.0, sun_spec_W_m2_m=None):
    lam_m = lam_um_grid * 1e-6
    M_Ts = blackbody_exitance_per_m(lam_m, Ts)
    M_Ta = blackbody_exitance_per_m(lam_m, Ta)
    P_rad = np.trapz(eps_lambda * M_Ts, lam_m)
    P_atm = np.trapz(eps_lambda * eps_sky * M_Ta, lam_m)
    P_sun = 0.0
    if sun_spec_W_m2_m is not None:
        P_sun = np.trapz(eps_lambda * sun_spec_W_m2_m, lam_m)
    P_nonrad = hc * (Ta - Ts)
    return P_rad - P_atm - P_sun - P_nonrad

# =========================
# 5) Define example stack + lambda grid + solar interpolation
# =========================
# Example stack: Air / SiO2 / TiO2 / PSDM / Ag  (Ag as opaque back reflector)
stack_layers = ['SiO2', 'TiO2', 'PSDM']
substrate = 'Ag'

lam_min = max([0.4, ranges['SiO2'][0], ranges['TiO2'][0], ranges['PSDM'][0], ranges['Ag'][0]])
lam_max = min([ranges['SiO2'][1], ranges['TiO2'][1], ranges['PSDM'][1], ranges['Ag'][1]])
lam_grid = np.linspace(lam_min, lam_max, 2500)

# solar spectrum interpolated to lam_grid (outside solar range -> 0)
sun_interp = np.interp(lam_grid, sun_um, sun_W_m2_m, left=0.0, right=0.0)

def emissivity_for_design(d_um_vec):
    # n0=air ~1
    n0 = np.ones_like(lam_grid, dtype=complex)
    n_list = [n0]
    for layer in stack_layers:
        n_list.append(interp_nk(layer, lam_grid))
    ns = interp_nk(substrate, lam_grid)
    n_list.append(ns)

    # reflectance spectrum
    R = np.array([
        multilayer_reflectance_recursive(lam_grid[i], [n_list[0][i], n_list[1][i], n_list[2][i], n_list[3][i], n_list[4][i]], d_um_vec)
        for i in range(len(lam_grid))
    ])
    eps = 1.0 - R  # opaque assumption on Ag
    return eps

def deltaT_for_design(d_um_vec, Ta=300.0, eps_sky=0.8, hc=8.0):
    eps = emissivity_for_design(d_um_vec)
    f = lambda T: P_net(T, Ta, lam_grid, eps, eps_sky=eps_sky, hc=hc, sun_spec_W_m2_m=sun_interp)

    a, b = 200.0, Ta
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        b2 = 350.0
        fb2 = f(b2)
        if fa * fb2 > 0:
            return None
        Ts_star = brentq(f, a, b2)
    else:
        Ts_star = brentq(f, a, b)

    return Ta - Ts_star, Ts_star, eps

# =========================
# 6) Plot 6.1: material n/k
# =========================
def plot_material_nk():
    fig = plt.figure(figsize=(8, 5))
    ax1 = plt.gca()
    ax2 = ax1.twinx()

    for m in ml:
        df = mat_data[m]
        ax1.plot(df.lambda_um, df.n)                 # n solid
        ax2.plot(df.lambda_um, df.k, linestyle='--') # k dashed

    ax1.set_xscale('log')
    ax2.set_yscale('log')

    ax1.set_xlabel('Wavelength λ (μm)')
    ax1.set_ylabel('n(λ)')
    ax2.set_ylabel('k(λ)')
    ax1.set_title('Optical constants of candidate materials (solid: n, dashed: k)')
    ax1.grid(True, which='both', linestyle=':')

    fig.tight_layout()
    fig.savefig(OUT_FIG_61, dpi=200)
    plt.close(fig)

# =========================
# 7) Plot 6.2/6.3/6.4: emissivity, P_net curve, convergence
# =========================
def random_search_optimize(iters=300, seed=7):
    rng = np.random.default_rng(seed)
    best = -1e9
    best_d = None
    best_eps = None
    best_Ts = None
    best_hist = []

    for _ in range(iters):
        # thickness ranges (μm) — 可按你的论文设定改
        d1 = rng.uniform(0.05, 2.0)    # SiO2
        d2 = rng.uniform(0.05, 1.0)    # TiO2
        d3 = rng.uniform(10.0, 200.0)  # PDMS-like (PSDM)

        out = deltaT_for_design([d1, d2, d3])
        if out is None:
            best_hist.append(best if best > -1e8 else np.nan)
            continue

        deltaT, Ts_star, eps = out
        if deltaT > best:
            best = deltaT
            best_d = (d1, d2, d3)
            best_eps = eps
            best_Ts = Ts_star
        best_hist.append(best)

    return best, best_d, best_eps, best_Ts, best_hist

def plot_emissivity(best_d, best_eps):
    fig = plt.figure(figsize=(8, 5))
    ax = plt.gca()
    ax.plot(lam_grid, best_eps)
    for x in [0.3, 2.5, 8.0, 13.0]:
        ax.axvline(x, linestyle=':')

    ax.set_xscale('log')
    ax.set_xlabel('Wavelength λ (μm)')
    ax.set_ylabel('Emissivity ε(λ)')
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(
        f'Example multilayer emissivity ε(λ) (with ASTM G173 solar in evaluation)\n'
        f'Air / SiO2 / TiO2 / PSDM / Ag ; thicknesses (μm): {best_d[0]:.3f}, {best_d[1]:.3f}, {best_d[2]:.1f}'
    )
    ax.grid(True, which='both', linestyle=':')

    fig.tight_layout()
    fig.savefig(OUT_FIG_62, dpi=200)
    plt.close(fig)

def plot_pnet_curve(best_eps, Ta=300.0, eps_sky=0.8, hc=8.0):
    Ts_grid = np.linspace(240, 320, 500)
    P_vals = np.array([
        P_net(Ts, Ta, lam_grid, best_eps, eps_sky=eps_sky, hc=hc, sun_spec_W_m2_m=sun_interp)
        for Ts in Ts_grid
    ])

    # find root
    idx = np.where(np.sign(P_vals[:-1]) != np.sign(P_vals[1:]))[0]
    Ts_star = None
    if len(idx) > 0:
        Ts_star = brentq(
            lambda T: P_net(T, Ta, lam_grid, best_eps, eps_sky=eps_sky, hc=hc, sun_spec_W_m2_m=sun_interp),
            Ts_grid[idx[0]], Ts_grid[idx[0] + 1]
        )

    fig = plt.figure(figsize=(8, 5))
    ax = plt.gca()
    ax.plot(Ts_grid, P_vals)
    ax.axhline(0, linestyle=':')
    if Ts_star is not None:
        ax.axvline(Ts_star, linestyle=':')

    ax.set_xlabel('Surface temperature Ts (K)')
    ax.set_ylabel('Net cooling power P_net (W/m²)')
    title = f'Net cooling power curve (with ASTM G173 Global Tilt solar spectrum)\nTa={Ta:.0f}K, ε_sky={eps_sky}, hc={hc} W/m²K'
    if Ts_star is not None:
        title += f', Ts*={Ts_star:.2f}K, ΔT={Ta-Ts_star:.2f}K'
    ax.set_title(title)
    ax.grid(True, linestyle=':')

    fig.tight_layout()
    fig.savefig(OUT_FIG_63, dpi=200)
    plt.close(fig)

def plot_convergence(best_hist):
    fig = plt.figure(figsize=(8, 5))
    ax = plt.gca()
    ax.plot(np.arange(1, len(best_hist) + 1), best_hist)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Best ΔT so far (K)')
    ax.set_title('Optimization convergence (random search demo, with solar absorption)\nObjective: maximize ΔT ; fixed materials (SiO2/TiO2/PSDM on Ag)')
    ax.grid(True, linestyle=':')

    fig.tight_layout()
    fig.savefig(OUT_FIG_64, dpi=200)
    plt.close(fig)

# =========================
# 8) Run all
# =========================
if __name__ == "__main__":
    plot_material_nk()

    best, best_d, best_eps, best_Ts, best_hist = random_search_optimize(iters=300, seed=7)
    print("Best ΔT:", best)
    print("Best thicknesses (um):", best_d)
    print("Best Ts*:", best_Ts)

    plot_emissivity(best_d, best_eps)
    plot_pnet_curve(best_eps, Ta=300.0, eps_sky=0.8, hc=8.0)
    plot_convergence(best_hist)

    print("Saved figures:")
    print(" -", OUT_FIG_61)
    print(" -", OUT_FIG_62)
    print(" -", OUT_FIG_63)
    print(" -", OUT_FIG_64)
