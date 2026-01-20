# make_q3_figs.py
# ------------------------------------------------------------
# 生成论文 Q3 第6节的四张图（每个小点 1 张）：
# 6.1 材料 n/k 可视化
# 6.2 示例结构的 ε(λ)
# 6.3 P_net(Ts) 曲线（含太阳光谱则计入 P_sun）
# 6.4 “随机搜索/优化”收敛曲线（当前最优 ΔT vs 迭代）
#
# 你只需要把材料 xlsx 放在 DATA_DIR 下，文件名尽量是 “Ag.xlsx, PC.xlsx, ...”
# 若你的文件名不是这样，请在 MATERIAL_FILES 显式指定路径映射即可。
# ------------------------------------------------------------

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# scipy 只用于求根（平衡温度）
try:
    from scipy.optimize import brentq
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

# =========================
# 0) 路径与材料清单（按你的 ml）
# =========================
ml = ['Ag','PC','PET','PS','SiO2','Al2O3','PEI','PMMA','TiO2']  # 你的材料列表
PDMS_NAME = 'PDMS'  # 若你有 PDMS 或 PSDM 文件，可把名字改成你的文件名基底（不带.xlsx）

DATA_DIR = "材料反射折射数据"  # 你本地/项目里的目录；若都在当前目录，改成 "."
OUT_DIR = "q3_figs"
os.makedirs(OUT_DIR, exist_ok=True)

# 如果你的文件名不是 “材料名.xlsx”，就在这里手动映射：
# 例：MATERIAL_FILES = {"Ag": "/path/to/NKAg.xlsx", "SiO2": "/path/to/SiO2_data.xlsx", ...}
MATERIAL_FILES = {}

# 太阳光谱：可选。放一个 astmg173.xls 或 astmg173.xlsx 在 DATA_DIR 下即可（有则用，没有则忽略）
SUN_FILE_CANDIDATES = [
    os.path.join(DATA_DIR, "astmg173.xls"),
    os.path.join(DATA_DIR, "astmg173.xlsx"),
]

# =========================
# 1) 读材料 (λ, n, k)
# =========================
def _guess_col(df_cols, keys):
    cols_lower = {str(c).strip().lower(): c for c in df_cols}
    for k in keys:
        if k in cols_lower:
            return cols_lower[k]
    return None

def load_material_xlsx(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)

    lam_col = _guess_col(df.columns, ["lambda", "wavelength", "lam", "tabulated", "λ"])
    if lam_col is None:
        lam_col = df.columns[0]

    n_col = _guess_col(df.columns, ["n", "n(λ)", "ref_index", "refractiveindex"])
    k_col = _guess_col(df.columns, ["k", "k(λ)", "ext_coeff", "extinctioncoefficient"])

    if n_col is None or k_col is None:
        # 兜底：尝试用列名里包含 'n'/'k'
        for c in df.columns:
            cl = str(c).lower()
            if n_col is None and cl.strip() == "n":
                n_col = c
            if k_col is None and cl.strip() == "k":
                k_col = c

    if n_col is None or k_col is None:
        raise ValueError(f"Cannot find n/k columns in: {path}. columns={list(df.columns)}")

    out = df[[lam_col, n_col, k_col]].dropna().copy()
    out.columns = ["lambda_um", "n", "k"]
    out["lambda_um"] = pd.to_numeric(out["lambda_um"], errors="coerce")
    out["n"] = pd.to_numeric(out["n"], errors="coerce")
    out["k"] = pd.to_numeric(out["k"], errors="coerce")
    out = out.dropna().sort_values("lambda_um").drop_duplicates("lambda_um").reset_index(drop=True)
    return out

def find_material_file(material: str) -> str:
    if material in MATERIAL_FILES:
        return MATERIAL_FILES[material]

    # 优先找 “material.xlsx”
    direct = os.path.join(DATA_DIR, f"{material}.xlsx")
    if os.path.exists(direct):
        return direct

    # 兜底：找目录里包含 material 的 xlsx
    pattern = os.path.join(DATA_DIR, f"*{material}*.xlsx")
    hits = glob.glob(pattern)
    if hits:
        return hits[0]

    raise FileNotFoundError(f"Cannot find xlsx for material={material}. "
                            f"Try naming it {material}.xlsx or set MATERIAL_FILES['{material}']=<path>")

mat_data = {}
for m in ml:
    try:
        f = find_material_file(m)
        mat_data[m] = load_material_xlsx(f)
    except Exception as e:
        print(f"[WARN] Load material {m} failed: {e}")

if len(mat_data) == 0:
    raise RuntimeError("No material data loaded. Check DATA_DIR / file names / MATERIAL_FILES mapping.")

def interp_nk(material: str, lam_um_grid: np.ndarray) -> np.ndarray:
    df = mat_data[material]
    n = np.interp(lam_um_grid, df["lambda_um"].values, df["n"].values)
    k = np.interp(lam_um_grid, df["lambda_um"].values, df["k"].values)
    return n + 1j * k

def material_range(material: str):
    df = mat_data[material]
    return float(df["lambda_um"].min()), float(df["lambda_um"].max())

# =========================
# 2) 读太阳光谱（可选）：ASTM G173 AM1.5G Global tilt
# =========================
def load_astmg173_global_tilt(path: str) -> pd.DataFrame:
    """
    支持 astmg173.xls 或 astmg173.xlsx。
    典型文件里有 SMARTS2 表，列包含 wavelength(nm) 与 Global tilt（W/m^2/nm）等。
    """
    xl = pd.ExcelFile(path)
    sheet = None
    for cand in ["SMARTS2", "SMARTS 2", "smarts2"]:
        if cand in xl.sheet_names:
            sheet = cand
            break
    if sheet is None:
        # 兜底：随便找一个含 wavelength 的表
        for s in xl.sheet_names:
            tmp = pd.read_excel(path, sheet_name=s, nrows=5)
            if any("wave" in str(c).lower() for c in tmp.columns):
                sheet = s
                break
    if sheet is None:
        raise ValueError(f"Cannot find SMARTS2-like sheet in {path}. sheets={xl.sheet_names}")

    df = pd.read_excel(path, sheet_name=sheet)

    # 处理一些常见格式：可能前几行是说明文字
    # 找到第一行数值数据的位置
    # 先尝试把所有列转 numeric，看哪行开始不是全 NaN
    df2 = df.copy()
    for c in df2.columns:
        df2[c] = pd.to_numeric(df2[c], errors="coerce")
    start_idx = df2.dropna(how="all").index.min()
    df = df.iloc[start_idx:].copy()

    # 猜列
    wl_col = None
    gt_col = None
    for c in df.columns:
        cl = str(c).lower()
        if wl_col is None and ("nm" in cl and ("wave" in cl or "wavelength" in cl or "lambda" in cl)):
            wl_col = c
        if gt_col is None and ("global" in cl and ("tilt" in cl or "tilted" in cl)):
            gt_col = c

    # 兜底：按常见列序：wavelength, Etr, Global tilt, Direct
    if wl_col is None and df.shape[1] >= 1:
        wl_col = df.columns[0]
    if gt_col is None and df.shape[1] >= 3:
        gt_col = df.columns[2]

    out = df[[wl_col, gt_col]].copy()
    out.columns = ["wl_nm", "global_tilt_W_m2_nm"]
    out["wl_nm"] = pd.to_numeric(out["wl_nm"], errors="coerce")
    out["global_tilt_W_m2_nm"] = pd.to_numeric(out["global_tilt_W_m2_nm"], errors="coerce")
    out = out.dropna().sort_values("wl_nm")
    return out

sun_df = None
sun_file = None
for p in SUN_FILE_CANDIDATES:
    if os.path.exists(p):
        sun_file = p
        break

if sun_file:
    try:
        sun_df = load_astmg173_global_tilt(sun_file)
        print(f"[INFO] Solar spectrum loaded: {sun_file}, rows={len(sun_df)}")
    except Exception as e:
        print(f"[WARN] Solar spectrum load failed: {e}")
        sun_df = None
else:
    print("[INFO] No solar spectrum file found (astmg173.xls/xlsx). Will run without P_sun.")

# =========================
# 3) 光学：正入射多层反射率（递推公式，速度快且够用）
# =========================
def multilayer_reflectance_normal(lam_um: float, n_stack: list, d_stack_um: list) -> float:
    """
    n_stack: [n0, n1, ..., nN, ns] 每个是复数（某个波长下的值）
    d_stack_um: [d1,...,dN] 对应 N 层厚度（um）
    返回 R=|r|^2
    """
    lam_m = lam_um * 1e-6
    N = len(d_stack_um)

    # 从最后一层与基底界面开始
    r_eff = (n_stack[N] - n_stack[N+1]) / (n_stack[N] + n_stack[N+1])

    # 逐层向上合成
    for j in range(N-1, -1, -1):
        n_prev = n_stack[j]      # 上一侧介质
        n_j = n_stack[j+1]       # 当前层
        r_j = (n_prev - n_j) / (n_prev + n_j)

        delta = 2*np.pi * n_j * (d_stack_um[j]*1e-6) / lam_m
        phase = np.exp(2j * delta)

        r_eff = (r_j + r_eff*phase) / (1 + r_j*r_eff*phase)

    return float(np.abs(r_eff)**2)

# =========================
# 4) 热学：净制冷功率 P_net
# =========================
h = 6.62607015e-34
c = 299792458.0
kB = 1.380649e-23

def blackbody_exitance_per_m(lam_m: np.ndarray, T: float) -> np.ndarray:
    # 频谱出射度 M_lambda = pi * B_lambda （W/m^3）
    return (2*np.pi*h*c**2)/(lam_m**5) / (np.exp(h*c/(lam_m*kB*T)) - 1)

def compute_pnet(Ts, Ta, lam_um, eps, eps_sky=0.8, hc=8.0, sun_W_m2_m=None):
    lam_m = lam_um * 1e-6
    M_Ts = blackbody_exitance_per_m(lam_m, Ts)
    M_Ta = blackbody_exitance_per_m(lam_m, Ta)

    P_rad = np.trapz(eps * M_Ts, lam_m)
    P_atm = np.trapz(eps * eps_sky * M_Ta, lam_m)
    P_sun = 0.0 if sun_W_m2_m is None else np.trapz(eps * sun_W_m2_m, lam_m)
    P_nonrad = hc * (Ta - Ts)

    return P_rad - P_atm - P_sun - P_nonrad

# =========================
# 5) 示例结构设置（你可改成你的最终层序）
# =========================
# 示例：Air / SiO2 / TiO2 / (PDMS或PSDM) / Ag(不透明背反射)
# 你如果没有 PDMS 数据，就把 POLYMER 改成你有的那份（比如 PS/PMMA/PC 等）
POLYMER = PDMS_NAME  # 若没有 PDMS 文件，会自动 fallback
if POLYMER not in mat_data:
    # 常见 fallback：若你实际文件叫 PSDM
    if "PSDM" in mat_data:
        POLYMER = "PSDM"
    else:
        # 再退一步：用 PS
        POLYMER = "PS" if "PS" in mat_data else list(mat_data.keys())[0]
        print(f"[WARN] PDMS/PSDM not found. Using {POLYMER} as polymer layer.")

STACK_LAYERS = ["SiO2", "TiO2", POLYMER]  # 三层介质
SUBSTRATE = "Ag" if "Ag" in mat_data else list(mat_data.keys())[0]

# 统一波长网格：用这些材料的“交集范围”，保证不出界
lam_min = 0.4
lam_max = 20.0
for m in STACK_LAYERS + [SUBSTRATE]:
    a, b = material_range(m)
    lam_min = max(lam_min, a)
    lam_max = min(lam_max, b)
lam_grid = np.linspace(lam_min, lam_max, 2500)

# 太阳光谱插值到 lam_grid（范围外自动 0）
sun_interp = None
if sun_df is not None:
    sun_um = sun_df["wl_nm"].values / 1000.0
    sun_W_m2_nm = sun_df["global_tilt_W_m2_nm"].values
    sun_W_m2_m = sun_W_m2_nm * 1e9  # /nm -> /m
    sun_interp = np.interp(lam_grid, sun_um, sun_W_m2_m, left=0.0, right=0.0)

# =========================
# 6) 计算 ε(λ) 与 ΔT
# =========================
def emissivity_for_design(d_um_vec):
    # 构建每个波长下的 n_stack: [air, layer1, layer2, ..., substrate]
    eps = np.zeros_like(lam_grid, dtype=float)

    for i, lam in enumerate(lam_grid):
        n0 = 1.0 + 0j
        n_layers = [interp_nk(layer, np.array([lam]))[0] for layer in STACK_LAYERS]
        ns = interp_nk(SUBSTRATE, np.array([lam]))[0]

        # n_stack: [n0, n1, n2, n3, ns]
        n_stack = [n0] + n_layers + [ns]
        R = multilayer_reflectance_normal(lam, n_stack, d_um_vec)

        # 不透明背反射（Ag等）：T≈0 -> ε≈1-R
        eps[i] = max(0.0, min(1.0, 1.0 - R))

    return eps

def solve_Ts_and_deltaT(d_um_vec, Ta=300.0, eps_sky=0.8, hc=8.0):
    eps = emissivity_for_design(d_um_vec)

    def f(T):
        return compute_pnet(T, Ta, lam_grid, eps, eps_sky=eps_sky, hc=hc, sun_W_m2_m=sun_interp)

    # 没有 scipy 就不求根，只返回 None
    if not _HAS_SCIPY:
        return None, None, eps

    # 求根区间：一般 Ts 在 200K~Ta 之间足够；若不夹根，再扩大
    a, b = 200.0, Ta
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        b2 = 380.0
        fb2 = f(b2)
        if fa * fb2 > 0:
            return None, None, eps
        Ts_star = brentq(f, a, b2, maxiter=200)
    else:
        Ts_star = brentq(f, a, b, maxiter=200)

    return Ts_star, (Ta - Ts_star), eps

# =========================
# 7) 作图：6.1 ~ 6.4
# =========================
def fig_6_1_material_nk():
    # 一张图：左轴 n，右轴 k（k 用 log），x 轴建议线性显示完整工作波段
    fig = plt.figure(figsize=(9, 5))
    ax1 = plt.gca()
    ax2 = ax1.twinx()

    # 为了不太乱：只画已成功加载的材料
    for m, df in mat_data.items():
        ax1.plot(df["lambda_um"], df["n"], label=f"{m} n")
        ax2.plot(df["lambda_um"], df["k"], linestyle="--", label=f"{m} k")

    ax1.set_xlim(lam_min, lam_max)
    ax2.set_yscale("log")

    ax1.set_xlabel("Wavelength λ (μm)")
    ax1.set_ylabel("n(λ)")
    ax2.set_ylabel("k(λ)  (log scale)")
    ax1.set_title("Fig 6.1 Optical constants of materials (solid: n, dashed: k)")

    ax1.grid(True, linestyle=":")
    # 图例太多会炸：只放左轴（n）图例
    ax1.legend(loc="upper left", fontsize=8, ncol=2)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "fig6_1_material_nk.png")
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("[OK]", out)

def fig_6_2_emissivity_example(d_um_vec):
    eps = emissivity_for_design(d_um_vec)

    fig = plt.figure(figsize=(9, 4.6))
    ax = plt.gca()
    ax.plot(lam_grid, eps)

    # 标出关键波段
    ax.axvspan(0.3, 2.5, alpha=0.15)
    ax.axvspan(8.0, 13.0, alpha=0.15)

    ax.set_xlim(lam_min, lam_max)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Wavelength λ (μm)")
    ax.set_ylabel("Emissivity ε(λ)")
    ax.set_title(f"Fig 6.2 Emissivity of stack: Air/{'/'.join(STACK_LAYERS)}/{SUBSTRATE}")

    ax.grid(True, linestyle=":")
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "fig6_2_emissivity_with_sun.png")
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("[OK]", out)

def fig_6_3_pnet_curve(d_um_vec, Ta=300.0, eps_sky=0.8, hc=8.0):
    eps = emissivity_for_design(d_um_vec)

    Ts_grid = np.linspace(200, 360, 250)
    Pvals = np.array([compute_pnet(T, Ta, lam_grid, eps, eps_sky=eps_sky, hc=hc, sun_W_m2_m=sun_interp) for T in Ts_grid])

    fig = plt.figure(figsize=(8.8, 4.8))
    ax = plt.gca()
    ax.plot(Ts_grid, Pvals)
    ax.axhline(0, linestyle="--")

    Ts_star, dT, _ = solve_Ts_and_deltaT(d_um_vec, Ta=Ta, eps_sky=eps_sky, hc=hc)
    if Ts_star is not None:
        ax.axvline(Ts_star, linestyle="--")
        ax.text(Ts_star, np.nanmax(Pvals)*0.6, f"Ts*={Ts_star:.1f}K\nΔT={dT:.1f}K")

    ax.set_xlabel("Surface temperature Ts (K)")
    ax.set_ylabel("Net cooling power P_net (W/m²)")
    title = "Fig 6.3 P_net(Ts) (with solar term)" if sun_interp is not None else "Fig 6.3 P_net(Ts) (no solar term)"
    ax.set_title(title)
    ax.grid(True, linestyle=":")

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "fig6_3_pnet_curve_with_sun.png")
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("[OK]", out)

def fig_6_4_convergence_random_search(
    n_iter=300,
    Ta=300.0,
    eps_sky=0.8,
    hc=8.0,
    bounds_um=None,
    seed=0
):
    """
    随机搜索：每次随机采样厚度，计算 ΔT（求根），记录当前最优 ΔT。
    """
    if not _HAS_SCIPY:
        print("[WARN] scipy not available; cannot compute Ts* via root finding. Skip fig 6.4.")
        return

    rng = np.random.default_rng(seed)

    # 默认厚度范围（你可按工艺改）
    # SiO2: 0.05~2 um, TiO2: 0.05~2 um, polymer: 1~500 um
    if bounds_um is None:
        bounds_um = [(0.05, 2.0), (0.05, 2.0), (1.0, 500.0)]

    best = -1e9
    best_hist = []
    best_design = None

    for it in range(n_iter):
        d = np.array([rng.uniform(lo, hi) for (lo, hi) in bounds_um], dtype=float)
        Ts_star, dT, _ = solve_Ts_and_deltaT(d, Ta=Ta, eps_sky=eps_sky, hc=hc)
        if dT is not None and dT > best:
            best = dT
            best_design = d.copy()
        best_hist.append(best if best > -1e8 else np.nan)

    fig = plt.figure(figsize=(8.6, 4.6))
    ax = plt.gca()
    ax.plot(np.arange(1, n_iter+1), best_hist)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best ΔT so far (K)")
    ax.set_title("Fig 6.4 Convergence (random search on thickness)")
    ax.grid(True, linestyle=":")

    if best_design is not None:
        ax.text(n_iter*0.55, np.nanmax(best_hist)*0.6, f"Best ΔT≈{best:.2f}K\nbest d(um)={best_design}")

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "fig6_4_convergence_with_sun.png")
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("[OK]", out)

    return best_design

# =========================
# 8) 主程序：生成四张图
# =========================
def main():
    # 6.1 材料 n/k
    fig_6_1_material_nk()

    # 给一个“合理的初始厚度”来画 6.2/6.3（你可换成你优化后的）
    d0 = np.array([0.5, 0.5, 100.0])  # [SiO2, TiO2, polymer] in um

    # 6.2 ε(λ)
    fig_6_2_emissivity_example(d0)

    # 6.3 P_net(Ts)
    fig_6_3_pnet_curve(d0, Ta=300.0, eps_sky=0.8, hc=8.0)

    # 6.4 收敛（随机搜索）+ 返回最佳厚度，再额外用最佳厚度更新 6.2/6.3（可选）
    best_d = fig_6_4_convergence_random_search(n_iter=300, Ta=300.0, eps_sky=0.8, hc=8.0, seed=1)

    if best_d is not None:
        # 让 6.2/6.3 用“随机搜索找到的最好厚度”再画一遍（仍然覆盖为同名文件）
        fig_6_2_emissivity_example(best_d)
        fig_6_3_pnet_curve(best_d, Ta=300.0, eps_sky=0.8, hc=8.0)

    print("\nAll done. Figures saved in:", OUT_DIR)

if __name__ == "__main__":
    main()
