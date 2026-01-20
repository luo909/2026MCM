# ------------------------------------------------------------
# 目的：
#  - 自动生成“最多4层(不含空气/不含金属背板)”的候选多层结构
#  - 仅约束：每个结构至少包含1层 PSDM（位置不限）
#  - 对每个候选结构做随机厚度搜索（快速近似优化），计算：
#      * ε(λ) 光谱
#      * A_solar = 平均吸收(0.3–2.5 μm)  (不透明背板下 A≈ε≈1-R)
#      * E_irwin = 平均发射(8–13 μm)
#      * ΔT（通过 P_net(Ts)=0 求 Ts*，ΔT=Ta-Ts*；含太阳谱则计入 P_sun）
#  - 按评分排序并输出：
#      * CSV：top_stacks_screen.csv
#      * Top-K 的 ε(λ) 图：rank_01_eps.png ...
#
# 你需要：
#  - 材料数据 xlsx 放在 DATA_DIR 下，文件名最好是 “Ag.xlsx, SiO2.xlsx, ... PSDM.xlsx ...”
#  - 每个 xlsx 至少包含三列：lambda(μm), n, k（列名可为 lambda/tabulated/wavelength, n, k）
#  - 可选：太阳光谱 astmg173.xls 或 astmg173.xlsx 放在 DATA_DIR 下（有则用，没有则 P_sun=0）
#
# 注意：
#  - 本脚本使用“正入射 + 不透明金属背板(Ag)”近似：ε(λ)≈1-R(λ)
#  - 若你后续要更严谨，可加角度/偏振半球平均；框架不变。
# ------------------------------------------------------------

import os
import glob
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 忽略警告信息
import warnings
warnings.filterwarnings('ignore')

# 求根(平衡温度)用 scipy；没有 scipy 也能跑，但不会算 ΔT
try:
    from scipy.optimize import brentq
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

# 进度条函数
def progress_bar(current, total, bar_length=50):
    percent = current / total
    arrow = '=' * int(round(percent * bar_length))
    spaces = ' ' * (bar_length - len(arrow))
    print(f'\rProcessing: [{arrow}{spaces}] {int(percent * 100)}% ({current}/{total})', end='')
    if current == total:
        print()


# ============================================================
# 0) 用户设置
# ============================================================
DATA_DIR = "B/q3_code/材料反射折射数据"       # 你的材料xlsx目录
OUT_DIR = "q4_stack_screen"        # 输出目录
os.makedirs(OUT_DIR, exist_ok=True)

# 你的材料清单（用于加载；如果目录里还有 PSDM.xlsx，请确保能加载到）
ml = ['Ag','PC','PET','PS','SiO2','Al2O3','PEI','PMMA','TiO2','PSDM']  # 建议把 PSDM 加进来

# 强制：至少一层 PSDM
PSDM_NAME = "PSDM"

# 最多层数（不含空气/不含金属背板）
MAX_LAYERS = 3

# 随机搜索次数（每个stack）
N_ITER_PER_STACK = 50

# 输出Top-K个stack的 ε(λ) 图
TOPK_PLOTS = 10

# 环境参数（可按你的论文设定）
Ta = 288.15
eps_sky = 0.8
hc = 8.0

# 太阳谱（可选）
SUN_FILE_CANDIDATES = [
    os.path.join(DATA_DIR, "astmg173.xls"),
    os.path.join(DATA_DIR, "astmg173.xlsx"),
]


# ============================================================
# 1) 读取材料 (lambda, n, k)
# ============================================================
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

    n_col = _guess_col(df.columns, ["n", "n(λ)", "n(lambda)"])
    k_col = _guess_col(df.columns, ["k", "k(λ)", "k(lambda)"])

    if n_col is None or k_col is None:
        # 兜底：尝试找 exactly 'n'/'k'
        for c in df.columns:
            if n_col is None and str(c).strip().lower() == "n":
                n_col = c
            if k_col is None and str(c).strip().lower() == "k":
                k_col = c

    if n_col is None or k_col is None:
        raise ValueError(f"Cannot find n/k columns in {path}, columns={list(df.columns)}")

    out = df[[lam_col, n_col, k_col]].dropna().copy()
    out.columns = ["lambda_um", "n", "k"]
    out["lambda_um"] = pd.to_numeric(out["lambda_um"], errors="coerce")
    out["n"] = pd.to_numeric(out["n"], errors="coerce")
    out["k"] = pd.to_numeric(out["k"], errors="coerce")
    out = out.dropna()
    out = out.sort_values("lambda_um").drop_duplicates("lambda_um").reset_index(drop=True)
    return out

def find_material_file(material: str) -> str:
    direct = os.path.join(DATA_DIR, f"{material}.xlsx")
    if os.path.exists(direct):
        return direct
    # 兜底：模糊匹配
    hits = glob.glob(os.path.join(DATA_DIR, f"*{material}*.xlsx"))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"Cannot find xlsx for material={material} in {DATA_DIR}")

mat_data = {}
for m in ml:
    try:
        f = find_material_file(m)
        mat_data[m] = load_material_xlsx(f)
    except Exception as e:
        print(f"[WARN] Load {m} failed: {e}")

if PSDM_NAME not in mat_data:
    raise RuntimeError(f"PSDM data not found. Please ensure {PSDM_NAME}.xlsx exists and is loadable.")

if "Ag" not in mat_data:
    raise RuntimeError("Ag data not found (needed as opaque back reflector substrate). Please provide Ag.xlsx.")

def material_range(material: str):
    df = mat_data[material]
    return float(df["lambda_um"].min()), float(df["lambda_um"].max())

def interp_nk(material: str, lam_um_grid: np.ndarray) -> np.ndarray:
    df = mat_data[material]
    n = np.interp(lam_um_grid, df["lambda_um"].values, df["n"].values)
    k = np.interp(lam_um_grid, df["lambda_um"].values, df["k"].values)
    return n + 1j * k


# ============================================================
# 2) 太阳光谱（可选）ASTM G173：只需覆盖0.3–2.5μm，其他当0
# ============================================================
def load_astmg173_global_tilt(path: str) -> pd.DataFrame:
    xl = pd.ExcelFile(path)
    sheet = "SMARTS2" if "SMARTS2" in xl.sheet_names else xl.sheet_names[0]
    df = pd.read_excel(path, sheet_name=sheet)

    # 跳过说明行：找到第一行数值
    df2 = df.copy()
    for c in df2.columns:
        df2[c] = pd.to_numeric(df2[c], errors="coerce")
    start_idx = df2.dropna(how="all").index.min()
    df = df.iloc[start_idx:].copy()

    # 常见列序：wl(nm), Etr, Global tilt, Direct
    wl_col = df.columns[0]
    gt_col = df.columns[2] if len(df.columns) >= 3 else df.columns[-1]

    out = df[[wl_col, gt_col]].copy()
    out.columns = ["wl_nm", "global_tilt_W_m2_nm"]
    out["wl_nm"] = pd.to_numeric(out["wl_nm"], errors="coerce")
    out["global_tilt_W_m2_nm"] = pd.to_numeric(out["global_tilt_W_m2_nm"], errors="coerce")
    out = out.dropna().sort_values("wl_nm")
    return out

sun_df = None
for p in SUN_FILE_CANDIDATES:
    if os.path.exists(p):
        try:
            sun_df = load_astmg173_global_tilt(p)
            print(f"[INFO] Solar spectrum loaded: {p}, rows={len(sun_df)}")
        except Exception as e:
            print(f"[WARN] Solar load failed: {e}")
        break

# ============================================================
# 3) 光学：正入射多层反射率（递推）
# ============================================================
def multilayer_reflectance_normal(lam_um: float, n_stack: list, d_stack_um: list) -> float:
    """
    n_stack: [n0, n1, ..., nN, ns] 复数（单个波长点）
    d_stack_um: [d1,...,dN] (um)
    """
    lam_m = lam_um * 1e-6
    N = len(d_stack_um)

    # 从最后界面开始
    r_eff = (n_stack[N] - n_stack[N+1]) / (n_stack[N] + n_stack[N+1])
    for j in range(N - 1, -1, -1):
        n_prev = n_stack[j]
        n_j = n_stack[j + 1]
        r_j = (n_prev - n_j) / (n_prev + n_j)
        delta = 2 * np.pi * n_j * (d_stack_um[j] * 1e-6) / lam_m
        phase = np.exp(2j * delta)
        r_eff = (r_j + r_eff * phase) / (1 + r_j * r_eff * phase)

    return float(np.abs(r_eff) ** 2)


# ============================================================
# 4) 热学：P_net 与平衡温度
# ============================================================
h = 6.62607015e-34
c = 299792458.0
kB = 1.380649e-23

def blackbody_exitance_per_m(lam_m: np.ndarray, T: float) -> np.ndarray:
    # spectral exitance (W/m^3) = pi*B_lambda
    return (2 * np.pi * h * c**2) / (lam_m**5) / (np.exp(h * c / (lam_m * kB * T)) - 1)

def compute_pnet(Ts, Ta, lam_um, eps, eps_sky=0.8, hc=8.0, sun_W_m2_m=None):
    lam_m = lam_um * 1e-6
    M_Ts = blackbody_exitance_per_m(lam_m, Ts)
    M_Ta = blackbody_exitance_per_m(lam_m, Ta)

    P_rad = np.trapz(eps * M_Ts, lam_m)
    P_atm = np.trapz(eps * eps_sky * M_Ta, lam_m)
    P_sun = 0.0 if sun_W_m2_m is None else np.trapz(eps * sun_W_m2_m, lam_m)
    P_nonrad = hc * (Ta - Ts)

    return P_rad - P_atm - P_sun - P_nonrad

def solve_Ts_star(eps, lam_grid, Ta=300.0, eps_sky=0.8, hc=8.0, sun_interp=None):
    if not _HAS_SCIPY:
        return None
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


# ============================================================
# 5) 生成候选层序（<=4层，至少1层PSDM）
# ============================================================
# 这里“层”指：金属背板之上的材料层（不含空气、也不含金属Ag）
# 你给的材料里，非金属候选：
NON_METAL = [m for m in mat_data.keys() if m != "Ag"]

# 允许出现的层材料：你可以按论文逻辑缩小（比如只允许介质+PSDM）
# 这里给一个“合理默认”：介质 + 聚合物 + PSDM（都允许），但必须至少1层 PSDM
DIELECTRICS = [m for m in ["SiO2", "Al2O3", "TiO2"] if m in mat_data]
POLYMERS = [m for m in ["PC", "PET", "PS", "PEI", "PMMA"] if m in mat_data]
ALLOWED = list(dict.fromkeys(DIELECTRICS + POLYMERS + [PSDM_NAME]))  # 去重且保序

def generate_candidate_stacks(max_layers=4):
    """
    生成所有长度 1..max_layers 的层序组合（有序），
    约束：至少包含 1 次 PSDM。
    为了避免组合爆炸，这里默认不允许同一种材料重复出现两次（你也可放开）。
    """
    stacks = []
    for L in range(1, max_layers + 1):
        # 不重复：排列
        for layers in itertools.permutations(ALLOWED, L):
            if PSDM_NAME not in layers:
                continue
            stacks.append(list(layers))
    return stacks

CAND_STACKS = generate_candidate_stacks(MAX_LAYERS)
print(f"[INFO] Candidate stacks generated (<= {MAX_LAYERS} layers, PSDM>=1): {len(CAND_STACKS)}")


# ============================================================
# 6) 计算 ε(λ)、指标、并随机搜索厚度
# ============================================================
def common_lambda_grid(layers, substrate="Ag", lam_pts=2200):
    lam_min, lam_max = 0.4, 20.0
    for m in layers + [substrate]:
        a, b = material_range(m)
        lam_min = max(lam_min, a)
        lam_max = min(lam_max, b)
    lam = np.linspace(lam_min, lam_max, lam_pts)
    return lam

def compute_eps_for_stack(layers, d_um_vec, lam_grid, substrate="Ag"):
    eps = np.zeros_like(lam_grid, dtype=float)
    for i, lam in enumerate(lam_grid):
        n0 = 1.0 + 0j
        n_layers = [interp_nk(layer, np.array([lam]))[0] for layer in layers]
        ns = interp_nk(substrate, np.array([lam]))[0]
        n_stack = [n0] + n_layers + [ns]
        R = multilayer_reflectance_normal(lam, n_stack, d_um_vec)
        eps[i] = max(0.0, min(1.0, 1.0 - R))  # 不透明背板近似
    return eps

def band_avg(lam, y, a, b, sun_weights=None):
    mask = (lam >= a) & (lam <= b)
    if mask.sum() < 2:
        return np.nan
    
    if sun_weights is not None:
        # 太阳谱加权平均
        sun_masked = sun_weights[mask]
        if np.sum(sun_masked) > 0:
            return float(np.trapz(y[mask] * sun_masked, lam[mask]) / np.trapz(sun_masked, lam[mask]))
    
    # 用波长平均（不是普朗克加权；筛选用足够了）
    return float(np.trapz(y[mask], lam[mask]) / (b - a))

def thickness_bounds_for_layer(material: str):
    """
    厚度范围（um）：按类型给一个合理默认
    - 介质：0.05–2 um
    - PSDM：20–500 um（你研究主体）
    - 其他聚合物：10–500 um（若出现）
    """
    if material in DIELECTRICS:
        return (0.05, 20.0)
    if material == PSDM_NAME:
        return (20, 200.0)
    return (10.0, 500.0)

def random_search_stack(layers, n_iter=140, seed=0, substrate="Ag",
                        Ta=300.0, eps_sky=0.8, hc=8.0):
    rng = np.random.default_rng(seed)
    lam_grid = common_lambda_grid(layers, substrate=substrate, lam_pts=2200)

    # 太阳谱插值到 lam_grid
    sun_interp = None
    if sun_df is not None:
        sun_um = sun_df["wl_nm"].values / 1000.0
        sun_W_m2_m = sun_df["global_tilt_W_m2_nm"].values * 1e9
        sun_interp = np.interp(lam_grid, sun_um, sun_W_m2_m, left=0.0, right=0.0)

    bounds = [thickness_bounds_for_layer(m) for m in layers]

    best_dT = -1e9
    best_d = None
    best_eps = None
    best_Ts = None

    for it in range(n_iter):
        d = np.array([rng.uniform(lo, hi) for (lo, hi) in bounds], dtype=float)
        eps = compute_eps_for_stack(layers, d, lam_grid, substrate=substrate)

        Ts_star = solve_Ts_star(eps, lam_grid, Ta=Ta, eps_sky=eps_sky, hc=hc, sun_interp=sun_interp)
        if Ts_star is None:
            continue

        dT = Ta - Ts_star
        if dT > best_dT:
            best_dT = dT
            best_d = d.copy()
            best_eps = eps.copy()
            best_Ts = Ts_star

    # 指标：太阳吸收(0.3-2.5)；IR窗口发射(8-13)
    A_solar = band_avg(lam_grid, best_eps, 0.3, 2.5, sun_weights=sun_interp) if best_eps is not None else np.nan
    E_irwin = band_avg(lam_grid, best_eps, 8.0, 13.0) if best_eps is not None else np.nan

    return {
        "layers": layers,
        "substrate": substrate,
        "lam_grid": lam_grid,
        "eps_best": best_eps,
        "best_d_um": best_d,
        "best_Ts_K": best_Ts,
        "best_deltaT_K": best_dT if best_dT > -1e8 else np.nan,
        "A_solar_0p3_2p5": A_solar,
        "E_ir_8_13": E_irwin,
    }

def score_candidate(r):
    """
    评分：用于筛选排序（你可按论文目标调整）
    想要：E_ir 高、A_solar 低、ΔT 大
    """
    if np.isnan(r["best_deltaT_K"]) or r["eps_best"] is None:
        return -1e9
    E = r["E_ir_8_13"]
    A = r["A_solar_0p3_2p5"]
    dT = r["best_deltaT_K"]
    # 经验权重（可改）：IR窗口更重要；太阳吸收惩罚；ΔT加分
    return 2.0 * E - 1.5 * A + 0.05 * dT


# ============================================================
# 7) 跑筛选 + 输出CSV
# ============================================================
results = []
total_stacks = len(CAND_STACKS)
for idx, layers in enumerate(CAND_STACKS):
    progress_bar(idx + 1, total_stacks)
    r = random_search_stack(
        layers,
        n_iter=N_ITER_PER_STACK,
        seed=idx,
        substrate="Ag",
        Ta=Ta,
        eps_sky=eps_sky,
        hc=hc
    )
    r["score"] = score_candidate(r)
    results.append(r)

results = sorted(results, key=lambda x: x["score"], reverse=True)

# 输出 top 表格
rows = []
topN = min(30, len(results))
for r in results[:topN]:
    rows.append({
        "stack": "Air/" + "/".join(r["layers"]) + "/Ag",
        "best_d_um": "" if r["best_d_um"] is None else ",".join([f"{x:.3g}" for x in r["best_d_um"]]),
        "E_ir_8_13": r["E_ir_8_13"],
        "A_solar_0p3_2p5": r["A_solar_0p3_2p5"],
        "best_deltaT_K": r["best_deltaT_K"],
        "score": r["score"],
    })

df_top = pd.DataFrame(rows)
csv_path = os.path.join(OUT_DIR, "top_stacks_screen.csv")
df_top.to_csv(csv_path, index=False, encoding="utf-8-sig")
print("[OK] Saved:", csv_path)
print(df_top.head(10))


# ============================================================
# 8) 画 ε(λ) 图：
#    - 单独输出 Top-K（每个结构一张）
#    - 叠加输出 Top3、Top6（各一张）
#    - 拼图输出 Top10（2×5 一张）
# ============================================================

def plot_eps_one(r, rank_id):
    lam = r["lam_grid"]
    eps = r["eps_best"]
    if eps is None:
        return None

    fig = plt.figure(figsize=(9, 4.8))
    ax = plt.gca()
    ax.plot(lam, eps)

    # 关键波段
    ax.axvspan(0.3, 2.5, alpha=0.12)
    ax.axvspan(8.0, 13.0, alpha=0.12)

    ax.set_xlim(float(lam.min()), float(lam.max()))
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Wavelength λ (μm)")
    ax.set_ylabel("Emissivity ε(λ)")

    title = f"Rank {rank_id}: Air/" + "/".join(r["layers"]) + "/Ag"
    subtitle = f"E(8-13)={r['E_ir_8_13']:.3f}, A(0.3-2.5)={r['A_solar_0p3_2p5']:.3f}, ΔT={r['best_deltaT_K']:.2f}K"
    ax.set_title(title + "\n" + subtitle)

    ax.grid(True, linestyle=":")
    fig.tight_layout()

    out = os.path.join(OUT_DIR, f"rank_{rank_id:02d}_eps.png")
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("[OK]", out)
    return out


def _common_xlim_for_top(results_subset):
    # 统一x轴范围：取交集，保证叠加图/拼图可比
    lam_min = max([float(r["lam_grid"].min()) for r in results_subset if r["eps_best"] is not None])
    lam_max = min([float(r["lam_grid"].max()) for r in results_subset if r["eps_best"] is not None])
    return lam_min, lam_max


def plot_eps_overlay(results_subset, title, filename):
    """
    叠加图：在同一张图上画多条 ε(λ)
    """
    valid = [r for r in results_subset if r["eps_best"] is not None]
    if len(valid) == 0:
        return None

    lam_min, lam_max = _common_xlim_for_top(valid)

    fig = plt.figure(figsize=(9.5, 5.2))
    ax = plt.gca()

    for i, r in enumerate(valid, start=1):
        lam = r["lam_grid"]
        eps = r["eps_best"]
        # 统一到交集范围
        mask = (lam >= lam_min) & (lam <= lam_max)
        ax.plot(lam[mask], eps[mask], label=f"Rank {i}")

    ax.axvspan(0.3, 2.5, alpha=0.10)
    ax.axvspan(8.0, 13.0, alpha=0.10)

    ax.set_xlim(lam_min, lam_max)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Wavelength λ (μm)")
    ax.set_ylabel("Emissivity ε(λ)")
    ax.set_title(title)

    ax.grid(True, linestyle=":")
    ax.legend(loc="best", fontsize=9, frameon=True)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, filename)
    fig.savefig(out, dpi=240)
    plt.close(fig)
    print("[OK]", out)
    return out


def plot_eps_top10_grid(results_top10, filename="top10_eps_grid_2x5.png"):
    """
    拼图：2×5 子图，每个子图一个 Rank 的 ε(λ)
    """
    valid = [r for r in results_top10 if r["eps_best"] is not None]
    if len(valid) < 10:
        print("[WARN] Top10 grid requires 10 valid results with eps_best.")
        return None

    # 统一x轴范围（交集）
    lam_min, lam_max = _common_xlim_for_top(valid[:10])

    fig, axes = plt.subplots(2, 5, figsize=(18, 6.5), sharex=True, sharey=True)
    axes = axes.flatten()

    for idx in range(10):
        r = valid[idx]
        ax = axes[idx]
        lam = r["lam_grid"]
        eps = r["eps_best"]
        mask = (lam >= lam_min) & (lam <= lam_max)

        ax.plot(lam[mask], eps[mask])
        ax.axvspan(0.3, 2.5, alpha=0.10)
        ax.axvspan(8.0, 13.0, alpha=0.10)

        ax.set_title(
            f"Rank {idx+1}\nE={r['E_ir_8_13']:.3f}, A={r['A_solar_0p3_2p5']:.3f}, ΔT={r['best_deltaT_K']:.2f}",
            fontsize=9
        )
        ax.grid(True, linestyle=":")

    # 统一坐标
    for ax in axes:
        ax.set_xlim(lam_min, lam_max)
        ax.set_ylim(0, 1.02)

    # 全局坐标标签
    fig.text(0.5, 0.04, "Wavelength λ (μm)", ha="center", fontsize=12)
    fig.text(0.04, 0.5, "Emissivity ε(λ)", va="center", rotation="vertical", fontsize=12)
    fig.suptitle("Top10 candidate stacks: emissivity spectra ε(λ) (2×5 grid)", fontsize=14, y=0.98)

    fig.tight_layout(rect=[0.05, 0.06, 1, 0.94])
    out = os.path.join(OUT_DIR, filename)
    fig.savefig(out, dpi=240)
    plt.close(fig)
    print("[OK]", out)
    return out


# -------------------------
# 执行输出
# -------------------------
K = min(TOPK_PLOTS, len(results))

# (1) 每个 Top-K 单独输出
for i in range(K):
    plot_eps_one(results[i], i + 1)

# (2) Top3 叠加图
top3 = results[:min(3, len(results))]
plot_eps_overlay(
    top3,
    title="Overlay of emissivity spectra: Top3 candidate stacks",
    filename="top3_eps_overlay.png"
)

# (3) Top6 叠加图
top6 = results[:min(6, len(results))]
plot_eps_overlay(
    top6,
    title="Overlay of emissivity spectra: Top6 candidate stacks",
    filename="top6_eps_overlay.png"
)

# (4) Top10 2×5 拼图
top10 = results[:min(10, len(results))]
plot_eps_top10_grid(top10, filename="top10_eps_grid_2x5.png")

print("\nDone. Outputs in:", OUT_DIR)
if not _HAS_SCIPY:
    print("[NOTE] scipy not found; ΔT/Ts* were not computed. Install scipy to enable equilibrium temperature solving.")
