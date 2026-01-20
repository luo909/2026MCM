import os
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from scipy.optimize import brentq
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

# ============================================================
# 0) 你的材料库（按你给的 ml）
# ============================================================
ml = ['Ag','PC','PET','PS','SiO2','Al2O3','PEI','PMMA','TiO2']
DATA_DIR = "材料反射折射数据"   # 改成你的路径
OUT_DIR = "q4_stack_screen"
os.makedirs(OUT_DIR, exist_ok=True)

# 可选太阳光谱：若没有就仍然能跑（P_sun=0）
SUN_FILE = None
for cand in [os.path.join(DATA_DIR,"astmg173.xlsx"), os.path.join(DATA_DIR,"astmg173.xls")]:
    if os.path.exists(cand):
        SUN_FILE = cand
        print('not found')
        break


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
    lam_col = _guess_col(df.columns, ["lambda","wavelength","lam","tabulated","λ"])
    if lam_col is None:
        lam_col = df.columns[0]
    n_col = _guess_col(df.columns, ["n","n(λ)"])
    k_col = _guess_col(df.columns, ["k","k(λ)"])
    if n_col is None or k_col is None:
        raise ValueError(f"Cannot find n/k columns in {path}, columns={list(df.columns)}")
    out = df[[lam_col,n_col,k_col]].dropna().copy()
    out.columns = ["lambda_um","n","k"]
    out["lambda_um"] = pd.to_numeric(out["lambda_um"], errors="coerce")
    out["n"] = pd.to_numeric(out["n"], errors="coerce")
    out["k"] = pd.to_numeric(out["k"], errors="coerce")
    out = out.dropna().sort_values("lambda_um").drop_duplicates("lambda_um").reset_index(drop=True)
    return out

def find_file(name):
    p = os.path.join(DATA_DIR, f"{name}.xlsx")
    if os.path.exists(p):
        return p
    # 兜底：模糊匹配
    hits = [x for x in os.listdir(DATA_DIR) if x.lower().endswith(".xlsx") and name.lower() in x.lower()]
    if hits:
        return os.path.join(DATA_DIR, hits[0])
    raise FileNotFoundError(f"Missing {name}.xlsx in {DATA_DIR}")

mat_data = {}
for m in ml:
    try:
        mat_data[m] = load_material_xlsx(find_file(m))
    except Exception as e:
        print("[WARN]", m, e)

if len(mat_data) == 0:
    raise RuntimeError("No materials loaded. Check DATA_DIR.")

def material_range(material):
    df = mat_data[material]
    return float(df["lambda_um"].min()), float(df["lambda_um"].max())

def interp_nk(material, lam_um_grid):
    df = mat_data[material]
    n = np.interp(lam_um_grid, df["lambda_um"].values, df["n"].values)
    k = np.interp(lam_um_grid, df["lambda_um"].values, df["k"].values)
    return n + 1j*k


# ============================================================
# 2) 太阳光谱（可选）：只需覆盖 0.3–2.5 μm，超出范围设为 0
# ============================================================
def load_astmg173_global_tilt(path: str) -> pd.DataFrame:
    xl = pd.ExcelFile(path)
    sheet = "SMARTS2" if "SMARTS2" in xl.sheet_names else xl.sheet_names[0]
    df = pd.read_excel(path, sheet_name=sheet)

    # 处理表头杂项：找到第一行数值
    df2 = df.copy()
    for c in df2.columns:
        df2[c] = pd.to_numeric(df2[c], errors="coerce")
    start_idx = df2.dropna(how="all").index.min()
    df = df.iloc[start_idx:].copy()

    # 猜列：第1列 wavelength(nm)，第3列 Global tilt（常见）
    wl_col = df.columns[0]
    gt_col = df.columns[2] if len(df.columns) >= 3 else df.columns[-1]

    out = df[[wl_col, gt_col]].copy()
    out.columns = ["wl_nm", "global_tilt_W_m2_nm"]
    out["wl_nm"] = pd.to_numeric(out["wl_nm"], errors="coerce")
    out["global_tilt_W_m2_nm"] = pd.to_numeric(out["global_tilt_W_m2_nm"], errors="coerce")
    out = out.dropna().sort_values("wl_nm")
    return out

sun_interp = None  # 后面按 lam_grid 插值
sun_df = None
if SUN_FILE is not None:
    try:
        sun_df = load_astmg173_global_tilt(SUN_FILE)
        print("[INFO] Loaded solar:", SUN_FILE, "rows=", len(sun_df))
    except Exception as e:
        print("[WARN] Solar load failed:", e)
        sun_df = None


# ============================================================
# 3) 光学：多层正入射反射率（递推）
# ============================================================
def multilayer_reflectance_normal(lam_um, n_stack, d_stack_um):
    lam_m = lam_um * 1e-6
    N = len(d_stack_um)

    r_eff = (n_stack[N] - n_stack[N+1]) / (n_stack[N] + n_stack[N+1])
    for j in range(N-1, -1, -1):
        n_prev = n_stack[j]
        n_j = n_stack[j+1]
        r_j = (n_prev - n_j) / (n_prev + n_j)
        delta = 2*np.pi * n_j * (d_stack_um[j]*1e-6) / lam_m
        phase = np.exp(2j*delta)
        r_eff = (r_j + r_eff*phase) / (1 + r_j*r_eff*phase)

    return float(np.abs(r_eff)**2)


# ============================================================
# 4) 热学：P_net 与求 Ts*
# ============================================================
h = 6.62607015e-34
c = 299792458.0
kB = 1.380649e-23

def blackbody_exitance_per_m(lam_m, T):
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

def solve_Ts_star(eps, lam_grid, Ta=300.0, eps_sky=0.8, hc=8.0, sun_interp=None):
    if not _HAS_SCIPY:
        return None
    f = lambda T: compute_pnet(T, Ta, lam_grid, eps, eps_sky=eps_sky, hc=hc, sun_W_m2_m=sun_interp)
    a, b = 200.0, Ta
    fa, fb = f(a), f(b)
    if fa*fb > 0:
        b2 = 380.0
        fb2 = f(b2)
        if fa*fb2 > 0:
            return None
        return brentq(f, a, b2, maxiter=200)
    return brentq(f, a, b, maxiter=200)


# ============================================================
# 5) 生成候选组合（更“合理”的组合规则）
# ============================================================
# 介质候选（透明/绝缘类）
DIELECTRICS = [x for x in ["SiO2","Al2O3","TiO2"] if x in mat_data]

# 聚合物候选（可当功能层/中红外发射层/支撑层）
POLYMERS = [x for x in ["PEI","PMMA","PC","PET","PS"] if x in mat_data]

# 金属背反射：优先 Ag（你数据里有）
METALS = [x for x in ["Ag"] if x in mat_data]

def generate_reasonable_stacks(max_layers=4):
    """
    经验上合理的辐射制冷 stack：
    - 顶部：低损耗介质（SiO2/Al2O3）可作保护/减反
    - 中间：高折射率（TiO2）做干涉调控
    - 下方：聚合物（PMMA/PEI/PS/PC/PET）提供中红外发射/厚层
    - 背面：金属（Ag）不透明反射
    我们生成 2~4 层介质的组合（不含金属），再加金属背板。
    """
    stacks = []

    # 2层： 介质 + 聚合物
    for d in DIELECTRICS:
        for p in POLYMERS:
            stacks.append([d, p])

    # 3层： 低折射(或任意介质) + 高折射(TiO2) + 聚合物
    if "TiO2" in DIELECTRICS:
        for d in [x for x in DIELECTRICS if x != "TiO2"]:
            for p in POLYMERS:
                stacks.append([d, "TiO2", p])
        # 也允许 SiO2/Al2O3/TiO2 再加 polymer（你之前那种）
        for p in POLYMERS:
            stacks.append(["SiO2" if "SiO2" in DIELECTRICS else DIELECTRICS[0], "TiO2", p])

    # 4层： 低折射 + 高折射 + 低折射 + 聚合物（更强的干涉设计）
    if len(DIELECTRICS) >= 2 and "TiO2" in DIELECTRICS:
        lows = [x for x in DIELECTRICS if x != "TiO2"]
        for d1 in lows:
            for d2 in lows:
                for p in POLYMERS:
                    stacks.append([d1, "TiO2", d2, p])

    # 去重
    uniq = []
    seen = set()
    for s in stacks:
        t = tuple(s)
        if t not in seen:
            seen.add(t)
            uniq.append(s)

    return uniq

CAND_STACKS = generate_reasonable_stacks(max_layers=4)
print("[INFO] Candidate stacks:", len(CAND_STACKS), "examples:", CAND_STACKS[:5])


# ============================================================
# 6) 对每个组合：随机厚度搜索 + 计算指标 + 排序
# ============================================================
def common_lambda_grid(layers, substrate, lam_pts=2000):
    lam_min, lam_max = 0.4, 20.0
    for m in layers + [substrate]:
        a, b = material_range(m)
        lam_min = max(lam_min, a)
        lam_max = min(lam_max, b)
    lam = np.linspace(lam_min, lam_max, lam_pts)
    return lam

def compute_eps_for_stack(layers, substrate, d_um_vec, lam_grid):
    eps = np.zeros_like(lam_grid, dtype=float)
    for i, lam in enumerate(lam_grid):
        n0 = 1.0 + 0j
        n_layers = [interp_nk(layer, np.array([lam]))[0] for layer in layers]
        ns = interp_nk(substrate, np.array([lam]))[0]
        n_stack = [n0] + n_layers + [ns]
        R = multilayer_reflectance_normal(lam, n_stack, d_um_vec)
        eps[i] = max(0.0, min(1.0, 1.0 - R))  # 不透明金属背板近似
    return eps

def band_avg(lam, y, a, b):
    mask = (lam >= a) & (lam <= b)
    if mask.sum() < 2:
        return np.nan
    return float(np.trapz(y[mask], lam[mask]) / (b - a))

def random_search_one_stack(layers, substrate="Ag", n_iter=120, seed=0,
                           Ta=300.0, eps_sky=0.8, hc=8.0):
    rng = np.random.default_rng(seed)
    lam_grid = common_lambda_grid(layers, substrate, lam_pts=2200)

    # 太阳谱插值到该 lam_grid（范围外 0）
    _sun = None
    if sun_df is not None:
        sun_um = sun_df["wl_nm"].values / 1000.0
        sun_W_m2_m = sun_df["global_tilt_W_m2_nm"].values * 1e9
        _sun = np.interp(lam_grid, sun_um, sun_W_m2_m, left=0.0, right=0.0)

    # 厚度范围策略（可按材料类别更细化）
    # - 介质层（SiO2/Al2O3/TiO2）：0.05~2 μm
    # - 聚合物层：10~500 μm（辐射制冷里常用较厚以增强IR吸收/发射）
    bounds = []
    for m in layers:
        if m in DIELECTRICS:
            bounds.append((0.05, 2.0))
        else:
            bounds.append((10.0, 500.0))

    best = -1e9
    best_d = None
    best_eps = None
    best_Ts = None

    for it in range(n_iter):
        d = np.array([rng.uniform(lo, hi) for (lo, hi) in bounds], dtype=float)
        eps = compute_eps_for_stack(layers, substrate, d, lam_grid)

        Ts_star = solve_Ts_star(eps, lam_grid, Ta=Ta, eps_sky=eps_sky, hc=hc, sun_interp=_sun)
        if Ts_star is None:
            continue
        dT = Ta - Ts_star
        if dT > best:
            best = dT
            best_d = d.copy()
            best_eps = eps.copy()
            best_Ts = Ts_star

    # 指标：太阳平均吸收(0.3-2.5)；IR窗口平均发射(8-13)；以及 ΔT
    A_solar = band_avg(lam_grid, best_eps, 0.3, 2.5)   # 这里用 eps≈A（不透明背板下 A=1-R）
    E_irwin = band_avg(lam_grid, best_eps, 8.0, 13.0)

    return {
        "layers": layers,
        "substrate": substrate,
        "best_d_um": best_d,
        "best_deltaT_K": best if best > -1e8 else np.nan,
        "best_Ts_K": best_Ts,
        "A_solar_0p3_2p5": A_solar,
        "E_ir_8_13": E_irwin,
        "lam_grid": lam_grid,
        "eps_best": best_eps,
    }

def score_candidate(r):
    """
    一个简单但很实用的筛选打分：
    - 想要：IR窗口发射高（E_ir 越大越好）
    - 想要：太阳吸收低（A_solar 越小越好）
    - 想要：ΔT 大
    你可以按论文逻辑调整权重。
    """
    if np.isnan(r["best_deltaT_K"]):
        return -1e9
    E = r["E_ir_8_13"]
    A = r["A_solar_0p3_2p5"]
    dT = r["best_deltaT_K"]
    # 经验权重：E(8-13)最关键；太阳吸收惩罚；ΔT直接加分
    return 2.0*E - 1.5*A + 0.05*dT

# 运行筛选
results = []
for idx, layers in enumerate(CAND_STACKS):
    if len(METALS) == 0:
        continue
    substrate = METALS[0]
    # 输出组合名称
    stack_name = "Air/" + "/".join(layers) + "/" + substrate
    print(f"----------{stack_name}--------")
    r = random_search_one_stack(layers, substrate=substrate, n_iter=140, seed=idx)
    r["score"] = score_candidate(r)
    results.append(r)

# 排序
results = sorted(results, key=lambda x: x["score"], reverse=True)

# 输出 top 表格（CSV 方便你放到论文/附录）
topN = min(20, len(results))
rows = []
for r in results[:topN]:
    rows.append({
        "stack": "Air/" + "/".join(r["layers"]) + "/" + r["substrate"],
        "best_d_um": None if r["best_d_um"] is None else ",".join([f"{x:.3g}" for x in r["best_d_um"]]),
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
# 7) 把 top-K 的 ε(λ) 各存一张图（用于你 Q4 展示/挑选）
# ============================================================
def plot_eps_one(r, rank_id):
    lam = r["lam_grid"]
    eps = r["eps_best"]
    if eps is None:
        return
    fig = plt.figure(figsize=(9, 4.8))
    ax = plt.gca()
    ax.plot(lam, eps)
    ax.axvspan(0.3, 2.5, alpha=0.12)
    ax.axvspan(8.0, 13.0, alpha=0.12)
    ax.set_xlim(float(lam.min()), float(lam.max()))
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Wavelength λ (μm)")
    ax.set_ylabel("Emissivity ε(λ)")
    title = f"Rank {rank_id}: Air/" + "/".join(r["layers"]) + f"/{r['substrate']}"
    subtitle = f"E(8-13)={r['E_ir_8_13']:.3f}, A(0.3-2.5)={r['A_solar_0p3_2p5']:.3f}, ΔT={r['best_deltaT_K']:.2f}K"
    ax.set_title(title + "\n" + subtitle)
    ax.grid(True, linestyle=":")
    fig.tight_layout()
    out = os.path.join(OUT_DIR, f"rank_{rank_id:02d}_eps.png")
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("[OK]", out)

K = min(8, len(results))
for i in range(K):
    plot_eps_one(results[i], i+1)

print("\nDone. See:", OUT_DIR)
