#!/usr/bin/env python3
# ------------------------------------------------------------
# 目的：
#  - 从top_stacks_screen.csv读取包含SiO2、TiO2和PMMA的三个最高评分组合
#  - 生成一行三个子图的组合图
# ------------------------------------------------------------

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 忽略警告信息
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 0) 用户设置
# ============================================================
DATA_DIR = "材料反射折射数据"       # 你的材料xlsx目录
OUT_DIR = "q4_stack_screen"        # 输出目录
CSV_PATH = os.path.join(OUT_DIR, "top_stacks_screen.csv")

# 你的材料清单（用于加载；如果目录里还有 PSDM.xlsx，请确保能加载到）
ml = ['Ag','PC','PET','PS','SiO2','Al2O3','PEI','PMMA','TiO2','PSDM']  # 建议把 PSDM 加进来

# 强制：至少一层 PSDM
PSDM_NAME = "PSDM"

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
    import glob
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
# 2) 光学：正入射多层反射率（递推）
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
# 3) 计算 ε(λ)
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

# ============================================================
# 4) 解析函数
# ============================================================
def parse_stack_name(stack_name):
    """
    从stack名称解析出材料层列表
    例如："Air/Al2O3/PSDM/TiO2/Ag" -> ["Al2O3", "PSDM", "TiO2"]
    """
    parts = stack_name.split("/")
    # 移除Air和Ag
    layers = parts[1:-1]
    return layers

def parse_thickness(thickness_str):
    """
    解析厚度字符串为浮点数列表
    例如："0.0896,98.9,0.586" -> [0.0896, 98.9, 0.586]
    """
    if not thickness_str:
        return []
    return [float(t) for t in thickness_str.split(",")]

# ============================================================
# 5) 主函数
# ============================================================
def main():
    # 读取CSV文件
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Cannot find {CSV_PATH}. Please run 排列组合pro++.py first.")
    
    df = pd.read_csv(CSV_PATH)
    
    # 选择包含SiO2、TiO2和PMMA的最高评分组合
    # 包含SiO2的最高评分组合
    sio2_df = df[df['stack'].str.contains('SiO2')]
    sio2_top = sio2_df.head(1).iloc[0]
    
    # 包含TiO2的最高评分组合
    tio2_df = df[df['stack'].str.contains('TiO2')]
    tio2_top = tio2_df.head(1).iloc[0]
    
    # 包含PMMA的最高评分组合
    pmma_df = df[df['stack'].str.contains('PMMA')]
    pmma_top = pmma_df.head(1).iloc[0]
    
    # 准备数据
    selected = [sio2_top, tio2_top, pmma_top]
    results = []
    
    for row in selected:
        stack_name = row["stack"]
        thickness_str = row["best_d_um"]
        layers = parse_stack_name(stack_name)
        d_um_vec = parse_thickness(thickness_str)
        
        # 计算ε(λ)
        lam_grid = common_lambda_grid(layers)
        eps = compute_eps_for_stack(layers, d_um_vec, lam_grid)
        
        results.append({
            "layers": layers,
            "lam_grid": lam_grid,
            "eps_best": eps,
            "E_ir_8_13": row["E_ir_8_13"],
            "A_solar_0p3_2p5": row["A_solar_0p3_2p5"],
            "best_deltaT_K": row["best_deltaT_K"]
        })
    
    # 生成一行三个子图
    fig, axes = plt.subplots(1, 3, figsize=(24, 6))
    
    materials = ["SiO2", "TiO2", "PMMA"]
    for i, (r, material) in enumerate(zip(results, materials)):
        ax = axes[i]
        lam = r["lam_grid"]
        eps = r["eps_best"]
        
        ax.plot(lam, eps)
        ax.axvspan(0.3, 2.5, alpha=0.12)
        ax.axvspan(8.0, 13.0, alpha=0.12)
        
        ax.set_xlim(float(lam.min()), float(lam.max()))
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Wavelength λ (μm)")
        ax.set_ylabel("Emissivity ε(λ)")
        
        stack_name = "Air/" + "/".join(r["layers"]) + "/Ag"
        subtitle = f"E(8-13)={r['E_ir_8_13']:.3f}, A(0.3-2.5)={r['A_solar_0p3_2p5']:.3f}, ΔT={r['best_deltaT_K']:.2f}K"
        ax.set_title(f"Top {material} Stack: {stack_name}\n{subtitle}", fontsize=10)
        
        ax.grid(True, linestyle=":")
    
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "top3_single_row_eps.png")
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print("[OK] Saved single row plot:", out_path)

if __name__ == "__main__":
    main()
