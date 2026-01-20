import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# Get the directory of the current script
script_dir = os.path.dirname(os.path.abspath(__file__))

# ===== 1) 读取数据（列名固定：lambda_um, n, k）=====
df = pd.read_excel(os.path.join(script_dir, "PSDM.xlsx"))
df = df.sort_values("lambda_um")

lam = df["lambda_um"].to_numpy()          # um
n1  = df["n"].to_numpy()
k1  = df["k"].to_numpy()
n1c = n1 + 1j * k1                         # complex refractive index

# ===== 2) 稳定的单层薄膜（Fabry–Perot）正入射：空气/薄膜/空气 =====
# n0 = ns = 1 (air)
n0 = 1.0 + 0j
ns = 1.0 + 0j

def emissivity_single_film_air_air(lam_um, n_film_complex, d_um):
    # 单程传播因子 p = exp(i * 2π * ñ * d / λ)（ñ 复数 -> 自动包含衰减）
    beta = 2 * np.pi * n_film_complex * d_um / lam_um
    p = np.exp(1j * beta)

    # Fresnel 振幅系数（正入射）
    r01 = (n0 - n_film_complex) / (n0 + n_film_complex)
    r12 = (n_film_complex - ns) / (n_film_complex + ns)
    t01 = 2 * n0 / (n0 + n_film_complex)
    t12 = 2 * n_film_complex / (n_film_complex + ns)

    denom = 1 + r01 * r12 * (p ** 2)
    r = (r01 + r12 * (p ** 2)) / denom
    t = (t01 * t12 * p) / denom

    R = np.abs(r) ** 2
    T = np.real(ns / n0) * (np.abs(t) ** 2)  # 这里就是 |t|^2
    A = 1 - R - T
    eps = A                                  # ε(λ)=A(λ)

    return eps

# ===== 3) 厚度列表（um）=====
thickness_list_um = [1, 10, 25, 50, 100, 200, 500]

# ===== 4) 提前计算所有厚度的发射率数据 =====
# 计算所有厚度的发射率数据（在绘图之前）
emissivity_results = []
for d in thickness_list_um:
    eps = emissivity_single_film_air_air(lam, n1c, d)
    emissivity_results.append(eps)

# ===== 5) 画图 =====
plt.figure(figsize=(10, 6))
for i, d in enumerate(thickness_list_um):
    eps = emissivity_results[i]
    plt.plot(lam, eps, label=f"d = {d} μm")

plt.xlabel("Wavelength λ (μm)", fontsize=12)
plt.ylabel("Emissivity ε(λ)", fontsize=12)
plt.title("PDMS Spectral Emissivity (Air/PDMS/Air, Normal Incidence)", fontsize=14)
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(script_dir, "spectral_emissivity.png"), dpi=300)
plt.show()

# ===== 6) 导出发射率数据到Excel =====
def export_emissivity_data_to_excel(lam, thickness_list, results, save_path):
    """导出发射率数据到Excel文件"""
    import pandas as pd
    
    # 创建数据框
    df = pd.DataFrame({'Wavelength (μm)': lam})
    
    # 添加各厚度的发射率数据
    for i, d in enumerate(thickness_list):
        df[f'Emissivity (d={d}μm)'] = results[i]
    
    # 保存到Excel
    df.to_excel(save_path, index=False)
    print(f"Emissivity data exported to: {save_path}")

# 导出数据
export_path = os.path.join(script_dir, "spectral_emissivity_data.xlsx")
export_emissivity_data_to_excel(lam, thickness_list_um, emissivity_results, export_path)

# ===== 7) 固定波长的发射率-厚度图 =====
fixed_wavelengths = [13, 15, 17]  # um
thickness_range = np.arange(1, 1000, 1)  # 1 to 999 um

# Find indices of the fixed wavelengths in the data
wavelength_indices = []
for wl in fixed_wavelengths:
    idx = np.argmin(np.abs(lam - wl))
    wavelength_indices.append(idx)

plt.figure(figsize=(12, 8))
for i, (wl, idx) in enumerate(zip(fixed_wavelengths, wavelength_indices)):
    # Get refractive index at this wavelength
    n_at_wl = n1c[idx]
    
    # Calculate emissivity for each thickness
    eps_values = []
    for d in thickness_range:
        eps = emissivity_single_film_air_air(wl, n_at_wl, d)
        eps_values.append(eps)
    
    plt.plot(thickness_range, eps_values, label=f"λ = {wl} μm")

plt.xlabel("Thickness d (μm)", fontsize=12)
plt.ylabel("Emissivity ε", fontsize=12)
plt.title("PDMS Emissivity vs Thickness at Fixed Wavelengths (Air/PDMS/Air, Normal Incidence)", fontsize=14)
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(script_dir, "emissivity_vs_thickness.png"), dpi=300)
plt.show()
