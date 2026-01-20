# --------------------------
# 1. 导入依赖库（需提前安装）
# --------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from openpyxl import load_workbook  # 用于Excel读写

# 安装依赖命令（若未安装，在终端执行）：
# pip install pandas numpy matplotlib openpyxl


# --------------------------
# 2. 数据读取与预处理（核心：适配PSDM.xlsx）
# --------------------------
def load_and_clean_pdms_data(file_path):
    """读取并清洗PDMS复折射率数据，筛选8-13μm核心波段"""
    # 读取Excel文件（假设列名为"lambda_um"、"n"、"k"，若实际列名不同，需修改此处）
    try:
        df = pd.read_excel(file_path, engine="openpyxl")
    except Exception as e:
        print(f"读取文件失败：{str(e)}")
        print("请检查文件路径是否正确，或Excel列名是否为['lambda_um', 'n', 'k']")
        raise  # 抛出错误，便于定位问题
    
    # 查看数据基本信息（帮助用户确认数据结构）
    print("="*50)
    print("数据基本信息：")
    print(f"列名：{df.columns.tolist()}")
    print(f"原始数据量：{len(df)} 行")
    print(f"原始波长范围：{df['lambda_um'].min():.2f} μm ~ {df['lambda_um'].max():.2f} μm")
    
    # 数据清洗：删除缺失值、异常值（光学常数n>0，k≥0）
    df_clean = df.dropna(subset=["lambda_um", "n", "k"])  # 删除缺失值
    df_clean = df_clean[(df_clean["n"] > 0) & (df_clean["k"] >= 0)]  # 删除异常值
    
    # 筛选8-13μm波段（建模核心红外窗口）
    df_target = df_clean[(df_clean["lambda_um"] >= 8.0) & (df_clean["lambda_um"] <= 13.0)].copy()
    
    # 输出清洗后信息
    print(f"清洗后数据量：{len(df_clean)} 行")
    print(f"8-13μm波段数据量：{len(df_target)} 行")
    print(f"8-13μm波长范围：{df_target['lambda_um'].min():.2f} μm ~ {df_target['lambda_um'].max():.2f} μm")
    print("="*50)
    
    return df_target


# --------------------------
# 3. 核心建模：特征矩阵法计算发射率
# --------------------------
def calculate_pdms_emissivity(lambda_um, n_pdms, k_pdms, thickness_um, incident_angle_rad=0):
    """
    基于特征矩阵法计算PDMS薄膜的发射率
    参数：
        lambda_um: 波长（μm）
        n_pdms: PDMS折射率（实数）
        k_pdms: PDMS消光系数（实数）
        thickness_um: PDMS薄膜厚度（μm）
        incident_angle_rad: 入射角（弧度，默认0=正入射）
    返回：
        epsilon: 发射率（0~1）
    """
    # 单位转换：μm → m（物理公式需国际单位）
    lambda_m = lambda_um * 1e-6
    thickness_m = thickness_um * 1e-6
    
    # 1. 基础光学参数
    n_air = 1.0  # 空气折射率（无吸收，k=0）
    k_air = 0.0
    eta_air = n_air  # 正入射下，光学导纳η = n（磁导率μ≈μ0）
    
    # 2. PDMS复折射率（n + ik）
    n_complex = n_pdms + 1j * k_pdms
    
    # 3. 折射角计算（斯涅尔定律：n1*sinθ1 = n2*sinθ2）
    sin_theta2 = (n_air / n_pdms) * np.sin(incident_angle_rad)
    sin_theta2 = np.clip(sin_theta2, -1.0, 1.0)  # 避免数值溢出（全反射情况）
    theta2_rad = np.arcsin(sin_theta2)
    
    # 4. 相位厚度（δ = 2πn d cosθ / λ）
    delta = (2 * np.pi * n_pdms * thickness_m * np.cos(theta2_rad)) / lambda_m
    
    # 5. 特征矩阵（描述薄膜光学传输特性）
    M11 = np.cos(delta)
    M12 = -1j * np.sin(delta) / (n_complex * np.cos(theta2_rad))  # PDMS光学导纳η2 = n_complex*cosθ2
    M21 = -1j * (n_complex * np.cos(theta2_rad)) * np.sin(delta)
    M22 = np.cos(delta)
    
    # 6. 总光学导纳（Y = (M11*η3 + M12)/(M21*η3 + M22)，η3=空气导纳）
    Y = (M11 * eta_air + M12) / (M21 * eta_air + M22)
    
    # 7. 反射率R、透射率T（正入射+无散射）
    R = np.abs((eta_air - Y) / (eta_air + Y)) ** 2  # 反射率（模的平方）
    T = (4 * np.real(eta_air) * np.real(Y)) / np.abs(eta_air + Y) ** 2  # 透射率
    
    # 8. 发射率（能量守恒：ε = 1 - R - T）
    epsilon = 1 - R - T
    return np.real(epsilon)  # 确保输出实数（数值计算可能有微小虚部，需剔除）


# --------------------------
# 4. 批量计算多厚度发射率
# --------------------------
def batch_calculate_emissivity(df_target, thickness_list_um):
    """
    批量计算不同厚度下的发射率
    参数：
        df_target: 清洗后的8-13μm数据（DataFrame）
        thickness_list_um: 待计算的薄膜厚度列表（单位μm）
    返回：
        results_dict: 结果字典（key=厚度，value=波长+发射率）
    """
    results_dict = {}
    print("\n开始批量计算发射率...")
    
    for thickness in thickness_list_um:
        # 存储当前厚度的波长和发射率
        lambda_list = []
        epsilon_list = []
        
        # 遍历每个波长点计算
        for idx, row in df_target.iterrows():
            lambda_um = row["lambda_um"]
            n = row["n"]
            k = row["k"]
            
            # 计算发射率
            eps = calculate_pdms_emissivity(
                lambda_um=lambda_um,
                n_pdms=n,
                k_pdms=k,
                thickness_um=thickness
            )
            
            lambda_list.append(lambda_um)
            epsilon_list.append(eps)
        
        # 存储结果
        results_dict[thickness] = {
            "lambda_um": np.array(lambda_list),
            "epsilon": np.array(epsilon_list)
        }
        
        # 输出当前厚度的统计信息
        avg_eps = np.mean(epsilon_list)
        max_eps = np.max(epsilon_list)
        print(f"厚度 {thickness} μm：平均发射率 = {avg_eps:.4f}，最大发射率 = {max_eps:.4f}")
    
    print("批量计算完成！")
    return results_dict


# --------------------------
# 5. 结果可视化：绘制谱发射率曲线
# --------------------------
def plot_emissivity_curve(results_dict, save_path=None):
    """绘制不同厚度的PDMS谱发射率曲线并保存"""
    import os
    if save_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        save_path = os.path.join(script_dir, "PDMS_emissivity_curve.png")  # 保存至脚本所在目录
    # 设置绘图风格（清晰、专业）
    plt.rcParams["font.family"] = ["Arial Unicode MS", "Arial"]  # 支持中文（适配macOS，使用确认可用的字体）
    plt.rcParams["axes.unicode_minus"] = False  # 确保负号显示正常
    plt.rcParams["axes.linewidth"] = 1.2
    plt.rcParams["xtick.labelsize"] = 10
    plt.rcParams["ytick.labelsize"] = 10
    plt.rcParams["axes.labelsize"] = 12
    plt.rcParams["legend.fontsize"] = 10
    
    # 创建画布
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 定义配色（区分不同厚度）
    colors = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D", "#6A994E"]
    thickness_list = sorted(results_dict.keys())  # 按厚度升序排列
    
    # 绘制每条厚度的曲线
    for i, thickness in enumerate(thickness_list):
        data = results_dict[thickness]
        ax.plot(
            data["lambda_um"],
            data["epsilon"],
            color=colors[i % len(colors)],  # 循环使用颜色
            linewidth=2.0,
            label=f"厚度 = {thickness} μm"
        )
    
    # 设置图表信息
    ax.set_xlabel("波长（μm）", fontweight="bold")
    ax.set_ylabel("发射率（ε）", fontweight="bold")
    ax.set_title("PDMS薄膜在8-13 μm波段的谱发射率曲线（基于PSDM.xlsx数据）", fontsize=14, fontweight="bold")
    ax.set_xlim(8.0, 13.0)  # 固定x轴为核心波段
    ax.set_ylim(0.0, 1.0)   # 发射率范围0~1
    ax.legend(loc="lower right", frameon=True, edgecolor="black")
    ax.grid(True, alpha=0.3, linestyle="--")
    
    # 保存图片（高分辨率，适合论文/报告）
    plt.tight_layout()  # 自动调整布局，避免标签被截断
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    
    print(f"\n发射率曲线已保存至：{save_path}")


# --------------------------
# 6. 结果可视化：绘制发射率热力图
# --------------------------
def plot_emissivity_heatmap(df_target, results_dict, save_path=None):
    """绘制发射率ε(λ,d)的热力图并保存"""
    import os
    if save_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        save_path = os.path.join(script_dir, "PDMS_emissivity_heatmap.png")  # 保存至脚本所在目录
    # 设置绘图风格（清晰、专业）
    plt.rcParams["font.family"] = ["Arial Unicode MS", "Arial"]  # 支持中文（适配macOS，使用确认可用的字体）
    plt.rcParams["axes.unicode_minus"] = False  # 确保负号显示正常
    plt.rcParams["axes.linewidth"] = 1.2
    plt.rcParams["xtick.labelsize"] = 10
    plt.rcParams["ytick.labelsize"] = 10
    plt.rcParams["axes.labelsize"] = 12
    
    # 提取数据
    wavelengths = df_target['lambda_um'].values
    thicknesses = sorted(results_dict.keys())
    
    # 创建发射率矩阵（厚度 x 波长）
    emissivity_matrix = np.array([results_dict[d]['epsilon'] for d in thicknesses])
    
    # 创建画布
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 绘制热力图
    im = ax.imshow(emissivity_matrix, aspect='auto', origin='lower', 
                   cmap='viridis', extent=[wavelengths.min(), wavelengths.max(), 
                                          thicknesses[0], thicknesses[-1]])
    
    # 设置图表信息
    ax.set_xlabel("波长（μm）", fontweight="bold")
    ax.set_ylabel("厚度（μm）", fontweight="bold")
    ax.set_title("PDMS薄膜发射率ε(λ,d)热力图（基于PSDM.xlsx数据）", fontsize=14, fontweight="bold")
    
    # 添加颜色条
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("发射率（ε）", fontweight="bold")
    
    # 调整刻度
    ax.set_yticks(thicknesses)
    
    # 保存图片（高分辨率，适合论文/报告）
    plt.tight_layout()  # 自动调整布局，避免标签被截断
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    
    print(f"\n发射率热力图已保存至：{save_path}")


# --------------------------
# 7. 结果导出：Excel文件（含原始数据+发射率）
# --------------------------
def export_results_to_excel(df_target, results_dict, save_path=None):
    """将原始数据与各厚度发射率合并，导出为Excel"""
    import os
    if save_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        save_path = os.path.join(script_dir, "PDMS_emissivity_results.xlsx")  # 保存至脚本所在目录
    # 复制原始数据（避免修改源数据）
    df_export = df_target.copy()
    
    # 新增各厚度的发射率列
    thickness_list = sorted(results_dict.keys())
    for thickness in thickness_list:
        df_export[f"发射率_厚度{thickness}μm"] = results_dict[thickness]["epsilon"]
    
    # 导出Excel
    df_export.to_excel(save_path, index=False, engine="openpyxl")
    print(f"计算结果已导出至：{save_path}")
    print(f"导出列包含：{df_export.columns.tolist()}")


# --------------------------
# 8. 主函数：整合全流程（一键运行）
# --------------------------
def main():
    # （1）配置参数（用户可根据需求修改）
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, "PSDM.xlsx")  # 数据文件路径（基于脚本所在目录）
    thickness_list_um = [5, 10, 20, 50]  # 待计算的薄膜厚度（可增删）
    
    # （2）全流程执行
    df_target = load_and_clean_pdms_data(file_path)  # 数据读取与清洗
    results_dict = batch_calculate_emissivity(df_target, thickness_list_um)  # 批量计算发射率
    plot_emissivity_curve(results_dict)  # 绘制曲线
    plot_emissivity_heatmap(df_target, results_dict)  # 绘制热力图
    export_results_to_excel(df_target, results_dict)  # 导出Excel
    
    print("\n" + "="*50)
    print("全流程执行完成！")
    print("生成文件：")
    print("1. PDMS_emissivity_curve.png（发射率曲线图）")
    print("2. PDMS_emissivity_heatmap.png（发射率热力图）")
    print("3. PDMS_emissivity_results.xlsx（计算结果表格）")
    print("="*50)


# --------------------------
# 8. 运行代码（调用主函数）
# --------------------------
if __name__ == "__main__":
    main()