import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

# Directory settings
DATA_DIR = "B/q3_code/材料反射折射数据"
FIGURE_DIR = "B/q3_code/figure"
os.makedirs(FIGURE_DIR, exist_ok=True)

# Load material data
def load_material_data(file_path):
    """Load material n and k data"""
    try:
        df = pd.read_excel(file_path)
        
        # Try to identify wavelength, n, k columns
        wavelength_col = None
        n_col = None
        k_col = None
        
        # Check common column names
        for col in df.columns:
            col_lower = str(col).strip().lower()
            if any(keyword in col_lower for keyword in ['lambda', 'wavelength', 'lam', 'tabulated', 'λ']):
                wavelength_col = col
            elif any(keyword in col_lower for keyword in ['n', 'real']):
                n_col = col
            elif any(keyword in col_lower for keyword in ['k', 'imag']):
                k_col = col
        
        if wavelength_col is None:
            wavelength_col = df.columns[0]  # Default first column as wavelength
        if n_col is None:
            n_col = df.columns[1]  # Default second column as n
        if k_col is None:
            k_col = df.columns[2]  # Default third column as k
        
        # Extract data
        wavelength = df[wavelength_col].values.astype(float)
        n = df[n_col].values.astype(float)
        k = df[k_col].values.astype(float)
        
        # Remove invalid values
        valid_mask = np.isfinite(wavelength) & np.isfinite(n) & np.isfinite(k)
        wavelength = wavelength[valid_mask]
        n = n[valid_mask]
        k = k[valid_mask]
        
        # Sort by wavelength
        sorted_indices = np.argsort(wavelength)
        wavelength = wavelength[sorted_indices]
        n = n[sorted_indices]
        k = k[sorted_indices]
        
        return wavelength, n, k
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None, None, None

# Calculate reflectance
def calculate_reflectance(n, k):
    """Calculate normal incidence reflectance"""
    # For air-material interface at normal incidence
    n_complex = n + 1j * k
    r = np.abs((1 - n_complex) / (1 + n_complex))**2
    return r

# Get all material files
def get_material_files():
    """Get all material Excel files"""
    material_files = []
    for file in os.listdir(DATA_DIR):
        if file.endswith('.xlsx') and not file.startswith('~$'):
            material_files.append(file)
    return material_files

# Plot single material reflectance
def plot_single_material(material_name, wavelength, reflectance, ax=None):
    """Plot single material reflectance"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(wavelength, reflectance, label=material_name)
    ax.set_xlabel('Wavelength (μm)')
    ax.set_ylabel('Reflectance')
    ax.set_title(f'{material_name} Reflectance Spectrum')
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend()
    
    # Set x-axis to log scale if needed
    if np.max(wavelength) / np.min(wavelength) > 10:
        ax.set_xscale('log')
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(ScalarFormatter())
    
    return ax

# Plot combined materials
def plot_combined_materials(materials_data, filename):
    """Plot combined materials"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for i, (material_name, (wavelength, reflectance)) in enumerate(materials_data.items()):
        if i < 3:
            ax = axes[i]
            ax.plot(wavelength, reflectance, label=material_name)
            ax.set_xlabel('Wavelength (μm)')
            ax.set_ylabel('Reflectance')
            ax.set_title(f'{material_name} Reflectance Spectrum')
            ax.grid(True, linestyle='--', alpha=0.7)
            ax.legend()
            
            # Set x-axis to log scale if needed
            if np.max(wavelength) / np.min(wavelength) > 10:
                ax.set_xscale('log')
                ax.xaxis.set_major_formatter(ScalarFormatter())
                ax.xaxis.set_minor_formatter(ScalarFormatter())
    
    plt.tight_layout()
    output_path = os.path.join(FIGURE_DIR, filename)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Combined plot saved to: {output_path}")

# Main function
def main():
    # Get all material files
    material_files = get_material_files()
    print(f"Found {len(material_files)} material files:")
    for file in material_files:
        print(f"  - {file}")
    
    # Process each material
    all_materials_data = {}
    for file in material_files:
        material_name = os.path.splitext(file)[0]
        file_path = os.path.join(DATA_DIR, file)
        
        wavelength, n, k = load_material_data(file_path)
        if wavelength is not None and len(wavelength) > 0:
            reflectance = calculate_reflectance(n, k)
            all_materials_data[material_name] = (wavelength, reflectance)
            
            # Plot single material reflectance
            fig, ax = plt.subplots(figsize=(10, 6))
            plot_single_material(material_name, wavelength, reflectance, ax)
            output_path = os.path.join(FIGURE_DIR, f'{material_name}_reflectance.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Saved reflectance plot for {material_name} to: {output_path}")
    
    # Plot combined SiO2, TiO2, PMMA
    target_materials = ['SiO2', 'TiO2', 'PMMA']
    combined_data = {}
    
    for material in target_materials:
        if material in all_materials_data:
            combined_data[material] = all_materials_data[material]
        else:
            print(f"Warning: {material} data not found")
    
    if len(combined_data) > 0:
        plot_combined_materials(combined_data, 'SiO2_TiO2_PMMA_combined.png')
    
    print("\nProcessing completed!")

if __name__ == "__main__":
    main()