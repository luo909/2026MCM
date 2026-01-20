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

# Plot five materials in one figure
def plot_five_materials(materials):
    """Plot reflectance of five materials in one figure"""
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Color list to ensure each material has a different color
    colors = ['blue', 'red', 'green', 'purple', 'orange']
    
    for i, material in enumerate(materials):
        file_path = os.path.join(DATA_DIR, f'{material}.xlsx')
        wavelength, n, k = load_material_data(file_path)
        
        if wavelength is not None and len(wavelength) > 0:
            reflectance = calculate_reflectance(n, k)
            ax.plot(wavelength, reflectance, label=material, color=colors[i], linewidth=2)
            print(f"Added {material} to the plot")
        else:
            print(f"Warning: {material} data not found or invalid")
    
    # Set plot properties
    ax.set_xlabel('Wavelength (μm)', fontsize=14)
    ax.set_ylabel('Reflectance', fontsize=14)
    ax.set_title('Comparison of Reflectance Spectra for Five Materials', fontsize=16)
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend(fontsize=12, loc='best')
    
    # Set x-axis to log scale
    ax.set_xscale('log')
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(ScalarFormatter())
    
    # Adjust layout
    plt.tight_layout()
    
    # Save figure
    output_path = os.path.join(FIGURE_DIR, 'five_materials_reflectance.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Combined plot saved to: {output_path}")

# Main function
def main():
    # Select five representative materials: metal(Ag), oxides(SiO2, TiO2, Al2O3), polymer(PMMA)
    selected_materials = ['Ag', 'SiO2', 'TiO2', 'Al2O3', 'PMMA']
    
    print(f"Selected materials: {selected_materials}")
    plot_five_materials(selected_materials)
    print("\nProcessing completed!")

if __name__ == "__main__":
    main()