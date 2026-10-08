import numpy as np
import pandas as pd
from scipy.interpolate import make_interp_spline

# Verified to be constant with CKK's import_dcs
# Constants
QE = 1.602176634e-19
ME = 9.1093837e-31
C = 299792458
H = 6.62607015e-34
A0 = 0.529177 # Bohr radius in Angstroms

#path_dcs = r'C:\Users\ab177\Desktop\Cipher\3.7MeV\3.7MeV'
#table_path = r'C:\Users\ab177\Desktop\Cipher\3.7MeV\3.7MeV\Periodic_Table.csv'

class ScatteringLoader:
    def __init__(self, path_dcs, table_path):
        self.path_dcs = path_dcs
        self.table = pd.read_csv(table_path)
        self.N_rows = 230 # Number of data rows in .dat files

    def sym_to_no(self, symbol):
        """Convert atom name (Symbol) to atomic number."""
        return int(self.table[self.table['Symbol'] == symbol].index[0] + 1)

    def no_to_sym(self, atom_no):
        """Convert atomic number to atom name (Symbol)."""
        return self.table.iloc[atom_no - 1]['Symbol']

    def calculate_gamma_k(self, Ek_ev):
        """
        Calculates relativistic gamma and wave vector k from kinetic energy in eV.
        """
        # Total Energy E = Ek + mc^2
        total_e = (Ek_ev * QE) + (ME * C**2)
        # Gamma = Total Energy / Rest Energy
        gamma = total_e / (ME * C**2)
        # Momentum p = sqrt((E/c)^2 - (mc)^2)
        p = np.sqrt((total_e/C)**2 - (ME*C)**2)
        k = (2 * np.pi * p) / H
        return gamma, k

    def load_intensity_single(self, atom_no):
        """Loads the square root of the DCS column (index 6) for an element."""
        symbol = self.no_to_sym(atom_no)
        path = f"{self.path_dcs}{symbol}.dat"
        
        try:
            # Added delimiter=None to handle variable whitespace 
            # and autostrip=True to clean up hidden characters
            data = np.genfromtxt(
                path, 
                skip_header=31, 
                max_rows=self.N_rows, 
                usecols=2, 
                delimiter=None, 
                autostrip=True
            )
            
            # If the file is shorter than N_rows, data might be smaller; 
            # check to ensure it's not empty
            if data.size == 0:
                raise ValueError(f"No data captured from {path}. Check file structure.")
                
            return np.sqrt(data)
            
        except ValueError as e:
            print(f"Error parsing {symbol}.dat: {e}")
            # Fallback: manually read a line to see what's wrong
            with open(path, 'r') as f:
                lines = f.readlines()
                print(f"Example line (Line 32): {repr(lines[31])}")
            raise

    def load_intensity_list(self, max_at_no):
        """Loads intensities for all elements from 1 to max_at_no into a list."""
        return [self.load_intensity_single(i) for i in range(1, max_at_no + 1)]

    def get_reference_s(self):
        """Extracts the reference Q-vector (s0) from the 3.7MeV Carbon file."""
        path = f"{self.path_dcs}C.dat"
        theta_deg = np.genfromtxt(path, skip_header=31, max_rows=self.N_rows, usecols=0)
        _, k_ref = self.calculate_gamma_k(3.7e6)
        
        theta_rad = np.deg2rad(theta_deg)
        s0 = 2 * k_ref * np.sin(0.5 * theta_rad)
        # Scale to match your original: s0 * 1e-10 * 0.529177
        return s0 * 1e-10 * A0

    def import_dcs_interpolated(self, max_at_no, Ek_mev, target_s):
        """
        Loads, scales by gamma ratio, and interpolates DCS data onto a target s-grid.
        """
        # 1. Calculate Gamma scaling
        gamma_ref, _ = self.calculate_gamma_k(3.7e6)
        gamma_target, _ = self.calculate_gamma_k(Ek_mev * 1e6)
        scaling_factor = (gamma_target / gamma_ref) * (1e8 / A0)

        # 2. Load and scale intensity list
        f_raw = np.array(self.load_intensity_list(max_at_no))
        f_scaled = f_raw * scaling_factor

        # 3. Get reference s-grid
        s0 = self.get_reference_s() 

        # 4. Interpolate onto target_s
        f_interpolated = np.zeros((max_at_no + 1, len(target_s)))
        for i in range(max_at_no):
            spline = make_interp_spline(s0, f_scaled[i])
            f_interpolated[i] = spline(target_s)

        return f_interpolated
    
