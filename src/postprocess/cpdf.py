import numpy as np

def compute_cpdf(combined_data, r_values, k=0.01):
    """
    Computes CPDF(t; r) from spectral data.
    
    Parameters:
    - combined_data: List of [energy, avg, x_pos, sem] (from your get_combined_data_baseline)
    - r_values: Array of r points to calculate (e.g., np.linspace(0, 10, 500))
    - k: Damping factor for the exponential term e^(-k*Q^2)
    
    Returns:
    - times: List of timestamps (energies)
    - r_grid: The r values used
    - cpdf_results: 2D array of shape (len(times), len(r_values))
    """
    times = []
    cpdf_results = []
    
    for entry in combined_data:
        # Unpack data; ignoring sem as requested
        energy, intensity, q_vals, _ = entry
        
        # Convert to numpy arrays for vector math
        Q = np.array(q_vals)
        I = np.array(intensity)
        
        # Pre-calculate the Q-dependent parts of the integrand
        # Formula: Q^5 * I(t, Q) * exp(-k * Q^2)
        integrand_base = (Q**5) * I * np.exp(-k * (Q**2))
        
        # Numerical integration for each r
        # We use a broadcasted sine to compute all r values at once
        # Q[:, None] is (N, 1), r_values[None, :] is (1, M) -> result is (N, M)
        sin_term = np.sin(np.outer(Q, r_values))
        
        # Multiply the base integrand by the sine terms
        # integrand_base[:, None] allows broadcasting across the r-dimension
        full_integrand = integrand_base[:, np.newaxis] * sin_term
        
        # Integrate over Q (axis 0) using the trapezoidal rule
        # Then multiply by the leading 'r' from the formula
        integral = np.trapz(full_integrand, Q, axis=0)
        cpdf_t_r = r_values * integral
        
        times.append(energy)
        cpdf_results.append(cpdf_t_r)
        
    return np.array(times), r_values, np.array(cpdf_results)

def transform_to_cpdf_format(combined_data, r_values, k=0.01):
    """
    Computes CPDF(t; r) and returns it in the original data format.
    
    Format: [[energy1, [cpdf1, cpdf2, ...], [r1, r2, ...], [0, 0, ...]], ...]
    """
    transformed_list = []
    
    for entry in combined_data:
        # Unpack original data
        energy, intensity, q_vals, _ = entry
        
        Q = np.array(q_vals)
        I = np.array(intensity)
        r = np.array(r_values)
        
        # 1. Compute the integrand: Q^5 * I(t, Q) * exp(-k * Q^2)
        # Based on the formula: CPDF(t;r) = r * integral(Q^5 * I * sin(Qr) * e^-kQ^2 dQ)
        integrand_base = (Q**5) * I * np.exp(-k * (Q**2))
        
        # 2. Perform the Sine Transform for each r point
        # We use broadcasting to handle all r values efficiently
        sin_matrix = np.sin(np.outer(Q, r))
        full_integrand = integrand_base[:, np.newaxis] * sin_matrix
        
        # 3. Integrate over Q using the trapezoidal rule
        integral_results = np.trapezoid(full_integrand, Q, axis=0)
        
        # 4. Final CPDF calculation (multiply by leading r)
        cpdf_values = (r * integral_results).tolist()
        
        # 5. Format to match original structure: [energy, avg, x_pos, sem]
        # x_pos is replaced by r_values, and sem is set to 0.0
        transformed_list.append([
            energy, 
            cpdf_values, 
            r.tolist(), 
            [0.0] * len(r)
        ])
        
    return transformed_list


def transform_to_pdf_format(combined_data, i_at_list, r_values, k=0.01):
    """
    Computes P(r) based on the formula: 
    P(r) = r * integral( s * (I_mol / I_at) * sin(sr) * e^(-k*s^2) ds )
    
    Parameters:
    - combined_data: List of [energy, I_mol, s_vals, sem]
    - i_at_list: List of atomic scattering intensities (same length as I_mol)
    - r_values: The distance points (r) to calculate
    - k: Damping factor (alpha in some formulas) to handle high-s noise
    
    Returns:
    - List[List] in the format: [[energy, P(r)_values, r_values, [0,0...]], ...]
    """
    transformed_list = []
    r = np.array(r_values)
    I_at = np.array(i_at_list)
    
    for entry in combined_data:
        energy, I_mol, s_vals, _ = entry
        
        s = np.array(s_vals)
        I_mol_arr = np.array(I_mol)
        
        # 1. Calculate sM(s) = s * (I_mol / I_at)
        # We add a small epsilon to avoid division by zero if I_at has zeros
        sm_s = s * (I_mol_arr / (I_at + 1e-15))
        
        # 2. Prepare the integrand with damping
        # P(r) formula often includes a damping term e^(-k*s^2) for experimental data
        integrand_base = sm_s * np.exp(-k * (s**2))
        
        # 3. Vectorized Sine Transform
        sin_matrix = np.sin(np.outer(s, r))
        full_integrand = integrand_base[:, np.newaxis] * sin_matrix
        
        # 4. Numerical Integration (using np.trapezoid as advised for newer NumPy)
        # If your NumPy version is older, you can still use np.trapz
        integral_results = np.trapezoid(full_integrand, s, axis=0)
            
        # 5. Final P(r) calculation (multiply by leading r)
        p_r_values = (r * integral_results).tolist()
        
        # 6. Pack into the requested format
        transformed_list.append([
            energy,
            p_r_values,
            r.tolist(),
            [0.0] * len(r)
        ])
        
    return transformed_list