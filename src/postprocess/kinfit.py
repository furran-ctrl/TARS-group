import numpy as np
from scipy.optimize import curve_fit, least_squares
from scipy.interpolate import interp1d
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from typing import List, Tuple, Callable, Dict, Optional, Union

class KineticFitter:
    """
    A flexible class for fitting kinetic models to time-resolved spectral data.
    """
    
    def __init__(self, time_points: np.ndarray, intensities: np.ndarray, coordinates: np.ndarray):
        """
        Args:
            time_points: Array of time values (n_times,)
            intensities: Array of intensities (n_times, n_coordinates)
            coordinates: Array of coordinate values (n_coordinates,) e.g., energy, q, wavelength
        """
        self.time = np.array(time_points)
        self.intensity = np.array(intensities)
        self.coord = np.array(coordinates)
        self.n_times = len(self.time)
        self.n_coords = len(self.coord)
        
        # Ensure proper shapes
        if self.intensity.shape != (self.n_times, self.n_coords):
            raise ValueError(f"Intensity shape {self.intensity.shape} doesn't match "
                           f"expected ({self.n_times}, {self.n_coords})")
    
    def one_step_model(self, t: np.ndarray, I_base: float, I_prod: float, 
                       k: float, t0: float) -> np.ndarray:
        """
        One-step kinetic model: I(t) = I_base*exp(-k*(t-t0)) + I_prod*(1-exp(-k*(t-t0)))
        
        Args:
            t: Time points
            I_base: Initial intensity (reactant)
            I_prod: Final intensity (product)
            k: Rate constant
            t0: Time offset (reaction start time)
        """
        # Apply time offset, ensure non-negative times for exponential
        t_shifted = np.maximum(t - t0, 0)
        
        # Calculate exponential factor
        exp_factor = np.exp(-k * t_shifted)
        
        # Return model intensity
        return I_base * exp_factor + I_prod * (1 - exp_factor)
    
    def fit_coordinate(self, coord_idx: int, 
                       initial_guess: Optional[Dict] = None,
                       bounds: Optional[Tuple] = None,
                       fit_t0: bool = True) -> Dict:
        """
        Fit the one-step model to a single coordinate.
        
        Args:
            coord_idx: Index of coordinate to fit
            initial_guess: Dictionary with initial guesses for parameters
            bounds: Tuple of (lower_bounds, upper_bounds) for parameters
            fit_t0: Whether to fit t0 or keep it fixed
            
        Returns:
            Dictionary with fit results
        """
        # Get intensity at this coordinate
        y_data = self.intensity[:, coord_idx]
        
        # Default initial guesses
        if initial_guess is None:
            # Use first point as guess for I_base
            I_base_guess = y_data[0]
            # Use last point as guess for I_prod
            I_prod_guess = y_data[-1]
            # Rough guess for k based on half-life
            half_max = (I_base_guess + I_prod_guess) / 2
            # Find where intensity crosses half-max
            idx_half = np.argmin(np.abs(y_data - half_max))
            if idx_half > 0 and idx_half < len(self.time)-1:
                t_half = self.time[idx_half]
                k_guess = np.log(2) / max(t_half - self.time[0], 1e-6)
            else:
                k_guess = 1.0 / (self.time[-1] - self.time[0])
            # t0 guess at first time point
            t0_guess = self.time[0]
            
            initial_guess = {
                'I_base': I_base_guess,
                'I_prod': I_prod_guess,
                'k': k_guess,
                't0': t0_guess
            }
        
        # Default bounds
        if bounds is None:
            lower_bounds = [0, 0, 0, self.time[0] - (self.time[-1]-self.time[0])]
            upper_bounds = [np.inf, np.inf, np.inf, self.time[-1]]
            bounds = (lower_bounds, upper_bounds)
        
        # Prepare parameters for fitting
        p0 = [initial_guess['I_base'], 
              initial_guess['I_prod'], 
              initial_guess['k'], 
              initial_guess['t0']]
        
        # If not fitting t0, fix it and reduce parameter count
        if not fit_t0:
            # Create a wrapper function with fixed t0
            def model_fixed_t0(t, I_base, I_prod, k):
                return self.one_step_model(t, I_base, I_prod, k, initial_guess['t0'])
            
            # Adjust bounds for 3 parameters
            bounds_fixed = (bounds[0][:3], bounds[1][:3])
            
            try:
                popt, pcov = curve_fit(model_fixed_t0, self.time, y_data,
                                      p0=p0[:3], bounds=bounds_fixed)
                # Reconstruct full parameter set
                full_popt = [popt[0], popt[1], popt[2], initial_guess['t0']]
                full_pcov = np.zeros((4,4))
                full_pcov[:3,:3] = pcov
            except Exception as e:
                print(f"Fit failed for coordinate {coord_idx}: {e}")
                return {'success': False, 'error': str(e)}
        else:
            try:
                popt, pcov = curve_fit(self.one_step_model, self.time, y_data,
                                      p0=p0, bounds=bounds)
                full_popt = popt
                full_pcov = pcov
            except Exception as e:
                print(f"Fit failed for coordinate {coord_idx}: {e}")
                return {'success': False, 'error': str(e)}
        
        # Calculate fit quality metrics
        y_fit = self.one_step_model(self.time, *full_popt)
        residuals = y_data - y_fit
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((y_data - np.mean(y_data))**2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        # Parameter errors (standard deviations)
        perr = np.sqrt(np.diag(full_pcov)) if len(full_pcov) > 0 else np.zeros(4)
        
        return {
            'success': True,
            'coord_idx': coord_idx,
            'coord_value': self.coord[coord_idx],
            'parameters': {
                'I_base': full_popt[0],
                'I_base_err': perr[0],
                'I_prod': full_popt[1],
                'I_prod_err': perr[1],
                'k': full_popt[2],
                'k_err': perr[2],
                't0': full_popt[3],
                't0_err': perr[3] if len(perr) > 3 else 0
            },
            'fit_quality': {
                'r_squared': r_squared,
                'rmse': np.sqrt(ss_res / len(self.time))
            },
            'fitted_curve': y_fit,
            'residuals': residuals
        }
    
    def global_fit(self, 
                   model_func: Optional[Callable] = None,
                   shared_params: List[str] = ['k', 't0'],
                   initial_guess: Optional[Dict] = None,
                   bounds: Optional[Dict] = None) -> Dict:
        """
        Perform global fitting across all coordinates.
        
        This is the extensible part - can handle more complex models
        where some parameters are shared across coordinates.
        
        Args:
            model_func: Function defining the kinetic model
            shared_params: List of parameter names that are shared across coordinates
            initial_guess: Dictionary with initial guesses
            bounds: Dictionary with bounds for parameters
        """
        if model_func is None:
            model_func = self.one_step_model
        
        # Flatten data for global fitting
        y_flat = self.intensity.flatten()
        t_mesh, coord_mesh = np.meshgrid(self.time, self.coord, indexing='ij')
        t_flat = t_mesh.flatten()
        coord_flat = coord_mesh.flatten()
        
        # Define parameter structure
        # For one-step model with shared k and t0, coordinate-specific I_base and I_prod
        n_coords = self.n_coords
        
        def global_model(coord_and_t, *params):
            """Wrapper for global fitting"""
            # Parse parameters
            if len(shared_params) == 2 and 'k' in shared_params and 't0' in shared_params:
                # Shared parameters first
                k = params[0]
                t0 = params[1]
                # Then coordinate-specific parameters (I_base_i, I_prod_i for each coord)
                coord_params = params[2:].reshape(-1, 2)
            else:
                raise NotImplementedError("Other sharing patterns not yet implemented")
            
            # Calculate model for each point
            result = np.zeros_like(coord_and_t[:, 0])
            for i in range(n_coords):
                mask = coord_and_t[:, 1] == self.coord[i]
                if np.any(mask):
                    t_points = coord_and_t[mask, 0]
                    I_base = coord_params[i, 0]
                    I_prod = coord_params[i, 1]
                    result[mask] = model_func(t_points, I_base, I_prod, k, t0)
            
            return result
        
        # Prepare initial guess
        if initial_guess is None:
            # Fit a few representative coordinates to get initial guesses
            sample_indices = np.linspace(0, n_coords-1, min(5, n_coords), dtype=int)
            sample_fits = [self.fit_coordinate(idx) for idx in sample_indices]
            
            # Average k and t0 from sample fits
            k_guess = np.mean([f['parameters']['k'] for f in sample_fits if f['success']])
            t0_guess = np.mean([f['parameters']['t0'] for f in sample_fits if f['success']])
            
            # For each coordinate, use initial guesses based on first/last points
            p0 = [k_guess, t0_guess]
            for i in range(n_coords):
                p0.append(self.intensity[0, i])  # I_base guess
                p0.append(self.intensity[-1, i])  # I_prod guess
        
        # Prepare bounds
        if bounds is None:
            lower = [0, self.time[0] - (self.time[-1]-self.time[0])]  # k, t0 lower
            upper = [np.inf, self.time[-1]]  # k, t0 upper
            
            # Add bounds for each coordinate's I_base and I_prod
            for i in range(n_coords):
                lower.extend([0, 0])  # I_base_i, I_prod_i lower
                upper.extend([np.inf, np.inf])  # I_base_i, I_prod_i upper
        else:
            lower = bounds.get('lower', [])
            upper = bounds.get('upper', [])
        
        # Perform global fit
        try:
            popt, pcov = curve_fit(global_model, 
                                  np.column_stack([t_flat, coord_flat]),
                                  y_flat,
                                  p0=p0,
                                  bounds=(lower, upper))
            
            # Parse results
            results = {
                'success': True,
                'shared_parameters': {},
                'coordinate_parameters': []
            }
            
            if len(shared_params) == 2:
                results['shared_parameters'] = {
                    'k': popt[0],
                    'k_err': np.sqrt(pcov[0,0]) if pcov is not None else 0,
                    't0': popt[1],
                    't0_err': np.sqrt(pcov[1,1]) if pcov is not None and len(pcov) > 1 else 0
                }
                
                # Extract coordinate-specific parameters
                for i in range(n_coords):
                    base_idx = 2 + 2*i
                    prod_idx = base_idx + 1
                    results['coordinate_parameters'].append({
                        'coord_value': self.coord[i],
                        'I_base': popt[base_idx],
                        'I_base_err': np.sqrt(pcov[base_idx, base_idx]) if pcov is not None else 0,
                        'I_prod': popt[prod_idx],
                        'I_prod_err': np.sqrt(pcov[prod_idx, prod_idx]) if pcov is not None else 0
                    })
            
            # Calculate fitted curves
            fitted_flat = global_model(np.column_stack([t_flat, coord_flat]), *popt)
            results['fitted_intensity'] = fitted_flat.reshape(self.n_times, self.n_coords)
            results['residuals'] = (y_flat - fitted_flat).reshape(self.n_times, self.n_coords)
            
            return results
            
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def plot_fit(self, coord_idx: int, fit_result: Dict, 
                 save_path: Optional[str] = None):
        """Plot fit results for a single coordinate"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), 
                                       gridspec_kw={'height_ratios': [3, 1]})
        
        # Data and fit
        ax1.scatter(self.time, self.intensity[:, coord_idx], 
                   label='Data', color='blue', s=20)
        ax1.plot(self.time, fit_result['fitted_curve'], 
                label='Fit', color='red', linewidth=2)
        
        # Add parameter text
        params = fit_result['parameters']
        param_text = (f"I_base = {params['I_base']:.2f} ± {params['I_base_err']:.2f}\n"
                     f"I_prod = {params['I_prod']:.2f} ± {params['I_prod_err']:.2f}\n"
                     f"k = {params['k']:.3f} ± {params['k_err']:.3f}\n"
                     f"t0 = {params['t0']:.2f} ± {params['t0_err']:.2f}\n"
                     f"R² = {fit_result['fit_quality']['r_squared']:.3f}")
        ax1.text(0.02, 0.98, param_text, transform=ax1.transAxes,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        ax1.set_ylabel('Intensity')
        ax1.set_title(f'Coordinate = {self.coord[coord_idx]:.3f}')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Residuals
        ax2.scatter(self.time, fit_result['residuals'], color='green', s=15)
        ax2.axhline(y=0, color='red', linestyle='--', linewidth=1)
        ax2.set_xlabel('Time')
        ax2.set_ylabel('Residuals')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_global_fit(self, global_result: Dict, 
                        n_cols: int = 4,
                        save_path: Optional[str] = None):
        """Plot global fit results for all coordinates"""
        if not global_result['success']:
            print("Global fit failed")
            return
        
        n_coords = self.n_coords
        n_rows = (n_coords + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 3*n_rows))
        axes = axes.flatten() if n_rows * n_cols > 1 else [axes]
        
        for i in range(n_coords):
            ax = axes[i]
            
            # Data
            ax.scatter(self.time, self.intensity[:, i], 
                      label='Data', color='blue', s=10, alpha=0.6)
            
            # Fit
            ax.plot(self.time, global_result['fitted_intensity'][:, i],
                   label='Fit', color='red', linewidth=2)
            
            ax.set_title(f'Coord = {self.coord[i]:.3f}')
            if i % n_cols == 0:
                ax.set_ylabel('Intensity')
            if i >= n_coords - n_cols:
                ax.set_xlabel('Time')
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for j in range(n_coords, len(axes)):
            axes[j].set_visible(False)
        
        # Add shared parameters info
        shared = global_result.get('shared_parameters', {})
        if shared:
            fig.suptitle(f"Global Fit: k = {shared['k']:.3f} ± {shared['k_err']:.3f}, "
                        f"t0 = {shared['t0']:.2f} ± {shared['t0_err']:.2f}",
                        y=1.02)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

# Example usage
if __name__ == "__main__":
    # Generate synthetic test data
    np.random.seed(42)
    
    # Create time points (ordered before reaction start to finish)
    time = np.linspace(-10, 100, 50)  # Negative times possible
    
    # Create coordinates (e.g., energy, q, wavelength)
    coords = np.linspace(0, 10, 20)
    
    # True parameters for simulation
    true_k = 0.05
    true_t0 = 5.0
    
    # Generate synthetic intensities
    intensities = np.zeros((len(time), len(coords)))
    
    for i, coord in enumerate(coords):
        # Make I_base and I_prod vary with coordinate
        I_base = 10 + 2 * np.sin(coord)
        I_prod = 5 + 3 * np.cos(coord)
        
        # Apply model
        t_shifted = np.maximum(time - true_t0, 0)
        exp_factor = np.exp(-true_k * t_shifted)
        intensities[:, i] = I_base * exp_factor + I_prod * (1 - exp_factor)
        
        # Add noise
        intensities[:, i] += np.random.normal(0, 0.2, len(time))
    
    # Create fitter instance
    fitter = KineticFitter(time, intensities, coords)
    
    # Fit a single coordinate
    result = fitter.fit_coordinate(coord_idx=5)
    if result['success']:
        fitter.plot_fit(5, result)
    
    # Perform global fit (more robust)
    global_result = fitter.global_fit(shared_params=['k', 't0'])
    if global_result['success']:
        fitter.plot_global_fit(global_result)

class KineticFitterG:
    def __init__(self, time, coords, data):
        self.time = np.array(time)
        self.coords = np.array(coords)
        self.data = np.array(data) # Shape (times, coords)
        self.best_params = None

    def _dpop_dt(self, t, t0, k, pop):
        """
        Calculate the differential of pop at time
        A -> B
        """
        pop_a, pop_b = pop

        # Reaction occurs after t0
        if t < t0:
            return[0.0, 0.0]
        
        dpop_a_dt = -k * pop_a
        dpop_b_dt = k * pop_a

        return [dpop_a_dt, dpop_b_dt]

    def _model_func(self, t, t0, k, Ia, Ib):
        """Internal model logic for population evolution."""

        t_col = t[:, np.newaxis]
        # Heaviside step: 0 before t0, 1 after
        mask = (t_col >= t0).astype(float)
        
        # Populations
        pop_a = (1 - mask) + mask * np.exp(-k * (t_col - t0))
        pop_b = mask * (1 - np.exp(-k * (t_col - t0)))

        '''t_span = (np.min(t), np.max(t))
        y0 = [1.0, 0.0]

        sol = solve_ivp(
            fun = lambda t, y : self._dpop_dt(t, t0, k, y),
            t_span = t_span,
            y0 = y0,
            t_eval = t,
            method = 'RK45'
        )
        
        pop_a = sol.y[0]
        pop_b = sol.y[1]'''

        return (pop_a * Ia) + (pop_b * Ib)
    
    def _model_func3(self, t, t0, k1, k2, Ia, Ib, Ic):
        """Internal model logic for 3-component population evolution (A->B->C)."""
        t_col = t[:, np.newaxis]
        # Heaviside step: 0 before t0, 1 after
        mask = (t_col >= t0).astype(float)
        # 时间差（仅t≥t0时有意义）
        dt = t_col - t0
        
        # 初始化布居数（t<t0时的初始状态）
        pop_a = 1 - mask  # t<t0时pop_a=1，t≥t0时先置0，后续叠加解析解
        pop_b = np.zeros_like(t_col)
        pop_c = np.zeros_like(t_col)
        
        # 仅对t≥t0的区域计算三组分动力学解析解
        if k1 != k2:  # 避免分母为0的情况
            # A的布居数（t≥t0）
            pop_a += mask * np.exp(-k1 * dt)
            # B的布居数（t≥t0）
            pop_b += mask * (k1 / (k2 - k1)) * (np.exp(-k1 * dt) - np.exp(-k2 * dt))
            # C的布居数（t≥t0）
            pop_c += mask * (1 - (k2 / (k2 - k1)) * np.exp(-k1 * dt) + (k1 / (k2 - k1)) * np.exp(-k2 * dt))
        else:
            # 特殊情况：k1=k2时的解析解（避免除零）
            pop_a += mask * np.exp(-k1 * dt)
            pop_b += mask * k1 * dt * np.exp(-k1 * dt)
            pop_c += mask * (1 - (1 + k1 * dt) * np.exp(-k1 * dt))
        
        # 计算最终的强度加权结果
        return (pop_a * Ia) + (pop_b * Ib) + (pop_c * Ic)

    def fit(self, t0_guess, k_guess):
        """
        Fits the model to the data. 
        Estimates Ia from t < t0 and Ib from the last time point.
        """
        # Initial spectral guesses
        ia_guess = np.mean(self.data[self.time < t0_guess], axis=0)
        ib_guess = self.data[-1, :]
        
        # Flatten parameters for the optimizer: [t0, k, ...Ia..., ...Ib...]
        initial_guess = np.concatenate(([t0_guess, k_guess], ia_guess, ib_guess))

        def objective(p):
            t0, k = p[0], p[1]
            Ia = p[2 : 2 + len(self.coords)]
            Ib = p[2 + len(self.coords) :]
            
            residual = self.data - self._model_func(self.time, t0, k, Ia, Ib)
            return residual.flatten()

        # Run Levenberg-Marquardt or similar
        res = least_squares(objective, initial_guess)
        
        # Unpack results
        self.best_params = {
            't0': res.x[0],
            'k': res.x[1],
            'Ia': res.x[2 : 2 + len(self.coords)],
            'Ib': res.x[2 + len(self.coords) :]
        }
        return self.best_params
    
    def fit3(self, t0_guess, k1_guess, k2_guess):
        """
        Fits the model to the data. 
        Estimates Ia from t < t0 and Ib from the last time point.
        """
        # Initial spectral guesses
        ia_guess = np.mean(self.data[self.time < t0_guess], axis=0)
        ib_guess = self.data[-1, :]
        ic_guess = self.data[-1, :]
        
        # Flatten parameters for the optimizer: [t0, k, ...Ia..., ...Ib...]
        initial_guess = np.concatenate(([t0_guess, k1_guess, k2_guess], ia_guess, ib_guess, ic_guess))

        def objective(p):
            t0, k1, k2 = p[0], p[1], p[2]
            Ia = p[3 : 3 + len(self.coords)]
            Ib = p[3 + len(self.coords) : 3 + 2 * len(self.coords)]
            Ic = p[3 + 2 * len(self.coords) :]
            
            residual = self.data - self._model_func3(self.time, t0, k1, k2, Ia, Ib, Ic)
            return residual.flatten()

        # Run Levenberg-Marquardt or similar
        res = least_squares(objective, initial_guess)
        
        # Unpack results
        self.best_params = {
            't0': res.x[0],
            'k1': res.x[1],
            'k2': res.x[2],
            'Ia': res.x[3 : 3 + len(self.coords)],
            'Ib': res.x[3 + len(self.coords) : 3 + 2 * len(self.coords)],
            'Ic': res.x[3 + 2 * len(self.coords) :]
        }
        return self.best_params

    def get_fit_and_residuals(self):
        """Returns (fitted_data, residuals) both shaped (times, coords)"""
        if self.best_params is None:
            raise ValueError("You must run .fit() before extracting results.")
        
        fitted = self._model_func(self.time, **self.best_params)
        residuals = self.data - fitted
        return fitted, residuals
    
    def get_fit_and_residuals3(self):
        """Returns (fitted_data, residuals) both shaped (times, coords)"""
        if self.best_params is None:
            raise ValueError("You must run .fit() before extracting results.")
        
        fitted = self._model_func3(self.time, **self.best_params)
        residuals = self.data - fitted
        return fitted, residuals

