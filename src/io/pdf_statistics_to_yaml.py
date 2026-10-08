"""
PDF Statistics to YAML Converter

This module converts diffraction data from parquet files to PDF (Pair Distribution Function)
and saves statistics (mean, std, sem) in YAML format compatible with yaml_import.py.

Reference: convert_shots_to_pdf function from ccl4_bootstrap_pdf.ipynb
No bootstrap is used - direct statistics are calculated.
"""

import os
import glob
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Callable
from dataclasses import dataclass


@dataclass
class PDFStatisticsResult:
    """Container for PDF statistics results"""
    time: float                    # Time in picoseconds
    xps: float                     # XPS value
    r_values: np.ndarray           # r values (Å)
    mean_pdf: np.ndarray           # Mean PDF values
    std_pdf: np.ndarray            # Standard deviation of PDF
    sem_pdf: np.ndarray            # Standard error of the mean
    n_shots: int                   # Number of shots
    source_file: str               # Source parquet filename


class PDFStatisticsConverter:
    """
    Converts diffraction data from parquet files to PDF statistics
    and saves in YAML format compatible with yaml_import.py.
    """
    
    def __init__(
        self,
        path_dcs: str,
        table_path: str,
        xps0: float,
        radial_step: float = 0.024,
        r_max: float = 10.0,
        n_r_points: int = 200,
        damping: float = 0.04,
        s_min_filter: float = 0.5,
        scattering_loader_class: Optional[Callable] = None
    ):
        """
        Initialize the PDF statistics converter.
        
        Parameters
        ----------
        path_dcs : str
            Path to atomic scattering data directory
        table_path : str
            Path to Periodic_Table.csv
        xps0 : float
            Reference XPS value for time conversion
        radial_step : float
            Radial step size in Angstroms
        r_max : float
            Maximum r value for PDF (Angstroms)
        n_r_points : int
            Number of r points for PDF output
        damping : float
            Lorch damping factor
        s_min_filter : float
            Filter s values below this threshold
        scattering_loader_class : Callable, optional
            Class for loading scattering data (e.g., ScatteringLoader from Iatom)
        """
        self.path_dcs = path_dcs
        self.table_path = table_path
        self.xps0 = xps0
        self.radial_step = radial_step
        self.r_values = np.linspace(0, r_max, n_r_points)
        self.damping = damping
        self.s_min_filter = s_min_filter
        self.SPEED_OF_LIGHT = 299792458  # m/s
        
        # Load atomic scattering data if loader class provided
        self.I_atomic = None
        self.s_values_filtered = None
        if scattering_loader_class is not None:
            self._load_atomic_scattering(scattering_loader_class)
    
    def _load_atomic_scattering(self, scattering_loader_class: Callable):
        """Load and prepare atomic scattering data"""
        Iatload = scattering_loader_class(self.path_dcs, self.table_path)
        
        # Create dummy s values for initial loading
        # Full s values will be obtained from first parquet file
        s_dummy = np.linspace(0, 20, 1000)
        mask_dummy = s_dummy >= self.s_min_filter
        s_dummy_filtered = s_dummy[mask_dummy]
        
        # Load interpolated scattering intensities
        # CCl4: 1 Carbon (Z=6), 4 Chlorine (Z=17)
        # Idict indices: 5 for Carbon (Z=6), 16 for Chlorine (Z=17)
        Idict = Iatload.import_dcs_interpolated(18, 3.7, s_dummy_filtered)
        self.I_atomic_dict = Idict
        
    def _prepare_atomic_scattering(self, s_values: np.ndarray):
        """Prepare atomic scattering intensity for given s values"""
        from scipy.interpolate import interp1d
        
        # Create dummy s values matching the original loading
        s_dummy = np.linspace(0, 20, 1000)
        mask_dummy = s_dummy >= self.s_min_filter
        s_dummy_filtered = s_dummy[mask_dummy]
        
        # Calculate total atomic scattering intensity: I_C + 4 * I_Cl
        I_atomic_dummy = (
            self.I_atomic_dict[5] * self.I_atomic_dict[5] + 
            4 * self.I_atomic_dict[16] * self.I_atomic_dict[16]
        )
        
        # Interpolate to match s_values
        interp_func = interp1d(
            s_dummy_filtered, 
            I_atomic_dummy, 
            kind='linear', 
            bounds_error=False, 
            fill_value='extrapolate'
        )
        
        return interp_func(s_values)
    
    def xps_to_time(self, xps_value: float) -> float:
        """Convert XPS value to time in picoseconds."""
        return (self.xps0 - xps_value) / (self.SPEED_OF_LIGHT * 0.5e-9)
    
    def load_parquet_file(self, filepath: str) -> Tuple[pd.DataFrame, List[str], np.ndarray]:
        """
        Load a parquet file and extract radial bin data.
        
        Returns
        -------
        df : DataFrame
            DataFrame with radial_bin columns
        radial_cols : List[str]
            List of radial bin column names
        radial_distances : np.ndarray
            Array of radial distances (s values)
        """
        df = pd.read_parquet(filepath)
        
        # Find all radial_bin columns
        radial_cols = [col for col in df.columns if col.startswith('radial_bin_')]
        radial_cols = sorted(radial_cols, key=lambda x: int(x.split('_')[-1]))
        
        # Calculate radial distances from column names
        bin_indices = [int(col.split('_')[-1]) for col in radial_cols]
        radial_distances = np.array(bin_indices) * self.radial_step
        
        return df, radial_cols, radial_distances
    
    def convert_single_shot_to_pdf(
        self,
        intensity_shot: np.ndarray,
        s_values: np.ndarray,
        I_atomic: np.ndarray
    ) -> np.ndarray:
        """
        Convert a single shot's intensity to PDF.
        
        Parameters
        ----------
        intensity_shot : np.ndarray
            1D array of intensities at s_values
        s_values : np.ndarray
            Array of s values (radial distances)
        I_atomic : np.ndarray
            Array of atomic scattering intensities
        
        Returns
        -------
        p_r : np.ndarray
            PDF values at r_values
        """
        s = np.array(s_values)
        I_mol = np.array(intensity_shot)
        I_at = np.array(I_atomic)
        r = self.r_values
        
        # 1. Calculate sM(s) = s * (I_mol / I_at)
        sm_s = s * (I_mol / (I_at + 1e-15))
        
        # 2. Prepare the integrand with damping
        integrand_base = sm_s * np.exp(-self.damping * (s**2))
        
        # 3. Sine Transform
        sin_matrix = np.sin(np.outer(s, r))
        full_integrand = integrand_base[:, np.newaxis] * sin_matrix
        
        # 4. Numerical Integration
        integral_results = np.trapezoid(full_integrand, s, axis=0)
        
        # 5. Final P(r) calculation (multiply by leading r)
        p_r = - r * integral_results
        
        return p_r
    
    def convert_shots_to_pdf(
        self,
        radial_data: np.ndarray,
        s_values: np.ndarray,
        I_atomic: np.ndarray
    ) -> np.ndarray:
        """
        Convert multiple shots to PDFs.
        
        Parameters
        ----------
        radial_data : np.ndarray
            2D array (n_shots x n_s_values)
        s_values : np.ndarray
            Array of s values
        I_atomic : np.ndarray
            Array of atomic scattering intensities
        
        Returns
        -------
        pdf_data : np.ndarray
            2D array (n_shots x n_r_values)
        """
        n_shots = radial_data.shape[0]
        n_r = len(self.r_values)
        pdf_data = np.zeros((n_shots, n_r))
        
        for i in range(n_shots):
            pdf_data[i] = self.convert_single_shot_to_pdf(
                radial_data[i], s_values, I_atomic
            )
        
        return pdf_data
    
    def calculate_statistics(self, pdf_data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calculate direct statistics (mean, std, sem) for PDF data.
        No bootstrap - direct calculation from all shots.
        
        Parameters
        ----------
        pdf_data : np.ndarray
            2D array (n_shots x n_r_values)
        
        Returns
        -------
        mean : np.ndarray
            Mean at each r
        std : np.ndarray
            Standard deviation at each r
        sem : np.ndarray
            Standard error of the mean at each r
        """
        mean = np.mean(pdf_data, axis=0)
        std = np.std(pdf_data, axis=0, ddof=1)
        sem = std / np.sqrt(pdf_data.shape[0])
        
        return mean, std, sem
    
    def process_parquet_file(self, filepath: str) -> PDFStatisticsResult:
        """
        Process a single parquet file and return PDF statistics.
        
        Parameters
        ----------
        filepath : str
            Path to parquet file
        
        Returns
        -------
        result : PDFStatisticsResult
            PDF statistics result
        """
        # Load parquet file
        df, radial_cols, s_values_full = self.load_parquet_file(filepath)
        
        # Filter to s >= s_min_filter
        mask = s_values_full >= self.s_min_filter
        radial_cols_filtered = [col for col, m in zip(radial_cols, mask) if m]
        s_values_filtered = s_values_full[mask]
        
        # Prepare atomic scattering intensity
        I_atomic = self._prepare_atomic_scattering(s_values_filtered)
        
        # Extract radial data as 2D array (n_shots x n_radial_points)
        radial_data = df[radial_cols_filtered].values
        n_shots = radial_data.shape[0]
        
        # Convert shots to PDF
        pdf_shots = self.convert_shots_to_pdf(
            radial_data,
            s_values_filtered,
            I_atomic
        )
        
        # Calculate direct statistics (no bootstrap)
        mean_pdf, std_pdf, sem_pdf = self.calculate_statistics(pdf_shots)
        
        # Extract XPS value from filename
        filename = os.path.basename(filepath)
        xps_str = filename.replace('auto_filtered_xps_', '').replace('.parquet', '')
        xps_value = float(xps_str)
        time_ps = self.xps_to_time(xps_value)
        
        return PDFStatisticsResult(
            time=time_ps,
            xps=xps_value,
            r_values=self.r_values.copy(),
            mean_pdf=mean_pdf,
            std_pdf=std_pdf,
            sem_pdf=sem_pdf,
            n_shots=n_shots,
            source_file=filename
        )
    
    def process_directory(
        self,
        filtered_gmm_path: str,
        output_yaml_path: str,
        file_pattern: str = "auto_filtered_xps_*.parquet"
    ) -> List[PDFStatisticsResult]:
        """
        Process all parquet files in a directory and save to YAML.
        
        Parameters
        ----------
        filtered_gmm_path : str
            Path to directory containing parquet files
        output_yaml_path : str
            Path for output YAML file
        file_pattern : str
            Glob pattern for parquet files
        
        Returns
        -------
        results : List[PDFStatisticsResult]
            List of results for all processed files
        """
        # Find all parquet files
        parquet_files = sorted(glob.glob(os.path.join(filtered_gmm_path, file_pattern)))
        print(f"Found {len(parquet_files)} parquet files")
        
        if len(parquet_files) == 0:
            raise ValueError(f"No parquet files found in {filtered_gmm_path} with pattern {file_pattern}")
        
        # Load first file to initialize atomic scattering
        df_test, radial_cols, s_values = self.load_parquet_file(parquet_files[0])
        mask = s_values >= self.s_min_filter
        s_values_filtered = s_values[mask]
        
        # Prepare atomic scattering for the actual s values
        if self.I_atomic_dict is not None:
            I_atomic_test = self._prepare_atomic_scattering(s_values_filtered)
            print(f"Atomic scattering intensity prepared")
            print(f"I_atomic range: {I_atomic_test.min():.3f} to {I_atomic_test.max():.3f}")
        
        # Process all files
        results = []
        for filepath in parquet_files:
            result = self.process_parquet_file(filepath)
            results.append(result)
            print(f"Time {result.time:+.3f} ps: {result.n_shots} shots -> SEM mean: {result.sem_pdf.mean():.6f}")
        
        # Sort by time
        results.sort(key=lambda x: x.time)
        
        # Save to YAML
        self.save_to_yaml(results, output_yaml_path)
        
        print(f"\nProcessed {len(results)} time points")
        print(f"Results saved to {output_yaml_path}")
        
        return results
    
    def save_to_yaml(self, results: List[PDFStatisticsResult], yaml_path: str):
        """
        Save PDF statistics to YAML format compatible with yaml_import.py.
        
        The format follows:
        xps_XXX.XXXXX:
          metadata:
            sample_count: ...
            source_file: ...
            xps_value: ...
          statistics:
            avg: [float, float, ...]
            sem: [float, float, ...]
            std: [float, float, ...]
        
        Parameters
        ----------
        results : List[PDFStatisticsResult]
            List of PDF statistics results
        yaml_path : str
            Path for output YAML file
        """
        yaml_dict = {}
        
        for result in results:
            # Create xps key (format: xps_177.03020)
            xps_key = f"xps_{result.xps:.5f}"
            
            # Build metadata
            metadata = {
                "sample_count": result.n_shots,
                "source_file": result.source_file,
                "xps_value": float(result.xps)
            }
            
            # Build statistics
            # Note: We use r_values as the "x" positions (like x_pos in yaml_import)
            statistics = {
                "avg": [float(v) for v in result.mean_pdf],
                "sem": [float(v) for v in result.sem_pdf],
                "std": [float(v) for v in result.std_pdf]
            }
            
            yaml_dict[xps_key] = {
                "metadata": metadata,
                "statistics": statistics
            }
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(os.path.abspath(yaml_path)), exist_ok=True)
        
        # Write to YAML file
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(yaml_dict, f, default_flow_style=False, allow_unicode=True, sort_keys=False)


def convert_pdf_directory_to_yaml(
    filtered_gmm_path: str,
    output_yaml_path: str,
    path_dcs: str,
    table_path: str,
    xps0: float,
    scattering_loader_class: Optional[Callable] = None,
    radial_step: float = 0.024,
    r_max: float = 10.0,
    n_r_points: int = 200,
    damping: float = 0.04,
    s_min_filter: float = 0.5,
    file_pattern: str = "auto_filtered_xps_*.parquet"
) -> List[PDFStatisticsResult]:
    """
    Convenience function to convert a directory of parquet files to PDF statistics YAML.
    
    Parameters
    ----------
    filtered_gmm_path : str
        Path to directory containing parquet files
    output_yaml_path : str
        Path for output YAML file
    path_dcs : str
        Path to atomic scattering data directory
    table_path : str
        Path to Periodic_Table.csv
    xps0 : float
        Reference XPS value for time conversion
    scattering_loader_class : Callable, optional
        Class for loading scattering data (e.g., ScatteringLoader from Iatom)
    radial_step : float
        Radial step size in Angstroms
    r_max : float
        Maximum r value for PDF (Angstroms)
    n_r_points : int
        Number of r points for PDF output
    damping : float
        Lorch damping factor
    s_min_filter : float
        Filter s values below this threshold
    file_pattern : str
        Glob pattern for parquet files
    
    Returns
    -------
    results : List[PDFStatisticsResult]
        List of results for all processed files
    
    Example
    -------
    >>> from src.io.pdf_statistics_to_yaml import convert_pdf_directory_to_yaml
    >>> from src.utils.Iatom import ScatteringLoader
    >>> 
    >>> results = convert_pdf_directory_to_yaml(
    ...     filtered_gmm_path=r"C:\\path\\to\\filteredGMM",
    ...     output_yaml_path=r"C:\\path\\to\\output\\pdf_statistics.yaml",
    ...     path_dcs=r"C:\\path\\to\\scattering\\data",
    ...     table_path=r"C:\\path\\to\\Periodic_Table.csv",
    ...     xps0=177.6125,
    ...     scattering_loader_class=ScatteringLoader
    ... )
    """
    converter = PDFStatisticsConverter(
        path_dcs=path_dcs,
        table_path=table_path,
        xps0=xps0,
        radial_step=radial_step,
        r_max=r_max,
        n_r_points=n_r_points,
        damping=damping,
        s_min_filter=s_min_filter,
        scattering_loader_class=scattering_loader_class
    )
    
    return converter.process_directory(
        filtered_gmm_path=filtered_gmm_path,
        output_yaml_path=output_yaml_path,
        file_pattern=file_pattern
    )


# ──────────────────────────────────────────────────────────────────────────────
# Example usage:
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Example configuration
    config = {
        "filtered_gmm_path": r"C:\Users\ab177\Desktop\diffraction_results\ls58CCL4\analysis_logic_test\filteredGMM",
        "output_yaml_path": r"C:\Users\ab177\Desktop\diffraction_results\ls58CCL4\analysis_logic_test\stats\pdf_statistics.yaml",
        "path_dcs": r'C:\Users\ab177\Desktop\Cipher\3.7MeV\3.7MeV',
        "table_path": r'C:\Users\ab177\Desktop\Cipher\3.7MeV\3.7MeV\Periodic_Table.csv',
        "xps0": 177.6125
    }
    
    print("PDF Statistics Converter Example")
    print("=================================")
    print("To use this module, import and call convert_pdf_directory_to_yaml()")
    print()
    print("Example:")
    print("--------")
    print("""
from src.io.pdf_statistics_to_yaml import convert_pdf_directory_to_yaml
from src.utils.Iatom import ScatteringLoader

results = convert_pdf_directory_to_yaml(
    filtered_gmm_path=r"C:\\path\\to\\filteredGMM",
    output_yaml_path=r"C:\\path\\to\\output\\pdf_statistics.yaml",
    path_dcs=r"C:\\path\\to\\scattering\\data",
    table_path=r"C:\\path\\to\\Periodic_Table.csv",
    xps0=177.6125,
    scattering_loader_class=ScatteringLoader,
    r_max=10.0,
    n_r_points=200,
    damping=0.04,
    s_min_filter=0.5
)
""")
