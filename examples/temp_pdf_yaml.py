import sys
import os
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.io.pdf_statistics_to_yaml import convert_pdf_directory_to_yaml
from src.postprocess.Iatom import ScatteringLoader

results = convert_pdf_directory_to_yaml(
    filtered_gmm_path=r"C:\Users\ab177\Desktop\diffraction_results\ls58CCL4\analysis_logic_test\filteredGMM",
    output_yaml_path=r"C:\Users\ab177\Desktop\diffraction_results\ls58CCL4\analysis_logic_test\stats\pdf_statistics.yaml",
    path_dcs=r'C:\Users\ab177\Desktop\Cipher\3.7MeV\3.7MeV/',
    table_path=r'C:\Users\ab177\Desktop\Cipher\3.7MeV\3.7MeV\Periodic_Table.csv',
    xps0=177.6125,
    scattering_loader_class=ScatteringLoader,
    r_max=10.0,
    n_r_points=200,
    damping=0.04,
    s_min_filter=0.6
)