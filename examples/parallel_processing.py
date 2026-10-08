import sys
import os
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from pathlib import Path
from src.processor.expdir_processor import DirectoryProcessor

Expdata_folder = Path(r"Z:\20260926\1_Decane-CCl4_longdelay1_IR70deg\First_AndorEMCCD")
Result_folder = Path(r"C:\Users\ab177\Desktop\diffraction_results\260926")

# Initialize DirectoryProcessor
processor = DirectoryProcessor(
    result_directory=Result_folder,
    data_directory=Expdata_folder,
    xps_grouping_param='267.8092775	267.659422	267.0450145	267.0300289	267.0150434	267.0000578	266.9850723\
        	266.9551012	266.9101445	266.8352168	266.760289	266.6104335	266.460578	266.3107225	266.0110115\
            265.561445	264.8121675	264.06289	262.564335	259.567225	256.570115	252.07445\
            244.581675	237.0889	222.10335	207.1178	192.13225',  
            # str of xps values copied from data_acquisition_logfile.
    xray_removal_param=[15, 0.7],  # [beam_threshold, expansion_threshold_ratio]
    center_fitting_param=[100, 200, 467, 484],  # [inner_radius, outer_radius, center_x, center_y]
    azimuthal_avg_param=[720, 720],  # [radius, num_bins]
    background_directory="default",
    data_mask_directory="default"
)

#REMEMBER TO CHANGE THE FOLDER DIRECTORY!!!
#REMEMBER TO CHANGE THE FOLDER DIRECTORY!!!
#REMEMBER TO CHANGE THE FOLDER DIRECTORY!!!

# Process sequentially
#processor.process_in_sequence("analysis_in_sequence")

# Or process in parallel
processor.process_in_parallel(max_workers=8, analyze_no="analysis_logic_test")

# Load existing configuration
#processor.load_config("analysis_001")

#.\venv\Scripts\Activate
# git config --global user.email "xsr23@mails.tsinghua.edu.cn"
# git config --global user.name "Theory"

#2026-01-13 14:51:43,591 - ERROR - Failed to process E:\20251005\day2_61deg_longscan3\fist_AndorEMCCD\AndorEMCCD-1070_xps173.185000_scan7_labtime13-47-46p573931.tiff: index can't contain negative values