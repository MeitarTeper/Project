import importlib
import os

import numpy as np

# import MEAFeatureExtract, inspect
# print("Loaded MEAFeatureExtract from:", MEAFeatureExtract.__file__)
# print("Has class?", hasattr(MEAFeatureExtract, "MEAFeatureExtract"))
# print("Members:", [m for m in dir(MEAFeatureExtract) if "Feature" in m or "MEA" in m])
# MEAFeatureExtract = importlib.reload(MEAFeatureExtract)

# import importlib, inspect, sys
import MEAFeatureExtract

# # Force a fresh import and re-run the file
# MEAFeatureExtract = importlib.reload(MEAFeatureExtract)

# print("Loaded from:", MEAFeatureExtract.__file__)
# print("Module dict keys:", [k for k in MEAFeatureExtract.__dict__.keys() if not k.startswith("__")])

# # See the *actual* source Python is executing
# print("\n----- BEGIN SOURCE -----")
# print(inspect.getsource(MEAFeatureExtract))
# print("-----  END SOURCE  -----")

# print("origin:", MEAFeatureExtract.__file__)
# print("is_dir?:", os.path.isdir(MEAFeatureExtract.__file__))


import json
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

class data:
    def __init__(self, data_dir) -> None:
        self.data_dir = data_dir
        #self.features_full_list = []
        self.load_files_get_features()

    def load_files_get_features(self):
        # Every file is saved in the following directory: output\{sample_rate}\{w_oMNPs\withMNPs}\3d_data_table.np
        for is_nmp_folder in os.listdir(self.data_dir):
            if is_nmp_folder == 'withMNPs':
                is_nmp = 1   # Label 1 for withMNPs
            elif is_nmp_folder == 'w_oMNPs':
                is_nmp = 0   # Label 1 for withMNPs
            else:
                print("*********************** ERROR UNKNOWN FOLDER NAME IN CURRENT FOLDER ********************")
                raise ValueError("Unknown foldername in directory")
            
            is_mnp_dir = os.path.join(self.data_dir, is_nmp_folder)
            for sample_rate_folder in os.listdir(is_mnp_dir):
                sample_rate = int(sample_rate_folder)*1000
                spec_rate_dir = os.path.join(is_mnp_dir, sample_rate_folder)

                for filename in os.listdir(spec_rate_dir):
                    if filename.endswith('.npy'):
                        file_path = os.path.join(spec_rate_dir, filename)
                        sample = np.load(file_path)
                        print(f"get features from: {file_path}")
                        features = MEAFeatureExtract.MEAFeatureExtract(sample, sample_rate, is_nmp)
                        features_list = features.Get_Features(sample)
                        
                        # I added this
                        self.save_features_to_json(file_path, features_list)


    def save_features_to_json(self, path, features):
        base = os.path.splitext(path)[0]
        out_path = base + "-features.json"
        with open(out_path, "w", encoding="utf-8") as f:
                        json.dump(features, f)
        print(f"saved features → {out_path}")

if __name__ == "__main__":
    """
    This will load all the .npy files in the output folder, extract features and save them to json files
    """
    # data_dir = './src/output'
    # data_obj = data(data_dir)
    data_dir = PROJECT_ROOT / 'output'
    data_obj = data(str(data_dir))