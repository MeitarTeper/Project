import numpy as np
import ElectrodeFeatureExtract
import HelperServices
#import main


class MEAFeatureExtract:
    def __init__(self, data_3d_table, sample_rate, tag) -> None:
        self.data_3d_table = data_3d_table
        self.sample_rate = sample_rate
        self.tag = tag
        self.all_electrodes_features = []
        # self.full_spike_map = np.zeros([12, 12], dtype=float)
    
    def Get_Features(self, sample):
        # Find all cells in the array that represent electrodes
        ids = np.empty((12, 12), dtype=object)
        for i in range(12):
            for j in range(12):
                # Convert number to uppercase character (A-H) or 'J' for index 8
                ids[i, j] = chr(j + 65) + str(i + 1) if j < 8 else chr(j + 66) + str(i + 1)
        # Create a boolean mask to check if IDs are in channels_dict.values()
        mask = np.isin(ids, list(HelperServices.channels_dict.values()))
        # Get the indices where the mask is True
        indices = np.where(mask)

        # Get samples from sample array, and extract features
        for idx, (i, j) in enumerate(zip(*indices)):
            new_electrode = ElectrodeFeatureExtract.ElectrodeFeatureExtract(vector_sample=sample[i][j], CellNum=HelperServices.get_ch_from_id(ids[i, j]), sample_rate=self.sample_rate)
            if new_electrode.IsActive:
                electrode_features = new_electrode.get_electrode_features()
                #self.all_electrodes_features.append((electrode_features, self.tag, Utils.get_ch_from_id(ids[i, j])))
                #self.all_electrodes_features.append({"Features": electrode_features, "Electrode": self.tag, "Channel": self.get_ch_from_id(ids[i, j]), "sample": sample[i][j].tolist()})
                self.all_electrodes_features.append({"Features": electrode_features, "Electrode": self.tag, "Channel": HelperServices.get_ch_from_id(ids[i, j])})
                ################################# I added this for checking with Dafna #################################
        #print(self.all_electrodes_features)
        return self.all_electrodes_features
    

    
    