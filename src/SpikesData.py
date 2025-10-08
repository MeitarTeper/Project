import os
import numpy as np

class SpikesData:
    """
    A class to represent and process spike train data from multiple electrodes.
    Attributes:
    -----------
    features_full_list : list
        A list of dictionaries containing features for each electrode.
    spike_train_dict : dict
        A dictionary where keys are channel numbers and values are spike train arrays.
    spikes_dict : dict
        A dictionary where keys are channel numbers and values are lists of spike times in milliseconds.
    num_electrodes : int
        The number of electrodes (channels) in the dataset.
    Methods:
    --------
    __init__(features_full_list) -> None:
        Initializes the SpikesData object with the provided features list.
    get_spike_train(spikes, length=120000):
        Converts a list of spike times into a binary spike train array of given length.
    get_spike_train_data():
        Processes the features list to populate the spike_train_dict and spikes_dict attributes.
    """
    def __init__(self, features_full_list) -> None:
        self.features_full_list = features_full_list
        self.spike_train_dict = {}
        self.spikes_dict = {}
        self.num_electrodes = len(self.features_full_list)
        self.get_spike_train_data()


    def get_spike_train(self, spikes, length=120000):
        train = np.zeros(length)
        train[spikes] = 1
        return train

    def get_spike_train_data(self):
        for feature in self.features_full_list:
            channel = feature["Channel"]
            spikes = feature["Features"]["Spikes"]
            sample_rate = feature["Features"]["Sample_Rate"]
            spikes_in_ms = [int(spike / sample_rate * 1000) for spike in spikes]
            self.spikes_dict[channel] = spikes_in_ms
            #self.spike_train_dict[channel] = self.get_spike_train(spikes_in_ms)
        