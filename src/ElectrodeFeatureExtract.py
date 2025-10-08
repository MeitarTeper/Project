import numpy as np

class ElectrodeFeatureExtract:
    def __init__(self, vector_sample, CellNum, sample_rate) -> None:
        self.vector_sample = vector_sample
        self.CellNum = CellNum
        self.sample_rate = sample_rate

        self.recording_len_in_seconds = len(self.vector_sample) / self.sample_rate  # Should be 120
        self.num_samples_in_millisec = self.sample_rate * 1e-3  # Should be 1500/60 == 25

        # Spike and activity related features
        self.IsActive = None
        self.Spike_Num = 0
        self.Spike_Indexes_list = []
        self.Spike_frequency = 0

        # Burst related features
        self.Burst_num = 0
        self.interburst_interval_Mean = 0 # Gap between two bursts, mean
        self.Burst_Frequency = 0
        self.Burst_Mean_Duration = 0
        self.Burst_Max_Duration = 0

        self.Burst_Mean_NumSpikes = 0
        self.Burst_Max_NumSpikes = 0        
        self.Burst_Mean_SpikeFrequency = 0  #(Burst_NumSpikes/burst_duration_list)
        self.Burst_Max_SpikeFrequency = 0
        self.interspike_interval_in_burst = 0 # Gap between two spike within a burst, mean

        self.percentageSpikesInBurst = 0
        
        self.get_spike_activity()
        if self.IsActive:
            self.get_bursts()


    # Electrodes exhibiting >10 spikes per minute were considered active and included in further analysis.
    def get_spike_activity(self):
        window = self.num_samples_in_millisec * 3  # 3 millisecond window

        all_peaks = [i for i in range(len(self.vector_sample)) if self.vector_sample[i] != 0]
        all_heights = [sample for sample in self.vector_sample if sample != 0]

        # Compare each peak with its neighbors within the 3 ms window
        i = 0
        while i < len(all_peaks):
            # Initialize a new peak group
            peak_group = [all_peaks[i]]
            height_group = [all_heights[i]]
            
            # Initialize j to i in case the inner loop is not executed
            j = i  

            # Check peaks in the next 3 ms window (75 samples)
            for j in range(i + 1, len(all_peaks)):
                if all_peaks[j] - all_peaks[i] > window:
                    break
                peak_group.append(all_peaks[j])
                height_group.append(all_heights[j])

            # Retain the peak with the maximum absolute value within the group
            best_peak_index = np.argmax(np.abs(height_group))
            best_peak = peak_group[best_peak_index]
            self.Spike_Indexes_list.append(best_peak)

            # Now, move the window based on the best peak
            i = j  # Move 'i' to the next peak outside the current window

            # Skip peaks within 75 samples of the best peak
            while i < len(all_peaks) and all_peaks[i] - best_peak <= window:
                i += 1
        
        self.Spike_Num = len(self.Spike_Indexes_list)
        # Number spikes per minute should be more than 10 - otherwise not active
        if (self.Spike_Num / (self.recording_len_in_seconds/60)) <= 10:
            self.IsActive = False
        else:
            self.IsActive = True
            self.Spike_frequency = self.Spike_Num/self.recording_len_in_seconds


    # 100ms interspike, at least 10 spikes
    def get_bursts(self):
        num_spikes_in_burst_list = []
        burst_duration_list = []
        interspike_interval_group_list = []
        inter_spike_interval_list = []
        inter_burst_interval_list = []

        num_spikes_inside_burst = 0
        window = self.num_samples_in_millisec * 100
        last_spike_in_previous_burst_group = self.Spike_Indexes_list[0]
        
        i = 0

        while i < len(self.Spike_Indexes_list):
            burst_group = [self.Spike_Indexes_list[i]]
            first_spike_in_burst_group = self.Spike_Indexes_list[i]

            # Group all peaks within the 100 ms window
            while (i + 1 < len(self.Spike_Indexes_list)) and (self.Spike_Indexes_list[i + 1] - self.Spike_Indexes_list[i] <= window):
                # We look at spike i + 1
                i += 1
                burst_group.append(self.Spike_Indexes_list[i])
                interspike_interval_group_list.append((self.Spike_Indexes_list[i] - self.Spike_Indexes_list[i - 1])/self.num_samples_in_millisec)
                last_spike_in_burst_group = self.Spike_Indexes_list[i]

            # If there are 10 spikes, it's a burst
            if len(burst_group) > 10:
                self.Burst_num += 1

                num_spikes_inside_burst += len(burst_group)
                num_spikes_in_burst_list.append(len(burst_group))

                burst_duration_list.append((burst_group[np.argmax(burst_group)] - burst_group[np.argmin(burst_group)])/self.num_samples_in_millisec)
                inter_spike_interval_list += interspike_interval_group_list
                inter_burst_interval_list.append((last_spike_in_previous_burst_group - first_spike_in_burst_group)/self.num_samples_in_millisec)
                
                last_spike_in_previous_burst_group = last_spike_in_burst_group

            i += 1

        # Extract burst related features - if bursts exist in current electrode
        if self.Burst_num == 0:
            return
        
        
        # Duration of spikes (mean\max)
        self.Burst_Mean_Duration = sum(burst_duration_list)/self.Burst_num
        self.Burst_Max_Duration = max(burst_duration_list)

        # Num spikes in burst (mean\max)
        self.Burst_Mean_NumSpikes = sum(num_spikes_in_burst_list)/self.Burst_num
        self.Burst_Max_NumSpikes = max(num_spikes_in_burst_list)

        # Spikes frequency in burst (mean\max)
        burst_frequency = [num_specific_spikes/specific_duration for num_specific_spikes, specific_duration in zip(num_spikes_in_burst_list, burst_duration_list)]
        self.Burst_Mean_SpikeFrequency = sum(burst_frequency)/len(burst_frequency)
        self.Burst_Max_SpikeFrequency = max(burst_frequency)

        # Interspike interval
        self.interspike_interval_in_burst = sum(inter_spike_interval_list)/len(inter_spike_interval_list)

        # Interburst interval
        self.interburst_interval_Mean = sum(inter_burst_interval_list)/len(inter_burst_interval_list)

        
        # Percentage of spikes in bursts
        self.percentageSpikesInBurst = num_spikes_inside_burst/self.Spike_Num

        # Frequency of bursts in recording
        self.Burst_Frequency = self.Burst_num/self.recording_len_in_seconds
        

    # def get_electrode_features(self):
    #     return (self.Spike_Num, self.Spike_frequency, self.Burst_num, self.Burst_Mean_NumSpikes, self.Burst_Max_NumSpikes,
    #             self.Burst_Frequency, self.Burst_Mean_SpikeFrequency, self.Burst_Max_SpikeFrequency,
    #             self.Burst_Mean_Duration, self.Burst_Max_Duration, self.percentageSpikesInBurst, self.interspike_interval_in_burst, self.interburst_interval_Mean)

    def get_vector_sample(self):
        return self.vector_sample

    def get_electrode_features(self):
        return {
            "Spike_Num": self.Spike_Num,
            "Spike_Frequency": self.Spike_frequency,
            "Burst_Num": self.Burst_num,
            "Burst_Mean_NumSpikes": self.Burst_Mean_NumSpikes,
            "Burst_Max_NumSpikes": self.Burst_Max_NumSpikes,
            "Burst_Frequency": self.Burst_Frequency,
            "Burst_Mean_SpikeFrequency": self.Burst_Mean_SpikeFrequency,
            "Burst_Max_SpikeFrequency": self.Burst_Max_SpikeFrequency,
            "Burst_Mean_Duration": self.Burst_Mean_Duration,
            "Burst_Max_Duration": self.Burst_Max_Duration,
            "Percentage_Spikes_In_Burst": self.percentageSpikesInBurst,
            "Interspike_Interval_In_Burst": self.interspike_interval_in_burst,
            "Interburst_Interval_Mean": self.interburst_interval_Mean,
            "Spikes": self.Spike_Indexes_list,  # Include the spike train
            "Sample_Rate": self.sample_rate
        }