# Extracting and Processing Data
import os
import zipfile
from tqdm import tqdm
import numpy as np
from scipy.signal import  find_peaks
from pathlib import Path

# Project-specific imports 
import sys
import HelperServices


sys.path.append("c:\\users\\meitar\\documents\\barilan\\practikum\\practproject\\.venv\\lib\\site-packages")
import mcspy as McsPy
import mcspy.McsData
import mcspy.McsCMOS
########## I had a problem with McsPy so I changed the import to the following ##########
# import McsPy
# import McsPy.McsData
# import McsPy.McsCMOS




PROJECT_ROOT = Path(__file__).resolve().parents[1]

########### I changed this function ###########
# def extract_zip_files(from_folder=".", to_folder="./MEA recordings"):
#     from_folder = os.path.join(from_folder, "*.zip")
#     files = glob.glob(from_folder)
# for file in files:
#         with zipfile.ZipFile(file, 'r') as zip_ref:
#             # Extract each file individually
#             for member in zip_ref.namelist():
#                 # Flatten the directory structure
#                 filename = os.path.basename(member)
#                 if filename:  # Avoid directories
#                     destination = os.path.join(to_folder, filename)
#                     # Ensure destination folder exists
#                     os.makedirs(os.path.dirname(destination), exist_ok=True)
#                     with zip_ref.open(member) as source_file, open(destination, "wb") as output_file:
#                         output_file.write(source_file.read())

def extract_zip_files(from_folder: str | Path = None,
                      to_folder: str | Path = None) -> None:
    """
    Extract all zip files from the specified source folder to the specified destination folder.
    If no folders are specified, defaults to extracting from the project root to "MEA recordings" folder.
    
    Note: I assume that the zip files are in the project root folder, and the output folder is 
            "MEA recordings" also in the project root (and not in src/).
    """
    # Defaults: zips are in project/, output folder is project/MEA recordings
    src = PROJECT_ROOT if from_folder is None else Path(from_folder)
    dst = PROJECT_ROOT / "MEA recordings" if to_folder is None else Path(to_folder)

    # Make relative args resolve from project root
    if not src.is_absolute():
        src = PROJECT_ROOT / src
    if not dst.is_absolute():
        dst = PROJECT_ROOT / dst

    dst.mkdir(parents=True, exist_ok=True)

    files = list(src.glob("*.zip"))
    
    for file in files:
        with zipfile.ZipFile(file, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                filename = Path(member.filename).name  # flatten structure
                if not filename:
                    continue
                (dst / filename).write_bytes(zf.read(member))
                print(f"Extracted {filename} to {dst}")

    print(f"Extracted {len(files)} zip files to {to_folder} folder")

# def extract_data_from_all_files(from_folder='./"MEA recordings"', to_folder=r'output'):
#     h5files = glob.glob("./MEA recordings/*.h5")
def extract_data_from_all_files(from_folder: str | Path | None = None,
                                to_folder: str | Path | None = None,
                                recursive: bool = False) -> int:
    """
    Find .h5 files under `from_folder` (default: project/MEA recordings),
    run transform_data_to_3d_array on each, and write outputs under `to_folder`
    (default: project/output). Returns the number of files processed.
    """
    # Defaults relative to project root
    src = PROJECT_ROOT / "MEA recordings" if from_folder is None else Path(from_folder)
    dst = PROJECT_ROOT / "output"          if to_folder   is None else Path(to_folder)

    # Normalize relative paths against project root
    if not src.is_absolute():
        src = PROJECT_ROOT / src
    if not dst.is_absolute():
        dst = PROJECT_ROOT / dst
    dst.mkdir(parents=True, exist_ok=True)

    # Collect .h5 files
    h5files = list(src.rglob("*.h5")) if recursive else list(src.glob("*.h5"))
    i = 0
    for file in tqdm(h5files):
        print(f"Processing file {i+1}/{len(h5files)}: {file.name}")
        transform_data_to_3d_array(file, i)
        i += 1



def clean_noise(channel_data, sampling_frequency):
    # Calculate the threshold
    threshold = np.median(np.abs(channel_data) / 0.6745) * 5

    # Calculate the number of samples corresponding to 1 millisecond
    npulse = int(1e-3 * sampling_frequency)
    window = npulse * 3  # 3 millisecond window

    # Find positive peaks above the threshold
    positive_peaks, positive_properties = find_peaks(channel_data, height=threshold, distance=1)

    # Find negative peaks below the negative threshold (equivalent to -threshold)
    negative_peaks, negative_properties = find_peaks(-channel_data, height=threshold, distance=1)

    # Combine both sets of peaks and their heights
    all_peaks = np.concatenate((positive_peaks, negative_peaks))
    all_heights = np.concatenate((positive_properties['peak_heights'], negative_properties['peak_heights']))

    # Sort peaks by position
    sorted_indices = np.argsort(all_peaks)
    all_peaks = all_peaks[sorted_indices]
    all_heights = all_heights[sorted_indices]

    # Initialize list to store filtered peaks
    filtered_peaks = []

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
        filtered_peaks.append(best_peak)

        # Now, move the window based on the best peak
        i = j  # Move 'i' to the next peak outside the current window

        # Skip peaks within 75 samples of the best peak
        while i < len(all_peaks) and all_peaks[i] - best_peak <= window:
            i += 1

    # Create a mask to retain samples 0.6 ms before and 1.4 ms after each filtered peak
    mask = np.zeros_like(channel_data, dtype=bool)
    for peak in filtered_peaks:
        start = int(max(0, peak - (0.6 * npulse)))  # 0.6 ms before the peak
        end = int(min(len(channel_data), peak + (1.4 * npulse)))  # 1.4 ms after the peak
        mask[start:end + 1] = True

    # Apply the mask to the data

    # Meitar - I changed the return to return the filtered peaks as well
    #return np.where(mask, channel_data, 0), filtered_peaks
    return np.where(mask, channel_data, 0)
    
#def transform_data_to_3d_array(file_name, folder_path = r'output'):
def transform_data_to_3d_array(file_name, folder_path = PROJECT_ROOT /'output'):
    channel_raw_data = McsPy.McsData.RawData(file_name)
    recording = channel_raw_data.recordings[0]
    try:  # Try to get the analog stream, most of the time it will be the in place 3 but sometimes it will be 0
        analog_stream = recording.analog_streams[3]
    except KeyError:
        try:
            analog_stream = recording.analog_streams[0]
        except KeyError:
            print("Error: No analog stream found in the file " + file_name + " Skipping...")
            return
#     start_time = time.time()
    samples = analog_stream.channel_data.shape[1]
    array_3d = np.zeros((12, 12, samples), dtype=float)
    ids = np.empty((12, 12), dtype=object)

    for i in range(12):
        for j in range(12):
            # Convert number to uppercase character (A-H) or 'J' for index 8
            ids[i, j] = chr(j + 65) + str(i + 1) if j < 8 else chr(j + 66) + str(i + 1)

    # Create a boolean mask to check if IDs are in HelperServices.channels_dict.values()
    mask = np.isin(ids, list(HelperServices.channels_dict.values()))

    # Get the indices where the mask is True
    indices = np.where(mask)

    count = 0
#     Get samples from analog_stream for the indices where mask is True, 1e6 is to convert from V to uV
    for idx, (i, j) in enumerate(zip(*indices)):
        channel_data = analog_stream.get_channel(HelperServices.get_ch_from_id(ids[i, j]))[0] * 1e6
        # clean noise
        sampling_frequency = round(analog_stream.channel_infos[0].sampling_frequency.magnitude)  # Hz
        channel_data = clean_noise(channel_data, sampling_frequency)
        array_3d[i, j] = channel_data
        count += 1
        if count % 10 == 0:
            print(f"Processed {count} channels out of {len(indices[0])}")

    sampling_frequency = int(sampling_frequency / 1000)  # kHz

    # Save the 3D array to a file in the output folder
    # Decide bucket from filename (string membership on a string, not Path)
    # file_path = Path(file_name)
    # fname_str = file_path.as_posix().lower()
    # if ('control' in fname_str) or ('w_omnps' in fname_str):   # 'w_oMNPs' → lower() is 'w_omnps'
    #     bucket = 'w_oMNPs'
    # elif 'withmnps' in fname_str:
    #     bucket = 'withMNPs'
    # else:
    #     bucket = 'unknown'

    # out_dir = folder_path / bucket / str(sampling_frequency)
    # out_dir.mkdir(parents=True, exist_ok=True)

    # out_file = out_dir / f"data_{file_path.stem}.npy"
    # np.save(out_file, array_3d)
    # print(f"saving file {file_path.stem} to {out_dir}")

    # Save the 3D array to a file in the output folder
    file_name_str = str(file_name)
    #folder_path = r'output'
    # if 'control' in file_name or 'w_oMNPs' in file_name:
    #     folder_path = fr'output\w_oMNPs\{sampling_frequency}'
    # if 'withMNPs' in file_name:
    #     folder_path = fr'output\withMNPs\{sampling_frequency}'
    if ('control' in file_name_str) or ('w_oMNPs' in file_name_str):
        subdir = os.path.join('output', 'w_oMNPs', str(sampling_frequency))
    elif 'withMNPs' in file_name_str:
        subdir = os.path.join('output', 'withMNPs', str(sampling_frequency))

    out_dir = os.path.join(str(PROJECT_ROOT), subdir)  # <-- absolute
    os.makedirs(out_dir, exist_ok=True)
    cleaned_name = Path(file_name).stem
    # file_name = file_name.split('/')[-1].split('.')[0]
    # cleaned_name = file_name[file_name.find('\\') + 1:]
    # cleaned_name = cleaned_name.replace('\\', '.')
    #fn = os.path.join(folder_path, str("data_" + cleaned_name + ".npy"))
    #os.makedirs(os.path.dirname(fn), exist_ok=True)
    fn = os.path.join(out_dir, str("data_" + cleaned_name + ".npy"))
    np.save(fn, array_3d)
    print(f"saving file {cleaned_name} to {out_dir}")


def extract_data_from_h5(file_name):
    extract_zip_files()  # extract the zip files to the folder MEA recordings as h5 files
    extract_data_from_all_files()  # extract the data from all the h5 files to 3D arrays

extract_zip_files()
extract_data_from_all_files()