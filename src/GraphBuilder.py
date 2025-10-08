# Extracting and Processing Data
import json
import os
import numpy as np
from scipy.io import loadmat
import networkx as nx

# Project-specific imports 
import HelperServices
import pandas as pd
import SpikesData

DEFAULT_WINDOW_MS = 2.0  # ms

from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
class GraphBuilder():
    """
    Build a directed graph from spike data.
    Each node is a channel, and a directed edge from node A to B indicates that spikes in A are followed by spikes in B within a specified window.
    Edge weights represent the probability of such occurrences.

    Main methods:
    - create_dict: Load spike data from CSV into a dictionary.
    - create_graph: Build the directed graph from the spike dictionary.
    - remove_low_edges: Remove edges below a certain weight threshold.
    - filter_graph: Keep only the top X% weighted edges.
    - apply_thresholds: Apply both min-weight and percentile drop filters.
    """

    def __init__(self):
        pass

    def _create_graph(self, spikes_dict, window_size):
        """
        Create a graph from the spikes dictionary.
        Each key in the dictionary is a node, and edges are created based on spike proximity within the window size.
        """
        G = nx.DiGraph()
        
        # Add nodes
        for channel in spikes_dict:
            G.add_node(channel)

        
        # Add edges based on spike proximity
        for channel1, spikes1 in spikes_dict.items():
            for channel2, spikes2 in spikes_dict.items():
                if channel1 != channel2:
                    #total_coincidences = []
                    weight = 0
                    for spike1 in spikes1:
                        coincidences = [spike2 for spike2 in spikes2 if spike1 <= spike2 <= spike1 + window_size]
                        if coincidences:
                            #total_coincidences.extend([(spike1, spike2) for spike2 in coincidences])
                            weight += len(coincidences)
                    # if we want probability
                    ############################## this is correct? speak with Dafna
                    prob_weight = weight / len(spikes2)
                    if weight > 0:
                        G.add_edge(channel1, channel2, weight=prob_weight, coincidences=weight, spikes_j=len(spikes2))
                        #coincidences[(channel1, channel2)] = total_coincidences
        return G
    
    def _apply_thresholds(self, G, min_weight=None, percentile_drop=None):
        """
        Apply min-weight filter (keep >= min_weight) then optional percentile drop
        (drop the bottom X% edges). Returns a new graph.
        """
        H = G
        if min_weight is not None:
            H = self._remove_low_edges(H, threshold=float(min_weight))
        if percentile_drop is not None:
            H = self._filter_graph(H, threshold=float(percentile_drop))
        return H



    def _remove_low_edges(self, G, threshold=0.15):
        """
        remove edges with weights below the threshold.
        The threshold shold be a float value representing the minimum weight to keep an edge.
        """
        G_top = nx.DiGraph()
        for u, v, d in G.edges(data=True):
            if d['weight'] >= threshold:
                G_top.add_edge(u, v, weight=d['weight'], coincidences=d['coincidences'], spikes_j=d['spikes_j'])

        print(f"Original directed graph: {len(G.edges())} edges")
        print(f"Thresholded directed graph: {len(G_top.edges())} edges")
        return G_top



    def _filter_graph(self, G, threshold=10):
        """
        Filter the graph to keep only the top threshold% weighted edges.
        If threshold is 10, it keeps the top 10% of edges based on their weights.
        """
        edge_weights = [d['weight'] for _, _, d in G.edges(data=True)]
        # convert the threshold to be the top values
        threshold = 100 - threshold
        # Calculate the 90th percentile of the edge weights
        threshold_graph = np.percentile(edge_weights, threshold)

        # Create a new graph with only the top threshold% weighted edges
        top_edges = [(u, v, d) for u, v, d in G.edges(data=True) if d['weight'] >= threshold_graph]
        G_top = nx.DiGraph()
        G_top.add_edges_from((u, v, {'weight': d['weight']}) for u, v, d in top_edges)

        print(f"Before filter, the graph had: {len(G.edges())} edges")
        print(f"Top {threshold}% weighted edges directed graph: {len(G_top.edges())} edges")
        return G_top

    
    def _load_spikes_any(self, file_path) -> SpikesData:
        """
        Load spike data from various file formats.
        available formats: CSV, json

        Note: json format is the processed output from NPY format (from the previous project).
            So, if no json is available, first convert NPY to json using Data.py
        """
        ext = os.path.splitext(file_path)[1].lower()
        if ext == '.csv':
            return self._spikes_from_csv(file_path)
        elif ext == '.json':
            return self._spikes_from_json(file_path)
        else:
            raise ValueError(f"Unsupported file type for spikes: {ext}")


    def _spikes_from_json(self, file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"Loaded {file_path}")
        return SpikesData.SpikesData(data)
    
    def _spikes_from_csv(self, file_path):
        """
        Create a dictionary from a CSV file where the first column is the channel name and the rest are detected spikes.
        If spike_type is 'time', convert values from milliseconds to samples based on sample_rate.
        """
        df = pd.read_csv(file_path)
        spikes_dict = {
            row[0]: [spike for spike in row[1:] if not pd.isna(spike)]
            #for row in df.itertuples(index=False)
            for _, row in df.iterrows()
        }
        # if spike_type == "sample":
        #     spikes_dict = {key: [int(value / sample_rate * 1000) for value in values] for key, values in spikes_dict.items()}
        return spikes_dict


    



    """
    Helpers functions for saving the graph data in specific folders
    """
    def _infer_type_and_rate(self, file_path):
        """
        From an input like 'output/withMNPs/25/file.npy' returns:
        bucket='withMNPs' or 'w_oMNPs', rate='25'
        """
        parts = os.path.normpath(file_path).split(os.sep)
        try:
            out_idx = parts.index('output')
            recording_type = parts[out_idx + 1]          # withMNPs / w_oMNPs
            rate = parts[out_idx + 2]            # e.g. '25'
            return recording_type, rate
        except (ValueError, IndexError):
            # Fallback: try to find withMNPs/w_oMNPs and a following number-ish segment
            for i, p in enumerate(parts):
                if p in ('withMNPs', 'w_oMNPs') and i + 1 < len(parts):
                    return p, parts[i + 1]
            # default if not in expected layout
            return 'unknown', 'unknown'

    def _graph_save_path_for_input(self, file_path, graph_type, window_ms, min_weight=None, threshold=None):
        """
        Build graphs/<recording_type>/<sample_rate>/graph-<basename>.graphml
        """
        """
        Build the save path for the graph: graphs/<recording_type>/<sample_rate>/graph_<...>.graphml path.
        - For filtered graphs:
            graph_filtered_<window_ms>_<min_weight>_<threshold>-<input_file_name>.graphml
        - For normal graphs:
            graph_normal_<window_ms>-<input_file_name>.graphml
        """
        recording_type, sample_rate = self._infer_type_and_rate(file_path)
        base = os.path.splitext(os.path.basename(file_path))[0]
        graphs_dir = os.path.join('graphs', recording_type, sample_rate)
        os.makedirs(graphs_dir, exist_ok=True)

        if graph_type == "filtered":
            # Put unknowns as literal 'unknown' if None
            mw = str(min_weight) if min_weight is not None else 'unknown'
            th = str(threshold) if threshold is not None else 'unknown'
            fname = f"graph_{graph_type}_{window_ms}_{mw}_{th}-{base}.graphml"
        else:  # normal
            fname = f"graph_{graph_type}_{window_ms}-{base}.graphml"

        return os.path.join(graphs_dir, fname)

    def _graph_settings_from_user(self):
        """
        Ask the user for window_ms, min_weight and percentile_drop thresholds.
        Returns (window_ms, min_weight, percentile_drop) as floats or None if not set.
        """
        window_ms = input("Enter window size (in milliseconds) or leave blank for default: ").strip()
        if not window_ms:
            window_ms = DEFAULT_WINDOW_MS
        window_ms = float(window_ms)
        min_weight_in = input("Enter minimum edge weight to KEEP (e.g., 0.15) or leave blank: ").strip()
        percentile_in = input("keep X%% edges by weight (e.g., 10 to keep 10%%) or leave blank: ").strip()

        min_weight = float(min_weight_in) if min_weight_in else None
        percentile_keep = float(percentile_in) if percentile_in else None
        return window_ms, min_weight, percentile_keep




    def _build_and_save_graph(self, file_path, window_ms=DEFAULT_WINDOW_MS, min_weight=None, percentile_drop=None):
        """
        1) Load spikes from CSV or NPY
        2) Build graph -> threshold -> save graphml at mirrored graphs/.. path
        """
        
        recording_type, sample_rate = self._infer_type_and_rate(file_path)
        window = window_ms  # assume spikes + window are in the same unit already

        spikes = self._load_spikes_any(file_path)
        G = self._create_graph(spikes.spikes_dict, window)

        # Apply thresholds
        G_thr = self._apply_thresholds(G, min_weight=min_weight, percentile_drop=percentile_drop)

        # Annotate & save
        graph_type = 'filtered' if (min_weight is not None or percentile_drop is not None) else 'normal'
        G_thr.graph['graph_type'] = graph_type
        G_thr.graph['recording_type'] = recording_type
        G_thr.graph['min_weight'] = str(min_weight) if min_weight is not None else 'unknown'
        G_thr.graph['threshold'] = str(percentile_drop) if percentile_drop is not None else 'unknown'
        G_thr.graph['window_ms'] = str(window_ms)
        G_thr.graph['sample_rate'] = sample_rate
        #G_thr.graph['window_samples'] = str(window)

        save_path = self._graph_save_path_for_input(file_path,
                                            graph_type=graph_type,
                                            window_ms=window_ms,
                                            min_weight=min_weight,
                                            threshold=percentile_drop)
        nx.write_graphml(G_thr, save_path)
        print(f"Saved graph → {save_path}")
        return save_path



    # ---------- Ask for specific file then build graph and save it ----------
    def process_selected_graph(self):
        """
        Opens a file picker rooted at ./output, asks for window (ms), min_weight to keep, and threshold drop,
        then saves the graph to graphs/<recording_type>/<sample_rate>/graph-<basename>.graphml
        """
        file_path = HelperServices.select_file("output",  
                                               [("Spikes/Masked Arrays", "*.csv *.json"), ("All files", "*.*")], multiple=False)
        if not file_path:
            print("No file selected.")
            return

        window_ms, min_weight, percentile_drop = self._graph_settings_from_user()

        self._build_and_save_graph(file_path, window_ms, min_weight=min_weight, percentile_drop=percentile_drop)



        


    # ---------- Build graphs for all files in a specific directory ----------
    def process_folder(self,dir_path=None):
        """
        Creates graphs for all *.csv and *.npy files in a specific directory (non-recursive).
        Saves each to the appropriate graphs/<recording_type>/<sample_rate>/graph-*.graphml.
        """
        
        dir_path = HelperServices.ask_dir("output")

        if not dir_path:
            print("No directory selected.")
            return

        files = [f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))
                and os.path.splitext(f)[1].lower() in ('.csv', '.json')]

        if not files:
            print(f"No .csv or .json files found in {dir_path}")
            return

        print(f"Found {len(files)} files in {dir_path}")

        window_ms, min_weight, percentile_drop = self._graph_settings_from_user()

        for fname in files:
            fpath = os.path.join(dir_path, fname)
            try:
                self._build_and_save_graph(fpath, window_ms, min_weight=min_weight, percentile_drop=percentile_drop)
            except Exception as e:
                print(f"[SKIP] {fname}: {e}")

    

if __name__ == "__main__":
    print("Choose an option:")
    print("1. Select individual recording data file")
    print("2. Select a folder containing recording data files")
    saver = GraphBuilder()
    choice = input("Enter 1 or 2: ").strip()

    if choice == "1":
        saver.process_selected_graph()
    elif choice == "2":
        saver.process_folder()
    else:
        print("Invalid choice. Exiting.")
