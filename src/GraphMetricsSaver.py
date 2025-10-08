import GraphMetrics
import os
import json
import glob
import networkx as nx
import HelperServices

class GraphMetricsSaver:
    """
    Compute graph metrics and save them as in the user-chosen format.
    Formats supported: 'json', 'csv', 'both'
    
    Two main modes of operation:
    - process_selected_graphs(): user picks one or several files (multi-select)
    - process_folder(): user picks a folder; processes all .graphml inside (non-recursive)
    """

    def __init__(self, overwrite: bool = True):
        """
        overwrite: if False, skip files that already have a -metrics.json next to them.
        """
        self.overwrite = overwrite


    def process_selected_graphs(self):
        """
        Open a file picker, let the user select one or more graph files,
        compute metrics, and save <basename>-metrics.json for each.
        """
        files = HelperServices.select_file("graphs", [("GraphML files", "*.graphml")], multiple=True)
        if not files:
            print("No files selected.")
            return

        fmt = self._ask_format()
        for f in files:
            self._process_one_file(f, fmt)

    def process_folder(self):
        """
        Open a directory picker, process all .graphml files directly inside it (non-recursive).
        """
        folder = HelperServices.ask_dir()
        if not folder:
            print("No folder selected.")
            return

        files = self._list_graph_files(folder)
        if not files:
            print(f"No .graphml files found in: {folder}")
            return

        fmt = self._ask_format()
        for f in files:
            self._process_one_file(f, fmt)


    # ---------- Helper methods -----------
    def _process_one_file(self, file_path: str, fmt: str):
        
        """
        Route to the appropriate per-format implementation.
        """
        try:
            G = self._load_graph(file_path)
        except Exception as e:
            print(f"[LOAD-ERR] {file_path}: {e}")
            return
        
        try:
            gm = GraphMetrics.GraphMetrics(G)
            results = gm.compute_all()
        except Exception as e:
            print(f"[METRICS-ERR] {file_path}: {e}")
            return
        
        fmt = (fmt or "json").lower()
        if fmt not in ("json", "csv", "both"):
            fmt = "json"

        if fmt == "json":
            self._save_json_file(file_path, results)
        elif fmt == "csv":
            self._save_csv_file(file_path, results)
        else:  # both
            self._save_json_file(file_path, results)
            self._save_csv_file(file_path, results)


    ############ JSON ############
    def _save_json_file(self, file_path: str, results: dict):
        """
        Load a graph, compute metrics via GraphMetrics, and write JSON file next to the graph.
        """

        json_path = self._get_output_path(file_path, "json")
        if (not self.overwrite) and os.path.exists(json_path):
            print(f"[SKIP] Metrics already exist: {json_path}")
            return


        try:
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"[OK] Saved metrics → {json_path}")
        except Exception as e:
            print(f"[SAVE-ERR] {file_path}: {e}")

        
    ############ CSV ############
    def _save_csv_file(self, file_path: str, results: dict):
        """
        Load a graph, compute metrics via GraphMetrics, and write CSV file next to the graph.
        """
        ################ I didnt test this function yet ######################

        csv_path = self._get_output_path(file_path, "csv")
        if (not self.overwrite) and os.path.exists(csv_path):
            print(f"[SKIP] Exists → {csv_path}")
            return

        try:
            import pandas as pd
            local = results.get("local", {})
            nodes = set()
            for d in ("in_degree", "out_degree", "clustering", "betweenness"):
                nodes.update(local.get(d, {}).keys())

            rows = []
            dist_set = set(local.get("distributors", []))
            integ_set = set(local.get("integrators", []))

            for n in nodes:
                rows.append({
                    "node": n,
                    "in_degree": local.get("in_degree", {}).get(n, 0),
                    "out_degree": local.get("out_degree", {}).get(n, 0),
                    "clustering": local.get("clustering", {}).get(n, 0.0),
                    "betweenness": local.get("betweenness", {}).get(n, 0.0),
                    "is_distributor": int(n in dist_set),
                    "is_integrator": int(n in integ_set),
                })

            if rows:
                df = pd.DataFrame(rows)
                df.sort_values(["out_degree", "in_degree", "betweenness"],
                               ascending=False, inplace=True)
                df.to_csv(csv_path, index=False)
                print(f"[OK] Saved CSV → {csv_path}")
            else:
                print("[WARN] No node-level metrics to save.")
        except Exception as e:
            print(f"[SAVE-ERR] {file_path}: {e}")



    def _load_graph(self, path: str) -> nx.DiGraph:
        """
        Load supported graph formats. Currently: .graphml
        """
        ext = os.path.splitext(path)[1].lower()
        if ext == ".graphml":
            G = nx.read_graphml(path)
        else:
            raise ValueError(f"Unsupported graph format: {ext} (only .graphml supported)")

        return G

    def _get_output_path(self, path: str, format: str) -> str:
        folder = os.path.dirname(path)
        # e.g. graph_filtered_...-features.graphml
        base = os.path.basename(path)
        # e.g. graph_filtered_...-features
        name_no_ext, _ = os.path.splitext(base)
        
        # Drop the trailing "-features" if present
        if name_no_ext.endswith("-features"):
            name_no_ext = name_no_ext[:-len("-features")]

        name = f"metrics_{name_no_ext}.{format}"
        return os.path.join(folder, name)

    def _list_graph_files(self, folder: str):
        return sorted(glob.glob(os.path.join(folder, "*.graphml")))
    


    
    def _ask_format(self) -> str:
        """
        Prompt user to choose output format.
        """
        fmt = input("Save metrics as 'json', 'csv', or 'both'? (default json): ").strip().lower()
        if fmt not in ("json", "csv", "both"):
            fmt = "json"
        return fmt
    
if __name__ == "__main__":
    saver = GraphMetricsSaver(overwrite=False)

    print("Choose an option:")
    print("1. Select individual graph files")
    print("2. Select a folder containing graph files")
    choice = input("Enter 1 or 2: ").strip()
    print("Do you want to overwrite existing metrics files? (y/n, default n): ", end="")
    overwrite_choice = input().strip().lower()
    saver.overwrite = (overwrite_choice == "y")

    if choice == "1":
        saver.process_selected_graphs()
    elif choice == "2":
        saver.process_folder()
    else:
        print("Invalid choice. Exiting.")