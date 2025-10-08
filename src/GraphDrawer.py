import os
import HelperServices
from importlib import reload
reload(HelperServices)
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors



class GraphDrawer:
    """
    A class used to draw a graph with nodes and edges, using matplotlib and networkx.

    The nodes sized according to their in+out degrees
    edges colored based on their weights. Notice that in filtered graphs not all colors are used.
    The graph is drawn based on MEA's channel layout, with nodes positioned in a grid-like structure.
    The graph can be either a filtered graph or a normal graph, as indicated by the `graph_type` attribute.


    Attributes
    ----------
    graph : networkx.Graph
        The graph to be drawn.
    name : str
        The name of the graph.
    graph_type : str
        The type of the graph (e.g., 'filtered' or 'normal').
    Methods
    -------
    nodes_positions(max_size, spacing_multiplier=1.5)
        Calculates the positions of nodes in the graph based on predefined rows and columns.
    weight_to_color(weight)
        Maps an edge weight to a color based on predefined color bins.
    draw_graph()
        Draws the graph with nodes and edges, including node sizes, edge colors, and labels.
    """
    def __init__ (self, graph, name, graph_type):
        self.graph = graph
        self.name = name
        self.graph_type = graph_type
        self.draw_graph()

    color_bins = [
            (0.1, 0.2, "#40E0D0"),
            (0.2, 0.3, "#FF00FF"),
            (0.3, 0.4, "#E4A772"),
            (0.4, 0.5, "#CF9FFF"),
            (0.5, 0.6, "#F0E68C"),
            (0.6, 0.7, "#228B22"),
            (0.7, 0.8, "#3F00FF"),
            (0.8, 0.9, "#E05402"),
            (0.9, 1.0, "black"),
        ]
    
    def nodes_positions(self, max_size, spacing_multiplier=1.5):
        rows = [
                ["D1", "E1", "F1", "G1", "H1", "J1"],
                ["C2", "D2", "E2", "F2", "G2", "H2", "J2", "K2"],
                ["B3", "C3", "D3", "E3", "F3", "G3", "H3", "J3", "K3", "L3"],
                ["A4", "B4", "C4", "D4", "E4", "F4", "G4", "H4", "J4", "K4", "L4", "M4"],
                ["A5", "B5", "C5", "D5", "E5", "F5", "G5", "H5", "J5", "K5", "L5", "M5"],
                ["A6", "B6", "C6", "D6", "E6", "F6", "G6", "H6", "J6", "K6", "L6", "M6"],
                ["A7", "B7", "C7", "D7", "E7", "F7", "G7", "H7", "J7", "K7", "L7", "M7"],
                ["A8", "B8", "C8", "D8", "E8", "F8", "G8", "H8", "J8", "K8", "L8", "M8"],
                ["A9", "B9", "C9", "D9", "E9", "F9", "G9", "H9", "J9", "K9", "L9", "M9"],
                ["A10", "B10", "C10", "D10", "E10", "F10", "G10", "H10", "J10", "K10", "L10"],
                ["A11", "B11", "C11", "D11", "E11", "F11", "G11", "H11", "J11", "K11"],
                ["A12", "B12", "C12", "D12", "E12", "F12", "G12", "H12", "J12"],
            ]           
        
        unique_labels = sorted(set(node[0] for row in rows for node in row))

        # Map each unique label to a consistent column index
        label_to_col = {label: idx for idx, label in enumerate(unique_labels)}
        
        reverse_channels_dict = {v: k for k, v in HelperServices.channels_dict.items()}
        row_spacing = max_size * spacing_multiplier
        col_spacing = max_size * spacing_multiplier

        # Initialize dictionary to store node positions
        pos = {}
        for row_idx, row in enumerate(rows):
            for node in row:
                if node in reverse_channels_dict:
                    node_number = reverse_channels_dict[node]
                    label = node[0]  # Extract the label (e.g., "D" from "D1")
                    col_idx = label_to_col[label]  # Get the column index for the label
                    pos[node_number] = (col_idx * col_spacing, -row_idx * row_spacing)

        return pos
    
    def weight_to_color(self, weight):
        for min_val, max_val, color in self.color_bins:
            if min_val <= weight < max_val:
                return color
        return self.color_bins[-1][2]

    def draw_graph(self):
        G = self.graph

        # Prepare node sizes
        node_sizes = [(G.out_degree(node)+G.in_degree(node))*50  for node in G.nodes]
        max_size = max(node_sizes) 
        
        # Prepare node positions
        # pos = nx.spring_layout(G, k=1, iterations=200)
        pos = self.nodes_positions(max_size, spacing_multiplier=10)

        # Prepare edge weights and colors
        edge_weights = nx.get_edge_attributes(G, 'weight')
        edge_colors = [self.weight_to_color(edge_weights[edge]) for edge in G.edges]

        # Create a new figure
        plt.figure(figsize=(15, 15))

        # Draw nodes with sizes proportional to in+out degree
        nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color="lightblue")
        #nx.draw_networkx_nodes(G, pos, node_size=500, node_color="lightblue")

        # Prepare node radii for edge drawing so that edges do not overlap with nodes
        node_radii = {node: size**0.5 / 2 for node, size in zip(G.nodes, node_sizes)}

        # Draw edges
        nx.draw_networkx_edges(G, pos, edge_color=edge_colors, arrowstyle="->", arrowsize=15, min_target_margin=max(node_radii.values()) * 0.9)

        # # Add colorbar
        for min_val, max_val, color in self.color_bins:
            plt.plot([], [], color=color, label=f"{min_val:.1f}-{max_val:.1f}")
        plt.legend(title="Edge Weight", loc="upper right")

        plt.gca().set_aspect('auto')

        # Display the graph
        plt.title(f"{'Filtered' if self.graph_type == 'filtered' else 'Normal'} Graph for {self.name}")
        plt.axis("off")
        plt.show()


    
def normalize_nodes_to_1_based(G: nx.Graph) -> nx.Graph:
    """
    If the graph looks 0-based (has node 0; max <= 119), convert all int nodes n -> n+1.
    Otherwise return as-is. Handles int and digit-string nodes.
    """
    nodes = list(G.nodes())
    if not nodes:
        return G

    # If nodes are strings but all digits, consider them numeric
    if all(isinstance(n, str) and n.isdigit() for n in nodes):
        ints = list(map(int, nodes))
        if 0 in ints and max(ints) <= 119:
            # relabel strings "n" -> "n+1"
            mapping = {str(n): str(n+1) for n in ints}
            G = nx.relabel_nodes(G, mapping, copy=True)
            # If you want ints, convert to int ids:
            G = nx.relabel_nodes(G, lambda x: int(x), copy=True)
        else:
            # ensure int ids if you prefer
            G = nx.relabel_nodes(G, lambda x: int(x), copy=True)
        return G

    # If nodes are ints
    if all(isinstance(n, int) for n in nodes):
        if 0 in nodes and max(nodes) <= 119:
            mapping = {n: n+1 for n in nodes}
            return nx.relabel_nodes(G, mapping, copy=True)
        return G

    # Mixed/other types: leave unchanged
    return G
    
if __name__ == "__main__":
    graph = HelperServices.select_file("graphs", [("GraphML files", "*.graphml")], multiple=False)
    if not graph:
        print("No file selected, exiting.")
        exit()
    else:
        G = nx.read_graphml(graph)
        G = nx.relabel_nodes(G, lambda x: int(x))
        G = normalize_nodes_to_1_based(G)
        name = os.path.basename(graph).replace(".graphml", "")
        graph_type = G.graph['graph_type'] if 'graph_type' in G.graph else 'unknown'
        drawer = GraphDrawer(G, name, graph_type)
