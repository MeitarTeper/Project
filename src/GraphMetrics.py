import itertools
import networkx as nx
from community import community_louvain
import random
import numpy as np
from collections import defaultdict


class GraphMetrics:
    """
    A class to compute local, global, and regional graph-theoretic measures from a graph.
    """

    def __init__(self, graph):
        """
        Initializes the GraphMeasures class with a graph.

        Parameters:
        graph (networkx.Graph): The input graph for which measures will be computed.
        """
        self.graph = graph
        self.local_metrics_registry = self._register_local_measures()
        self.global_metrics_registry = self._register_global_measures()
        self.property_assessors = self._register_property_assessors()
        self.all_metrics = {}

    def _register_local_measures(self):
        """
        Registers local measures for the graph.
        """
        return {
            "avg_in_degree": self._get_avg_in_degree,
            "avg_out_degree": self._get_avg_out_degree,
            "num_distributors": self._get_num_distributors,
            "num_integrators": self._get_num_integrators,
            "num_hubs": self._get_num_hubs,
        }

    def _register_global_measures(self):
        """
        Registers global measures for the graph.
        """
        return {
            "density": self._get_graph_density,
            "average_shortest_path_length": self._get_average_shortest_path_length,
            "global_clustering_coefficient": self._get_global_clustering_coefficient,
            "global_efficiency": self._get_global_efficiency,
            "modularity": self._get_modularity,
            "num_clusters": self.num_clusters
        }
    
    def _register_property_assessors(self):
        """
        Registers property assessors for the graph.
        """
        return {
            "small_world": self._assess_small_world,
            "random_like": self._assess_random_like,
            "scale_free": self._assess_scale_free,
            "modular": self._assess_modularity_flag,
            "hierarchical": self._assess_hierarchy,
        }

    def compute_all(self) -> dict:
        """
        Computes all measures: global, local, and regional.
        This is the only function called from outside the class.
        """
        global_res = self._compute_global_metrics()
        local_res = self._compute_local_metrics()
        properties_res = self._compute_properties()
        metadata = self._store_metadata()
        
        self.all_metrics = {
            'global': global_res,
            'local': local_res,
            'properties': properties_res,
            'metadata': metadata
        }
        
        return self.all_metrics

    def _compute_local_metrics(self) -> dict:
        """
        Computes local metrics for the graph that specified in the local_metrics_registry.
    
        """
        results = {}
        for metric_name, metric_func in self.local_metrics_registry.items():
            try:
                results[metric_name] = metric_func()
            except Exception as e:
                results[metric_name] = f"Error: {e}"
        return results


    def _compute_global_metrics(self) -> dict:
        """
        Computes global metrics for the graph that specified in the global_metrics_registry.
        """
        results = {}
        for metric_name, metric_func in self.global_metrics_registry.items():
            try:
                results[metric_name] = metric_func(self.graph)
            except Exception as e:
                results[metric_name] = f"Error: {e}"
        return results
    
    def _compute_properties(self) -> dict:
        """
        Computes various properties of the graph using the registered property assessors.
        """
        results = {}
        for prop_name, prop_func in self.property_assessors.items():
            try:
                results[prop_name] = prop_func()
            except Exception as e:
                results[prop_name] = f"Error: {e}"
        return results

    ################# local metrics #################
    def _get_avg_in_degree(self) -> float:
        return sum(dict(self.graph.in_degree()).values()) / len(self.graph) if self.graph else 0

    def _get_avg_out_degree(self) -> float:
        return sum(dict(self.graph.out_degree()).values()) / len(self.graph) if self.graph else 0

    def _get_num_distributors(self) -> int:
        in_degrees = dict(self.graph.in_degree())
        out_degrees = dict(self.graph.out_degree())
        return len([node for node in self.graph if out_degrees[node] > in_degrees[node]])

    def _get_num_integrators(self) -> int:
        in_degrees = dict(self.graph.in_degree())
        out_degrees = dict(self.graph.out_degree())
        return len([node for node in self.graph if in_degrees[node] > out_degrees[node]])

    def _get_num_hubs(self) -> int:
        in_degrees = dict(self.graph.in_degree())
        out_degrees = dict(self.graph.out_degree())
        avg_in = sum(in_degrees.values()) / len(in_degrees) if in_degrees else 0
        avg_out = sum(out_degrees.values()) / len(out_degrees) if out_degrees else 0
        hubs = [node for node in self.graph if in_degrees[node] > 2 * avg_in and out_degrees[node] > 2 * avg_out]
        return len(hubs)

    ################# global metrics #################
    def _get_graph_density(self, G) -> float:
        """
        Computes the density of the graph.
        Density is defined as the ratio of the number of edges to the number of possible edges.
        """
        return nx.density(G)

    def _get_average_shortest_path_length(self, G) -> float:
        """
        Computes the average shortest path length of the graph.
        If the graph is not strongly connected, computes it for the largest strongly connected component.
        """
        if nx.is_strongly_connected(G):
            return nx.average_shortest_path_length(G)
        else:
            largest_scc = max(nx.strongly_connected_components(G), key=len)
            subgraph = G.subgraph(largest_scc)
            return nx.average_shortest_path_length(subgraph) if len(subgraph) > 1 else float('inf')

    def _get_global_clustering_coefficient(self, G) -> float:
        """
        Computes the global clustering coefficient of the graph.
        Note: the transitivity function has no weights in the calculation.
        """
        undirected = self._undirected_simple_view()
        return nx.transitivity(undirected)

    def _get_global_efficiency(self, G) -> float:
        """
        Computes the global efficiency of the graph.
        Efficiency is defined as the average of the inverse shortest path lengths between all pairs of nodes.
        Quantifies how efficiently information can be exchanged across the entire network.
        """
        n = len(G)
        if n <= 1:
            return 0
        inv_dist_sum = 0
        for u, v in itertools.permutations(G.nodes(), 2):
            try:
                d = nx.shortest_path_length(G, u, v)
                inv_dist_sum += 1 / d
            except nx.NetworkXNoPath:
                continue
        return inv_dist_sum / (n * (n - 1))

    def _get_modularity(self, G) -> float:
        """
        Computes the modularity of the graph using the Louvain method.
        Modularity measures the strength of division of a network into modules (communities).
        A high modularity indicates dense connections between nodes within modules but sparse connections between nodes in different modules.
        """
        undirected = G.to_undirected()
        partition = community_louvain.best_partition(undirected)
        return community_louvain.modularity(partition, undirected)

    def num_clusters(self, G) -> int:
        """
        Computes the number of clusters (communities) in the graph using the Louvain method.
        """
        undirected = G.to_undirected()
        partition = community_louvain.best_partition(undirected)
        return len(set(partition.values()))
    
    ################# property assessors #################
    # ---------- helpers ----------
    def _undirected_simple_view(self) -> nx.Graph:
        """Undirected simple view (weights ignored) for topology-type diagnostics."""
        UG = nx.Graph(self.graph.to_undirected())
        UG.remove_edges_from(nx.selfloop_edges(UG))
        return UG

    def _largest_cc(self, UG: nx.Graph) -> nx.Graph:
        if UG.number_of_nodes() == 0:
            return UG
        if nx.is_connected(UG):
            return UG
        return UG.subgraph(max(nx.connected_components(UG), key=len)).copy()

    def _degree_preserving_random(self, UG: nx.Graph) -> nx.Graph:
        """Configuration-model surrogate → simple graph (self-loops/multiedges removed)."""
        deg = [d for _, d in UG.degree()]
        CM = nx.configuration_model(deg, seed=random.randint(0, 10**9))
        H = nx.Graph(CM)                           # simple graph
        H.remove_edges_from(nx.selfloop_edges(H))
        # ensure connected component for path-length comparability
        if H.number_of_edges() == 0 or H.number_of_nodes() == 0:
            return H
        if not nx.is_connected(H):
            H = H.subgraph(max(nx.connected_components(H), key=len)).copy()
        return H
    

        # ---------- property: small-world ----------
    def _assess_small_world(self, R: int = 30) -> dict:
        """
        Humphries & Gurney σ = (C/C_rand) / (L/L_rand) on undirected simple giant component.
        """
        UG = self._undirected_simple_view()
        H = self._largest_cc(UG)
        if H.number_of_nodes() < 2 or H.number_of_edges() == 0:
            return {"is_small_world": False, "reason": "graph too small"}

        C = nx.transitivity(H)
        try:
            L = nx.average_shortest_path_length(H)
        except nx.NetworkXError:
            return {"is_small_world": False, "reason": "no paths in component"}

        Cr, Lr = [], []
        for _ in range(R):
            Rg = self._degree_preserving_random(H)
            if Rg.number_of_nodes() < 2 or Rg.number_of_edges() == 0:
                continue
            Cr.append(nx.transitivity(Rg))
            try:
                Lr.append(nx.average_shortest_path_length(Rg))
            except nx.NetworkXError:
                continue

        if not Cr or not Lr:
            return {"is_small_world": False, "reason": "null ensemble failed"}

        C_rand, L_rand = float(np.mean(Cr)), float(np.mean(Lr))
        sigma = (C / C_rand) / (L / L_rand) if C_rand > 0 and L_rand > 0 else 0.0

        # heuristic decision: C/C_rand > 1 and σ > 1
        is_sw = (C_rand > 0) and (L_rand > 0) and (C / C_rand > 1.2) and (sigma > 1.0)

        return {
            "is_small_world": bool(is_sw),
            "sigma": sigma,
            "C": C, "L": L,
            "C_rand_mean": C_rand, "L_rand_mean": L_rand,
            "C_over_Crand": C / C_rand if C_rand > 0 else None,
            "L_over_Lrand": L / L_rand if L_rand > 0 else None,
            "surrogates": R,
        }

    # ---------- property: random-like (ER-ish) ----------
    def _assess_random_like(self) -> dict:
        """
        Compare C and L to ER expectations using simple ratios.
        """
        UG = self._undirected_simple_view()
        H = self._largest_cc(UG)
        n = H.number_of_nodes()
        m = H.number_of_edges()
        if n < 2 or m == 0:
            return {"is_random_like": False, "reason": "graph too small"}
        k_mean = 2.0 * m / n
        p = k_mean / max(n - 1, 1)
        C = nx.transitivity(H)
        try:
            L = nx.average_shortest_path_length(H)
        except nx.NetworkXError:
            return {"is_random_like": False, "reason": "no paths in component"}

        C_ER = p
        L_ER = (np.log(n) / np.log(k_mean)) if k_mean > 1 else float("inf")
        c_ratio = C / C_ER if C_ER > 0 else float("inf")
        l_ratio = L / L_ER if L_ER and L_ER > 0 else float("inf")

        # heuristic: both ratios near 1 within ±20%
        is_rand = (0.8 <= c_ratio <= 1.2) and (0.8 <= l_ratio <= 1.2)
        return {
            "is_random_like": bool(is_rand),
            "C": C, "C_ER": C_ER, "C_ratio": c_ratio,
            "L": L, "L_ER": L_ER, "L_ratio": l_ratio,
        }

    # ---------- property: scale-free ----------
    def _assess_scale_free(self) -> dict:
        """
        Fit power-law tails for in/out-degree; needs 'powerlaw' package to be rigorous.
        """
        try:
            import powerlaw
        except Exception as e:
            return {"is_scale_free": False, "reason": f"powerlaw not available ({e})"}

        k_in = np.array([d for _, d in self.graph.in_degree()])
        k_out = np.array([d for _, d in self.graph.out_degree()])

        def fit_tail(x):
            x = x[x > 0]
            if len(x) < 50:
                return None
            fit = powerlaw.Fit(x, discrete=True)
            R_ln, p_ln = fit.distribution_compare("power_law", "lognormal", normalized_ratio=True)
            R_exp, p_exp = fit.distribution_compare("power_law", "exponential", normalized_ratio=True)
            return {
                "alpha": float(fit.alpha),
                "xmin": int(fit.xmin),
                "LR_power_vs_lognorm": float(R_ln), "p_lognorm": float(p_ln),
                "LR_power_vs_exp": float(R_exp), "p_exp": float(p_exp),
                "n_tail": int((x >= fit.xmin).sum()),
            }

        fin = fit_tail(k_in)
        fout = fit_tail(k_out)

        # simple decision: at least one tail favors power-law over both competitors
        def favors_power(res):
            if not res: return False
            return (res["LR_power_vs_lognorm"] > 0 and res["p_lognorm"] < 0.1) or \
                   (res["LR_power_vs_exp"] > 0 and res["p_exp"] < 0.1)

        is_sf = favors_power(fin) or favors_power(fout)
        return {"is_scale_free": bool(is_sf), "in_degree_fit": fin, "out_degree_fit": fout}

    # ---------- property: modular (community structure) ----------
    def _assess_modularity_flag(self) -> dict:
        """
        Use Louvain modularity Q on the undirected simple view, then threshold Q.
        """
        UG = self._undirected_simple_view()
        if UG.number_of_nodes() < 2 or UG.number_of_edges() == 0:
            return {"is_modular": False, "reason": "graph too small"}
        part = community_louvain.best_partition(UG)
        Q = community_louvain.modularity(part, UG)
        # heuristic threshold; many empirical nets have Q in 0.3–0.7 if modular
        return {"is_modular": bool(Q >= 0.3), "Q": float(Q), "num_communities": len(set(part.values()))}

    # ---------- property: hierarchical ----------
    def _assess_hierarchy(self) -> dict:
        """
        Check C(k) ~ k^{-beta} on the undirected view; beta ~ 1 suggests hierarchical organization.
        """
        UG = self._undirected_simple_view()
        if UG.number_of_nodes() < 3:
            return {"is_hierarchical": False, "reason": "graph too small"}
        C_local = nx.clustering(UG)
        deg = dict(UG.degree())
        Ck = defaultdict(list)
        for v in UG:
            if deg[v] >= 2:  # local clustering defined for k>=2
                Ck[deg[v]].append(C_local[v])
        if not Ck:
            return {"is_hierarchical": False, "reason": "no nodes with degree>=2"}
        k_vals = np.array(sorted(Ck.keys()))
        C_means = np.array([np.mean(Ck[k]) for k in k_vals])
        mask = (k_vals > 1) & (C_means > 0)
        if mask.sum() < 3:
            return {"is_hierarchical": False, "reason": "insufficient points for fit"}

        x = np.log(k_vals[mask]); y = np.log(C_means[mask])
        a, b = np.polyfit(x, y, 1)         # y ≈ a*x + b, slope=a ≈ -beta
        beta = -float(a)
        # rough R^2
        yhat = a * x + b
        ss_res = float(np.sum((y - yhat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

        is_h = (0.5 <= beta <= 1.5) and (r2 >= 0.6)
        return {"is_hierarchical": bool(is_h), "beta": beta, "r2_loglog": r2, "points_used": int(mask.sum())}





    def _store_metadata(self) -> dict:
        """
        Stores metadata about the graph, including type, thresholds, number of nodes, edges, name of the graph,
        """
        G = self.graph
        return({
            'graph_type': G.graph.get('graph_type', 'unknown'),
            'recording_type': G.graph.get('recording_type', 'unknown'),
            'window_ms': G.graph.get('window_ms', G.graph.get('window_size', 'unknown')),
            'threshold': G.graph.get('threshold', 'unknown'),
            'min_weight': G.graph.get('min_weight', 'unknown'),
            'sample_rate': G.graph.get('sample_rate', 'unknown'),
            'num_nodes': G.number_of_nodes(),
            'num_edges': G.number_of_edges(),
        })

    ################# end of class #################