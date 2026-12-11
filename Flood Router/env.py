"""Road network where roads can close while the vehicle is delivering."""
import networkx as nx, numpy as np, torch

class RoadEnv:
    def __init__(self, side=6, stops=7, p_close=0.5, seed=None):
        self.side, self.stops, self.p_close = side, stops, p_close
        self.rng = np.random.default_rng(seed)

    def reset(self):
        g = nx.convert_node_labels_to_integers(nx.grid_2d_graph(self.side, self.side))
        n = g.number_of_nodes()
        self.pos = np.array([divmod(i, self.side) for i in range(n)], float)
        self.pos += self.rng.uniform(-.3, .3, self.pos.shape)
        for u, v in g.edges:
            g[u][v]["w"] = float(np.linalg.norm(self.pos[u] - self.pos[v]) / self.side)
        self.g = g
        pick = self.rng.choice(n, self.stops + 1, replace=False)
        self.at, self.todo = int(pick[0]), set(map(int, pick[1:]))
        self._update()
        return self

    def _update(self):
        self.dist = nx.single_source_dijkstra_path_length(self.g, self.at, weight="w")

    def close(self, u, v):
        """Close a road unless that would cut the network apart."""
        if not self.g.has_edge(u, v): return False
        data = self.g[u][v]
        self.g.remove_edge(u, v)
        if not nx.is_connected(self.g):
            self.g.add_edge(u, v, **data); return False
        self._update(); return True

    def step(self, target):
        cost = self.dist[target]
        self.at = target
        self.todo.discard(target)
        if self.rng.random() < self.p_close:
            edges = list(self.g.edges)
            self.close(*edges[self.rng.integers(len(edges))])
        self._update()
        return -cost, not self.todo

    def obs(self):
        n = self.g.number_of_nodes()
        x = torch.zeros(n, 5)
        x[:, :2] = torch.tensor(self.pos / self.side, dtype=torch.float)
        x[self.at, 2] = 1
        x[list(self.todo), 3] = 1
        x[:, 4] = torch.tensor([self.dist[i] for i in range(n)])
        e = torch.tensor(list(self.g.edges)).t()
        return x, torch.cat([e, e.flip(0)], 1)
