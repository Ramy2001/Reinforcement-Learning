import torch, networkx as nx
from ortools.constraint_solver import pywrapcp, routing_enums_pb2
from model import Policy

def nearest(env):
    return min(env.todo, key=env.dist.get)

def ortools(env):
    """Re-solve the remaining tour on the current network, take its first stop."""
    nodes = [env.at, *sorted(env.todo)]
    D = [[int(1e4 * d[b]) for b in nodes] for d in
         (nx.single_source_dijkstra_path_length(env.g, a, weight="w") for a in nodes)]
    for row in D: row[0] = 0          # no need to drive back
    man = pywrapcp.RoutingIndexManager(len(nodes), 1, 0)
    r = pywrapcp.RoutingModel(man)
    cb = r.RegisterTransitCallback(lambda i, j: D[man.IndexToNode(i)][man.IndexToNode(j)])
    r.SetArcCostEvaluatorOfAllVehicles(cb)
    s = pywrapcp.DefaultRoutingSearchParameters()
    s.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    sol = r.SolveWithParameters(s)
    return nodes[man.IndexToNode(sol.Value(r.NextVar(r.Start(0))))]

def load_rl(path="policy.pt"):
    net = Policy(); net.load_state_dict(torch.load(path)); net.eval()
    def rl(env):
        with torch.no_grad(): return int(net([env.obs()])[0].probs.argmax())
    return rl
