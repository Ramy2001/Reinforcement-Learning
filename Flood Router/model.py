import torch, torch.nn as nn
from torch_geometric.data import Data, Batch
from torch_geometric.nn import SAGEConv, global_mean_pool

class Policy(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.convs = nn.ModuleList([SAGEConv(5, h), SAGEConv(h, h), SAGEConv(h, h)])
        self.actor = nn.Sequential(nn.Linear(h + 5, h), nn.ReLU(), nn.Linear(h, 1))
        self.critic = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, obs):
        b = Batch.from_data_list([Data(x=x, edge_index=e) for x, e in obs])
        z = b.x
        for c in self.convs: z = torch.relu(c(z, b.edge_index))
        score = self.actor(torch.cat([z, b.x], 1)).view(b.num_graphs, -1)
        todo = b.x[:, 3].view(b.num_graphs, -1) > 0
        logits = score.masked_fill(~todo, -1e9)   # only open deliveries are allowed
        return torch.distributions.Categorical(logits=logits), self.critic(global_mean_pool(z, b.batch)).squeeze(1)
