import argparse, torch
from env import RoadEnv
from model import Policy

p = argparse.ArgumentParser(); p.add_argument("--iters", type=int, default=200)
args = p.parse_args()
torch.manual_seed(0)
net = Policy(); opt = torch.optim.Adam(net.parameters(), 1e-3)
envs = [RoadEnv(seed=i).reset() for i in range(64)]
T = envs[0].stops
for it in range(args.iters):
    obs, acts, logp, vals, rews = [], [], [], [], []
    for e in envs: e.reset()
    for t in range(T):
        o = [e.obs() for e in envs]
        with torch.no_grad(): d, v = net(o)
        a = d.sample()
        rews.append(torch.tensor([e.step(int(i))[0] for e, i in zip(envs, a)]))
        obs += o; acts.append(a); logp.append(d.log_prob(a)); vals.append(v)
    ret = torch.stack(rews).flip(0).cumsum(0).flip(0).flatten().float()
    acts, logp = torch.cat(acts), torch.cat(logp)
    adv = ret - torch.cat(vals); adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    for _ in range(4):
        for idx in torch.randperm(len(ret)).split(128):
            d, v = net([obs[i] for i in idx])
            r = (d.log_prob(acts[idx]) - logp[idx]).exp()
            loss = (-torch.min(r * adv[idx], r.clamp(.8, 1.2) * adv[idx]).mean()
                    + .5 * (v - ret[idx]).pow(2).mean() - .01 * d.entropy().mean())
            opt.zero_grad(); loss.backward(); opt.step()
    if it % 10 == 0 or it == args.iters - 1:
        print(it, "avg route length", round(-ret[:64].mean().item(), 3), flush=True)
        torch.save(net.state_dict(), "policy.pt")
