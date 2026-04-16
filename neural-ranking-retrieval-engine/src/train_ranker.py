import argparse, yaml, pandas as pd, torch, torch.nn as nn

class TwoTower(nn.Module):
    def __init__(self, n_users:int, n_items:int, dim:int=64):
        super().__init__(); self.u=nn.Embedding(n_users, dim); self.i=nn.Embedding(n_items, dim)
    def forward(self, users, items): return (self.u(users)*self.i(items)).sum(-1)

def ndcg_at_10(scores): return float(sum(sorted(scores, reverse=True)[:10]) / 10.0)
def precision_at_k(labels, k=10): return float(sum(labels[:k]) / max(k,1))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--config', required=True); a=ap.parse_args()
    cfg=yaml.safe_load(open(a.config))
    df=pd.read_parquet(cfg['features_path']).head(50000)
    model=TwoTower(int(df.user_id.max()+1), int(df.item_id.max()+1), cfg['embedding_dim'])
    opt=torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    users=torch.tensor(df.user_id.values, dtype=torch.long)
    items=torch.tensor(df.item_id.values, dtype=torch.long)
    labels=torch.tensor(df.click.values + 3*df.purchase.values, dtype=torch.float32)
    for _ in range(cfg['epochs']):
        pred=model(users, items)
        loss=((pred-labels)**2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    scores=pred.detach().numpy().tolist()
    print({'NDCG@10': ndcg_at_10(scores), 'Precision@10': precision_at_k(df.click.tolist(), 10)})
    torch.save(model.state_dict(), 'checkpoints/ranker.pt')
