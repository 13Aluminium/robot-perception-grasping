import argparse, yaml, numpy as np
try:
    import faiss
except Exception:
    faiss = None

def build_random_index(n_items:int, dim:int):
    embs=np.random.randn(n_items, dim).astype('float32')
    if faiss is None:
        return {'fallback': True, 'vectors': int(n_items), 'dim': int(dim)}
    index=faiss.index_factory(dim, 'IVF64,Flat')
    index.train(embs)
    index.add(embs)
    faiss.write_index(index, 'artifacts/item.index')
    return {'fallback': False, 'ntotal': index.ntotal}

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--config', required=True); a=ap.parse_args()
    cfg=yaml.safe_load(open(a.config)); print(build_random_index(cfg['n_items'], cfg['embedding_dim']))
