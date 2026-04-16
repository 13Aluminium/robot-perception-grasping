import numpy as np

def ndcg_at_k(rels, k=10):
    rels=np.array(rels[:k])
    gains=(2**rels-1)/np.log2(np.arange(2, len(rels)+2))
    return float(gains.sum())

def mrr(ranks):
    return float(np.mean([1.0/r for r in ranks]))

def precision_at_k(labels, k=10):
    return float(np.mean(labels[:k]))
