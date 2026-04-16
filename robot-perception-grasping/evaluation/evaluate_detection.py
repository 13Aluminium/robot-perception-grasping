import numpy as np

def compute_map(pred_scores, true_positives):
    order=np.argsort(-np.array(pred_scores))
    tp=np.array(true_positives)[order]
    prec=np.cumsum(tp)/(np.arange(len(tp))+1)
    return float(prec.mean())
