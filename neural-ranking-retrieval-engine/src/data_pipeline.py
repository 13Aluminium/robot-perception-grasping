import argparse, numpy as np, pandas as pd

def generate(rows:int)->pd.DataFrame:
    rng=np.random.default_rng(42)
    df=pd.DataFrame({
        'user_id': rng.integers(0, 50000, size=rows),
        'item_id': rng.integers(0, 20000, size=rows),
        'click': rng.binomial(1, 0.2, size=rows),
        'dwell_time': rng.gamma(2.0, 15.0, size=rows),
        'purchase': rng.binomial(1, 0.03, size=rows),
        'query_len': rng.integers(1, 8, size=rows),
        'price': rng.normal(50, 20, size=rows).clip(1, 500),
    })
    return df
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--rows', type=int, default=1000000); ap.add_argument('--output', required=True); a=ap.parse_args()
    df=generate(a.rows); df.to_csv(a.output, index=False)
