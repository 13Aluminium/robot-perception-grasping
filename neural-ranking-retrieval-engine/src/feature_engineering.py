import argparse, pandas as pd

def build_features(df:pd.DataFrame)->pd.DataFrame:
    out=df.copy()
    out['engagement']=out['click']*1.0 + out['purchase']*3.0 + out['dwell_time']/60.0
    for i in range(50):
        out[f'feat_{i}']=(out['user_id']%(i+3) + out['item_id']%(i+5))*0.01
    return out
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--input', required=True); ap.add_argument('--output', required=True); a=ap.parse_args()
    df=pd.read_csv(a.input); build_features(df).to_parquet(a.output, index=False)
