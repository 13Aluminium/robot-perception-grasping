from __future__ import annotations
import logging
from pathlib import Path
import pandas as pd
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger=logging.getLogger(__name__)

import re

def parse_fwy_dir(value:str):
    m=re.search(r'(I[- ]?\d+|SR[- ]?\d+)\s*([NSEW])', str(value).upper())
    return (m.group(1).replace(' ','').replace('-', ''), m.group(2)) if m else (None,None)

def process_closures(input_excel:str, output_csv:str) -> pd.DataFrame:
    df=pd.read_excel(input_excel)
    df=df[df['status'].astype(str).str.contains('approved', case=False, na=False)].copy()
    fwy_dir=df['fwy_dir'].apply(parse_fwy_dir)
    df['freeway']=[x[0] for x in fwy_dir]; df['direction']=[x[1] for x in fwy_dir]
    df['lanes_closed_pct']=df['lanes_closed']/df['total_lanes']
    df['start_time']=pd.to_datetime(df['start_time']); df['end_time']=pd.to_datetime(df['end_time'])
    rows=[]
    for _,r in df.iterrows():
        for hr in pd.date_range(r['start_time'].floor('H'), r['end_time'].floor('H'), freq='H'):
            x=r.to_dict(); x['hour']=hr; rows.append(x)
    out=pd.DataFrame(rows)
    out.to_csv(output_csv, index=False)
    return out
