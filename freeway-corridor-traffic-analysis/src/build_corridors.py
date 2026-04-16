from __future__ import annotations
import logging
from pathlib import Path
import pandas as pd
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger=logging.getLogger(__name__)


def build_corridors(metadata_path:str, output_path:str) -> pd.DataFrame:
    md=pd.read_csv(metadata_path)
    md=md.sort_values(['freeway','direction','abs_pm'])
    md['segment_id']=md.groupby(['freeway','direction']).cumcount()
    seg=(md.groupby(['freeway','direction','segment_id'])
           .agg(start_pm=('abs_pm','min'), end_pm=('abs_pm','max'), station_count=('station_id','count'))
           .reset_index())
    seg.to_csv(output_path, index=False)
    return seg
