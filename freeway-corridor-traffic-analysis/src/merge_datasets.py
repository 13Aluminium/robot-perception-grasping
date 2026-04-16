from __future__ import annotations
import logging
from pathlib import Path
import pandas as pd
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger=logging.getLogger(__name__)


def merge_datasets(hourly_path:str, corridors_path:str, closures_path:str, output_path:str) -> pd.DataFrame:
    hourly=pd.read_csv(hourly_path, parse_dates=['hour'])
    corridors=pd.read_csv(corridors_path)
    closures=pd.read_csv(closures_path, parse_dates=['hour'])
    merged=hourly.merge(corridors, how='left', left_on='col_1', right_on='segment_id')
    merged=merged.merge(closures, how='left', on=['freeway','direction','hour'])
    merged['postmile_overlap']=((merged['start_pm_y']<=merged['end_pm_x']) & (merged['end_pm_y']>=merged['start_pm_x'])).fillna(False)
    merged=merged[(merged['postmile_overlap']) | (merged['closure_id'].isna())]
    merged.to_csv(output_path, index=False)
    return merged
