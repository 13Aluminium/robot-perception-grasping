from __future__ import annotations
import logging
from pathlib import Path
import pandas as pd
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger=logging.getLogger(__name__)

PEMS_COLS = [f'col_{i}' for i in range(52)]
FLOW_COL='col_9'; SPEED_COL='col_11'; OCC_COL='col_10'; TS_COL='col_0'; STATION_COL='col_1'

def aggregate_to_hourly(input_path:str, output_path:str) -> pd.DataFrame:
    df=pd.read_csv(input_path, header=None, names=PEMS_COLS)
    df[TS_COL]=pd.to_datetime(df[TS_COL], errors='coerce')
    df['hour']=df[TS_COL].dt.floor('H')
    hourly=(df.groupby([STATION_COL,'hour'], dropna=True)
              .agg(flow=(FLOW_COL,'sum'), speed=(SPEED_COL,'mean'), occupancy=(OCC_COL,'mean'))
              .reset_index())
    hourly.to_csv(output_path, index=False)
    logger.info('saved %s rows to %s', len(hourly), output_path)
    return hourly
