"""
Data Extraction and Normalization Pipeline (Andhra Pradesh, 2019 baseline).

Builds the closed three-bloc universe (q_s + B_s + C_s = 1) and the
fragmentation index theta_s = B_s / (B_s + C_s) used throughout the paper.
"""
import pandas as pd
import numpy as np


def prepare_baseline_2019(csv_path):
    df = pd.read_csv(csv_path)
    df['Total_Votes'] = (df['Winner votes'] / (df['Winner vote share %'] / 100.0)).astype(int)
    df['Runner_up_share'] = (df['Runner-up votes'] / df['Total_Votes']) * 100.0

    ysrcp_raw, tdp_raw, jsp_raw = [], [], []
    for _, row in df.iterrows():
        y, t, j = 0.0, 0.0, 0.0
        if row['Winner party'] == 'YSRCP': y = row['Winner vote share %']
        elif row['Winner party'] == 'TDP': t = row['Winner vote share %']
        elif row['Winner party'] == 'JSP': j = row['Winner vote share %']

        if row['Runner-up party'] == 'YSRCP': y = row['Runner_up_share']
        elif row['Runner-up party'] == 'TDP': t = row['Runner_up_share']
        elif row['Runner-up party'] == 'JSP': j = row['Runner_up_share']

        if j == 0.0:
            residual = 100.0 - (y + t)
            j = max(0.0, residual - 4.0)

        ysrcp_raw.append(y); tdp_raw.append(t); jsp_raw.append(j)

    df['q_raw'] = ysrcp_raw
    df['B_raw'] = tdp_raw
    df['C_raw'] = jsp_raw

    tot = df['q_raw'] + df['B_raw'] + df['C_raw']
    df['q'] = df['q_raw'] / tot
    df['B'] = df['B_raw'] / tot
    df['C'] = df['C_raw'] / tot
    df['theta'] = (df['B'] / (df['B'] + df['C'])).fillna(1.0)
    return df
