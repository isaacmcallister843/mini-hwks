"""Exploratory-analysis helpers from notebook.ipynb (verbatim)."""
import numpy as np
import pandas as pd

__all__ = ["correlated_pairs", "quantile_filter", "bin_by_x", "quantile_hist",
           "drop_correlated"]


def correlated_pairs(corr, threshold=0.3, abs_val=True):
    use_cols = corr.columns.tolist()
    pairs = []
    for i, col1 in enumerate(use_cols):
        for j, col2 in enumerate(use_cols):
            if j <= i:
                continue  # ensure each pair only once

            val = corr.loc[col1, col2]

            # threshold condition
            if abs_val:
                cond = abs(val) > threshold
            else:
                cond = val > threshold

            if cond:
                pairs.append((col1, col2, val))

    # Build dataframe
    result_df = pd.DataFrame(pairs, columns=['feature_1', 'feature_2', 'correlation'])
    result_df = result_df.sort_values('correlation', ascending=False).reset_index(drop=True)

    return result_df


def quantile_filter(x,y, a=.05): 
    x_low, x_high = x.quantile(a), x.quantile(1-a)
    y_low, y_high = y.quantile(a), y.quantile(1-a)

    mask = (x.between(x_low, x_high)) & (y.between(y_low, y_high))
    return x[mask],  y[mask] 

def bin_by_x(x,y): 
        
    df = pd.DataFrame({"x": x, "y": y})
    df = df.dropna()

    # 50 bins usually works well for microstructure features
    df["x_bin"] = pd.cut(df["x"], bins=50)

    grouped = df.groupby("x_bin")["y"].mean()

    x_t = [i.mid for i in grouped.index]

    return x_t, grouped 

def quantile_hist(vec, a=.05):
    import seaborn as sns  # optional dependency (viz extra)
    q_low, q_high = vec.quantile([a, 1-a])
    vec_q = vec[vec.between(q_low, q_high)]
    return sns.histplot(vec_q, kde=False, bins=50, stat="density")


def drop_correlated(corr_matrix, threshold=0.8):
    """Columns to drop so no kept pair has correlation above ``threshold``.

    Same logic as the notebook's "Remove highly correlated features" cell,
    including the preference order: exp_arrivals_* first, then *_comp*, then the rest.
    """
    cols = corr_matrix.columns.tolist()
    exp_cols = [c for c in cols if c.startswith("exp_arrivals_")]
    comp_cols = [c for c in cols if "_comp" in c and c not in exp_cols]
    other = [c for c in cols if c not in exp_cols and c not in comp_cols]
    corr_matrix = corr_matrix[exp_cols + comp_cols + other]
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    return [column for column in upper.columns if any(upper[column] > threshold)]
