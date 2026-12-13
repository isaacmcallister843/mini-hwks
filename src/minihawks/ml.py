"""Labelling, resampling and model-training helpers (phase 1).

The small helpers are unchanged from notebook.ipynb. The two cross-validation
functions were reworked after review; differences from the notebook versions:

* No hidden notebook global (``unique_days``): training days come from ``df``.
* Permutation importance is measured on each fold's *held-out* days and
  averaged. The notebook measured it on the training data, which rewards
  features the model memorised rather than ones that generalise.
* ``create_model_class`` trains the final model the same way as the CV models
  (undersampled) unless ``undersample_final=False``. The notebook's final
  models skipped undersampling, so their probabilities were not calibrated
  like the ones the CV scores describe.
* Undersampling uses ``target_col`` (it was hard-wired to "dir").
* XGBoost settings live in one place (``XGB_PARAMS``).
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, f1_score, mean_squared_error,
                             precision_recall_fscore_support, r2_score)

__all__ = [
    "quick_under_sample", "make_dir_labels", "hist_check_permutation",
    "build_datasets", "train_hist_grad", "predict_helper",
    "create_model_vol_forcast", "create_model_class", "day_folds", "XGB_PARAMS",
]


def _xgb():
    # Imported lazily so the rest of minihawks works without xgboost installed.
    from xgboost import XGBClassifier, XGBRegressor
    return XGBClassifier, XGBRegressor


def quick_under_sample(df, target_col='dir', random_state=0):
    """
    Simple random undersampling for binary targets.
    Keeps min-class count from each class.
    """
    rng = np.random.default_rng(random_state)
    classes = df[target_col].unique()
    if len(classes) != 2:
        return df

    counts = df[target_col].value_counts()
    n_min = counts.min()

    keep_idx = []
    for c in classes:
        idx_c = df.index[df[target_col] == c].to_numpy()
        if len(idx_c) > n_min:
            keep_idx.extend(rng.choice(idx_c, size=n_min, replace=False))
        else:
            keep_idx.extend(idx_c)

    return df.loc[keep_idx].sample(frac=1, random_state=random_state).reset_index(drop=True)


def make_dir_labels(df, dir_indicator='5s_price_delta', epsilon=0.02):
    """
    Adds 'dir' column:
      1 if indicator > epsilon
     -1 if indicator < -epsilon
      0 otherwise
    """
    out = df.copy()
    out["dir"] = 0
    out.loc[out[dir_indicator] > epsilon, "dir"] = 1
    out.loc[out[dir_indicator] < -epsilon, "dir"] = -1
    return out

def hist_check_permutation(X_t, y_t, val): 
    clf = HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.05,
        max_iter=200,
        random_state=0
    )
    clf.fit(X_t, y_t)

    perm = permutation_importance(
        clf, 
        val.drop(columns=["dir"]), 
        val["dir"].astype(int), 
        n_repeats=5,
        random_state=0,
        scoring="accuracy"
    )

    n_repeats = perm["importances"].shape[1]   # number of permutation repeats

    importances = pd.DataFrame({
        "feature": X_t.columns,
        "importance_mean": perm["importances_mean"],
        "importance_std": perm["importances_std"],
    })

    # standard error
    importances["SE"] = importances["importance_std"] / np.sqrt(n_repeats)

    # avoid divide-by-zero for constant importances
    importances["t_stat"] = importances["importance_mean"] / importances["SE"].replace(0, np.nan)

    # two-sided p-value
    importances["p_value"] = 2 * (1 - norm.cdf(np.abs(importances["t_stat"])))

    # significance at 95%
    importances["significant_99"] = importances["p_value"] < 0.01

    # Sort by mean importance
    importances = importances.sort_values("importance_mean", ascending=False)

    return importances



def build_datasets(df, cols_volatility, cols_direction, target_col="dir", random_state=0):
    """
    From df with 'dir':
      volatility dataset: dir in {0,1} (collapse -1 -> 1)
      direction dataset: dir in {-1,1} (drop zeros)
    """
    # volatility
    df_vol = df.loc[:, cols_volatility + [target_col]].copy()
    df_vol.loc[df_vol[target_col] == -1, target_col] = 1
    df_vol = df_vol.sample(frac=1, random_state=random_state).reset_index(drop=True)
    df_vol = quick_under_sample(df_vol, target_col, random_state=random_state)

    # direction
    df_dir = df.loc[:, cols_direction + [target_col]].copy()
    df_dir = df_dir[df_dir[target_col] != 0]
    df_dir = df_dir.sample(frac=1, random_state=random_state).reset_index(drop=True)

    return df_vol, df_dir


def train_hist_grad(df_t, df_v, target_col="dir", conf_cut=0.6, random_state=0):
    """
    Train HistGradientBoostingClassifier and return metrics dict:
      - full validation metrics
      - confident subset metrics (max proba >= conf_cut)
    """
    X_t = df_t.drop(columns=[target_col])
    y_t = df_t[target_col].astype(int)

    X_v = df_v.drop(columns=[target_col])
    y_v = df_v[target_col].astype(int)

    clf = HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.05,
        max_iter=200,
        random_state=random_state
    )
    clf.fit(X_t, y_t)

    probs = clf.predict_proba(X_v)
    classes_ = clf.classes_
    y_pred = classes_[probs.argmax(axis=1)]

    # full metrics
    acc = accuracy_score(y_v, y_pred)
    prec, rec, f1, support = precision_recall_fscore_support(
        y_v, y_pred, labels=classes_, zero_division=0
    )

    # confident subset
    max_prob = probs.max(axis=1)
    mask_conf = max_prob >= conf_cut
    frac_kept = mask_conf.mean()

    if mask_conf.any():
        y_v_conf = y_v.to_numpy()[mask_conf]
        y_pred_conf = y_pred[mask_conf]
        acc_conf = accuracy_score(y_v_conf, y_pred_conf)

        prec_c, rec_c, f1_c, support_c = precision_recall_fscore_support(
            y_v_conf, y_pred_conf, labels=classes_, zero_division=0
        )
    else:
        acc_conf = np.nan
        prec_c = rec_c = f1_c = np.full(len(classes_), np.nan)
        support_c = np.full(len(classes_), 0)

    metrics = {
        "acc": acc,
        "acc_conf": acc_conf,
        "frac_conf_kept": frac_kept,
    }

    # per-class
    for i, c in enumerate(classes_):
        metrics[f"prec_{c}"] = prec[i]
        metrics[f"rec_{c}"]  = rec[i]
        metrics[f"f1_{c}"]   = f1[i]
        metrics[f"supp_{c}"] = support[i]

        metrics[f"prec_conf_{c}"] = prec_c[i]
        metrics[f"rec_conf_{c}"]  = rec_c[i]
        metrics[f"f1_conf_{c}"]   = f1_c[i]
        metrics[f"supp_conf_{c}"] = support_c[i]

    return metrics


def predict_helper(df, model, classif = True): 
    features = model.feature_names_in_
    X = df[features]
    if classif: 
        return model.predict_proba(X)
    else: 
        return model.predict(X)


XGB_PARAMS = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8)


def day_folds(dates, n_folds, seed=0):
    """Split the unique dates into ``n_folds`` groups at random (reproducible)."""
    days = np.array(sorted(pd.unique(dates)))
    np.random.default_rng(seed).shuffle(days)
    return np.array_split(days, n_folds)


def _oof_importance(model, X_test, y_test, n_repeats, seed):
    perm = permutation_importance(model, X_test, y_test, n_repeats=n_repeats,
                                  random_state=seed, n_jobs=-1)
    return perm.importances_mean


def _importance_frame(feature_list, per_fold):
    arr = np.vstack(per_fold)
    return pd.DataFrame({
        "feature": feature_list,
        "importance_mean": arr.mean(axis=0),
        "importance_std": arr.std(axis=0, ddof=1) if len(arr) > 1 else np.nan,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)


def create_model_vol_forcast(feature_list, target_col, fold_assignments, df, quantile=0.5,
                             n_repeats=5, seed=0, verbose=True):
    """Quantile XGBoost regression with leave-days-out CV.

    Returns (final_model fitted on all data, per-fold metrics, out-of-fold
    permutation importance).
    """
    _, XGBRegressor = _xgb()
    make = lambda: XGBRegressor(objective="reg:quantileerror", quantile_alpha=quantile,
                                random_state=seed, **XGB_PARAMS)
    X, y = df[feature_list], df[target_col]
    results, imps = [], []
    for fold_idx, test_days in enumerate(fold_assignments):
        test_mask = df["date"].isin(test_days)
        model = make().fit(X[~test_mask], y[~test_mask])
        y_pred = model.predict(X[test_mask])
        results.append({"fold": fold_idx,
                        "r2": r2_score(y[test_mask], y_pred),
                        "mse": mean_squared_error(y[test_mask], y_pred)})
        imps.append(_oof_importance(model, X[test_mask], y[test_mask], n_repeats, seed))
    res_df = pd.DataFrame(results)
    if verbose:
        print("Average R2:", res_df["r2"].mean(), "Std:", res_df["r2"].std())
        print("Avg mse:", res_df["mse"].mean(), "Std:", res_df["mse"].std())
    return make().fit(X, y), res_df, _importance_frame(feature_list, imps)


def create_model_class(feature_list, target_col, fold_assignments, df, conf_threshold=0.7,
                       undersample_final=True, n_repeats=5, seed=0, verbose=True):
    """XGBoost classifier with leave-days-out CV and undersampled training folds.

    Returns (final_model, per-fold metrics, out-of-fold permutation importance).
    ``acc_confident`` is accuracy on test rows whose top class probability is at
    least ``conf_threshold``; ``coverage_confident`` is the share of such rows.
    """
    XGBClassifier, _ = _xgb()
    make = lambda: XGBClassifier(tree_method="hist", random_state=seed, **XGB_PARAMS)
    results, imps = [], []
    for fold_idx, test_days in enumerate(fold_assignments):
        test_mask = df["date"].isin(test_days)
        df_train = quick_under_sample(df[~test_mask], target_col, random_state=seed)
        df_test = df[test_mask]
        X_test, y_test = df_test[feature_list], df_test[target_col]
        model = make().fit(df_train[feature_list], df_train[target_col])
        probs = model.predict_proba(X_test)
        y_pred = model.classes_[probs.argmax(axis=1)]
        conf = probs.max(axis=1) >= conf_threshold
        results.append({
            "fold": fold_idx,
            "accuracy": accuracy_score(y_test, y_pred),
            "f1_macro": f1_score(y_test, y_pred, average="macro"),
            "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
            "per_class_accuracy": {c: accuracy_score(y_test[y_test == c], y_pred[y_test == c])
                                   if (y_test == c).any() else np.nan for c in model.classes_},
            "acc_confident": accuracy_score(y_test[conf], y_pred[conf]) if conf.any() else np.nan,
            "coverage_confident": conf.mean(),
        })
        imps.append(_oof_importance(model, X_test, y_test, n_repeats, seed))
    res_df = pd.DataFrame(results)
    if verbose:
        for col in ["accuracy", "f1_macro", "f1_weighted", "acc_confident"]:
            print(f"Average {col}:", res_df[col].mean(), "Std:", res_df[col].std())
        print("Avg confident coverage:", res_df["coverage_confident"].mean())
    final_df = quick_under_sample(df, target_col, random_state=seed) if undersample_final else df
    final = make().fit(final_df[feature_list], final_df[target_col])
    return final, res_df, _importance_frame(feature_list, imps)
