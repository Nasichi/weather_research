"""Train and evaluate local post-processing models against raw NWP/AI forecasts.

    uv run python -m weather_research.train --site villingen --target t2m

Two-stage MOS:
  1. ridge regression per lead day on all models' forecasts of the target (linear blend
     + bias correction; gaps filled with the core-model mean)
  2. LightGBM learns the remaining (nonlinear, weather-dependent) error of stage 1, plus
     10%/90% quantiles for an 80% interval.

Hold-out test year: 2025-11-01 .. 2026-10-31 (a full seasonal cycle); training uses all
earlier data (archive starts Feb 2024).
"""

import argparse

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .dataset import build_dataset, feature_columns
from .paths import OUTPUTS, ROOT
from .sites import SITES, TARGET_TO_FCST_VAR

TEST_START, TEST_END = pd.Timestamp("2025-11-01", tz="UTC"), pd.Timestamp("2026-11-01", tz="UTC")
QUANTILES = (0.1, 0.9)
UNITS = {"t2m": "°C", "td2m": "°C", "ws10m": "m/s"}
# min. share of training rows a model must cover to enter the ridge stage; 0.3 admits AIFS
# (archive from Feb 2025), which beat 0.7 at every lead for Villingen t2m/td2m
RIDGE_MIN_COVERAGE = 0.3
CALENDAR = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]

LGB_PARAMS = dict(
    learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.7, reg_lambda=1.0, verbose=-1, n_jobs=-1,
)


def mae(e) -> float:
    return float(np.nanmean(np.abs(e)))


def rmse(e) -> float:
    return float(np.sqrt(np.nanmean(np.square(e))))


def fit_lgbm(X: pd.DataFrame, y: pd.Series, objective="regression", alpha=None) -> lgb.LGBMRegressor:
    """Early-stop on the last 15% of the training period, then refit on all of it."""
    times = X.index.unique().sort_values()
    cut = times[int(len(times) * 0.85)]
    tr, va = X.index < cut, X.index >= cut
    extra = {"alpha": alpha} if alpha is not None else {}
    m = lgb.LGBMRegressor(objective=objective, n_estimators=5000, **LGB_PARAMS, **extra)
    m.fit(X[tr], y[tr], eval_X=(X[va],), eval_y=(y[va],), callbacks=[lgb.early_stopping(200, verbose=False)])
    best = max(50, int((m.best_iteration_ or 500) * 1.1))
    final = lgb.LGBMRegressor(objective=objective, n_estimators=best, **LGB_PARAMS, **extra)
    final.fit(X, y)
    return final


def add_ridge_reference(train: pd.DataFrame, test: pd.DataFrame, models: list[str], var: str) -> list[str]:
    """Stage 1: per-lead ridge MOS. Writes column `ref_ridge` into train (in-sample) and test."""
    train["ref_ridge"], test["ref_ridge"] = np.nan, np.nan
    used = set()
    for d in sorted(train["lead"].unique()):
        trm, tem = (train["lead"] == d).to_numpy(), (test["lead"] == d).to_numpy()
        # models with good training coverage at this lead
        ms = [m for m in models if f"{m}__{var}" in train and train.loc[trm, f"{m}__{var}"].notna().mean() > RIDGE_MIN_COVERAGE]
        used |= set(ms)

        def X(g):
            x = pd.DataFrame({m: g[f"{m}__{var}"].fillna(g["core_mean"]) for m in ms}, index=g.index)
            return pd.concat([x, g[CALENDAR]], axis=1)

        r = Ridge(alpha=1.0).fit(X(train[trm]), train.loc[trm, "obs"])
        train.loc[trm, "ref_ridge"] = r.predict(X(train[trm]))
        test.loc[tem, "ref_ridge"] = r.predict(X(test[tem]))
    return sorted(used)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", choices=list(SITES), required=True)
    ap.add_argument("--target", default="t2m")
    args = ap.parse_args()
    site, target = SITES[args.site], args.target
    var, unit = TARGET_TO_FCST_VAR[target], UNITS[target]

    df = build_dataset(site, target)
    df = df[df["obs"].notna() & df["core_mean"].notna()]
    train = df[df.index < TEST_START].copy()
    test = df[(df.index >= TEST_START) & (df.index < TEST_END)].copy()

    raw_models = [m for m in site.models if f"{m}__{var}" in df]
    ridge_models = add_ridge_reference(train, test, raw_models, var)
    feats = feature_columns(train)  # includes ref_ridge
    print(f"== {site.name} | {target} [{unit}] | train {train.index.min():%Y-%m-%d}..{train.index.max():%Y-%m-%d} "
          f"({len(train):,} rows) | test {len(test):,} rows | {len(feats)} features")
    print(f"   ridge stage uses: {', '.join(ridge_models)}")

    # Stage 2: LightGBM on the ridge residual
    resid = train["obs"] - train["ref_ridge"]
    model = fit_lgbm(train[feats], resid)
    test["pred_lgbm"] = test["ref_ridge"] + model.predict(test[feats])
    for q in QUANTILES:
        qm = fit_lgbm(train[feats], resid, objective="quantile", alpha=q)
        test[f"pred_q{int(q * 100)}"] = test["ref_ridge"] + qm.predict(test[feats])
    (ROOT / "models").mkdir(exist_ok=True)
    model.booster_.save_model(ROOT / "models" / f"{site.key}_{target}_lgbm.txt")

    # --- scores by lead ----------------------------------------------------------------
    raw_mae, rows = {}, []
    for d, g in test.groupby("lead"):
        raw_mae[d] = {m: mae(g[f"{m}__{var}"] - g["obs"]) for m in raw_models
                      if g[f"{m}__{var}"].notna().mean() > 0.8}  # skip models mostly missing in test
        best = min(raw_mae[d], key=raw_mae[d].get)
        rows.append({
            "lead": d, "n": len(g), "best_raw_model": best, "best_raw": raw_mae[d][best],
            "core_mean": mae(g["core_mean"] - g["obs"]), "ridge_mos": mae(g["ref_ridge"] - g["obs"]),
            "lgbm": mae(g["pred_lgbm"] - g["obs"]), "lgbm_rmse": rmse(g["pred_lgbm"] - g["obs"]),
            "best_raw_rmse": rmse(g[f"{best}__{var}"] - g["obs"]),
            "q10_q90_coverage": float(((g["obs"] >= g["pred_q10"]) & (g["obs"] <= g["pred_q90"])).mean()),
            "q10_q90_width": float((g["pred_q90"] - g["pred_q10"]).mean()),
        })
    scores = pd.DataFrame(rows).set_index("lead")
    per_model = pd.DataFrame(raw_mae)  # models x leads
    OUTPUTS.mkdir(exist_ok=True)
    scores.to_csv(OUTPUTS / f"scores_{site.key}_{target}.csv")
    per_model.to_csv(OUTPUTS / f"raw_mae_{site.key}_{target}.csv")

    show = scores[["best_raw_model", "best_raw", "core_mean", "ridge_mos", "lgbm"]].copy()
    show["gain vs best raw"] = (1 - scores["lgbm"] / scores["best_raw"]).map("{:.0%}".format)
    print(f"\nMAE [{unit}] on test year, by lead day:")
    print(show.round(2).to_string())
    print(f"\nRaw model MAE [{unit}] by lead day (sorted by day 1):")
    print(per_model.sort_values(1).round(2).to_string(na_rep="-"))
    print(f"\n80% interval (q10-q90): coverage {scores['q10_q90_coverage'].mean():.0%} (nominal 80%), "
          f"mean width {scores['q10_q90_width'].mean():.2f} {unit}")
    imp = pd.Series(model.booster_.feature_importance("gain"), index=feats).sort_values(ascending=False)
    print("\nTop stage-2 features (gain share):")
    print((imp / imp.sum()).head(10).round(3).to_string())

    # --- plot --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    for m, s in per_model.iterrows():
        s = s.dropna()
        ax.plot(s.index, s.values, color="0.78", lw=1, marker=".")
        ax.annotate(m, (s.index[-1], s.values[-1]), fontsize=7, color="0.45", xytext=(3, 0),
                    textcoords="offset points", va="center")
    ax.plot(scores.index, scores["core_mean"], color="tab:blue", lw=2, marker="o", label="core multi-model mean")
    ax.plot(scores.index, scores["ridge_mos"], color="tab:orange", lw=2, marker="o", label="stage 1: ridge MOS")
    ax.plot(scores.index, scores["lgbm"], color="tab:red", lw=2.5, marker="o", label="stage 2: + LightGBM")
    ax.set(xlabel="lead day", ylabel=f"MAE [{unit}]", xticks=scores.index, xlim=(0.8, scores.index.max() + 0.9),
           title=f"{site.name}\n{target}, test {TEST_START:%Y-%m} .. {TEST_END - pd.Timedelta(days=1):%Y-%m}")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUTS / f"mae_{site.key}_{target}.png", dpi=120)
    print(f"\nsaved outputs/scores_{site.key}_{target}.csv, raw_mae_{site.key}_{target}.csv, mae_{site.key}_{target}.png")


if __name__ == "__main__":
    main()
