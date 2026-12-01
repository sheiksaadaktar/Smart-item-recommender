"""
train.py
--------
Run this ONCE:   python train.py            (all categories)
             or: python train.py Laptops    (only one category)

For each category it does:
  1. Load data          4. Train + compare price models
  2. Clean data         5. Evaluate the models
  3. EDA charts         6. Compute value-for-money + sanity-check the recommender
It saves files into outputs/<category>/ and models/ that the app uses.
"""
import json
import operator
import sys

import matplotlib
matplotlib.use("Agg")                      # draw to files, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import joblib
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config
import recommender

OPS = {"==": operator.eq, ">=": operator.ge, "<=": operator.le}


def heading(text):
    print("\n" + "=" * 70 + "\n" + text + "\n" + "=" * 70)


def make_pipeline(cfg, regressor):
    """Preprocessing + model in one object.
    - text columns -> one-hot encoding (a 0/1 column per value)
    - number columns -> scaling (same size range)
    - the model learns log(price) because prices are skewed; results come back as normal prices
    """
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cfg["CAT_FEATURES"]),
        ("num", StandardScaler(), cfg["NUM_FEATURES"]),
    ])
    model = TransformedTargetRegressor(regressor=regressor, func=np.log1p, inverse_func=np.expm1)
    return Pipeline([("prep", prep), ("model", model)])


def run_category(cfg):
    name, PRICE = cfg["NAME"], cfg["PRICE_COL"]
    out = config.out_dir(cfg)
    (out / "eda").mkdir(parents=True, exist_ok=True)
    config.MODEL_DIR.mkdir(exist_ok=True)

    # ------------------------------------------------------------ 1. LOAD
    heading(f"[{name}] STEP 1: LOAD DATA")
    try:
        df = pd.read_csv(cfg["DATA_PATH"])
    except UnicodeDecodeError:
        df = pd.read_csv(cfg["DATA_PATH"], encoding="latin-1")
    print("Rows, columns:", df.shape)

    # ------------------------------------------------------------ 2. CLEAN
    heading(f"[{name}] STEP 2: DATA CLEANING")
    df = cfg["CLEAN"](df, cfg)

    # ------------------------------------------------------------ 3. EDA
    heading(f"[{name}] STEP 3: EXPLORATORY DATA ANALYSIS")
    sns.set_theme(style="whitegrid")
    eda = cfg["EDA"]

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df[PRICE], bins=40, ax=ax)
    ax.set_title(f"Distribution of {cfg['ITEM_NAME']} prices"); ax.set_xlabel("Price")
    fig.tight_layout(); fig.savefig(out / "eda" / "1_price_histogram.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=df, x=eda["group_col"], y=PRICE, ax=ax)
    ax.set_title(f"Price by {eda['group_col']}"); plt.xticks(rotation=30)
    fig.tight_layout(); fig.savefig(out / "eda" / "2_price_by_group.png", dpi=150); plt.close(fig)

    top_brands = df[cfg["BRAND_COL"]].value_counts().head(10)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=top_brands.values, y=top_brands.index, ax=ax)
    ax.set_title("Top 10 brands by number of items"); ax.set_xlabel("Number of items")
    fig.tight_layout(); fig.savefig(out / "eda" / "3_top_brands.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=df, x=eda["scatter_x"], y=PRICE, hue=eda["scatter_hue"], ax=ax)
    ax.set_title(f"{eda['scatter_x']} vs price (coloured by {eda['scatter_hue']})")
    fig.tight_layout(); fig.savefig(out / "eda" / "4_scatter_vs_price.png", dpi=150); plt.close(fig)

    num_cols = cfg["NUM_FEATURES"] + [PRICE, cfg["RATING_COL"]]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", annot_kws={"size": 7}, ax=ax)
    ax.set_title("Correlation heatmap (numeric columns)")
    fig.tight_layout(); fig.savefig(out / "eda" / "5_correlation_heatmap.png", dpi=150); plt.close(fig)

    print(f"Charts saved in {out / 'eda'} - OPEN THEM and write your own observations.")
    print("\nPrice summary:\n", df[PRICE].describe().round(0))
    print(f"\nMedian price by {eda['group_col']}:\n",
          df.groupby(eda["group_col"])[PRICE].median().sort_values())
    print("\nTop brands (count):\n", top_brands)
    print("\nCorrelation of each numeric column with price (strongest first):")
    print(corr[PRICE].drop(PRICE).sort_values(key=abs, ascending=False).round(2))

    # ------------------------------------------------------------ 4. MODELS
    heading(f"[{name}] STEP 4: TRAIN AND COMPARE PRICE MODELS")
    X = df[cfg["CAT_FEATURES"] + cfg["NUM_FEATURES"]]
    y = df[PRICE]
    groups = None
    if cfg.get("GROUP_COLS"):
        # Rows with the same configuration (e.g. same tablet model, RAM, storage, screen)
        # must not be split between train and test, or the test would be too easy.
        groups = df[cfg["GROUP_COLS"]].astype(str).agg("|".join, axis=1)
        splitter = GroupShuffleSplit(n_splits=1, test_size=config.TEST_SIZE,
                                     random_state=config.RANDOM_STATE)
        train_idx, test_idx = next(splitter.split(X, y, groups))
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        print(f"Grouped split: {groups.nunique()} distinct configurations, "
              f"none appears in both train and test")
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE)
    print(f"Training rows: {len(X_train)}, testing rows: {len(X_test)}")

    candidates = {
        "Linear Regression": make_pipeline(cfg, LinearRegression()),
        "Random Forest": make_pipeline(cfg, RandomForestRegressor(
            n_estimators=300, random_state=config.RANDOM_STATE, n_jobs=-1)),
    }

    # ------------------------------------------------------------ 5. EVALUATE
    heading(f"[{name}] STEP 5: MODEL EVALUATION (on unseen test data)")
    results = {}
    for mname, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        results[mname] = {
            "MAE": float(mean_absolute_error(y_test, pred)),
            "MSE": float(mse),
            "RMSE": float(np.sqrt(mse)),
            "R2": float(r2_score(y_test, pred)),
        }
        print(f"\n{mname}")
        for k, v in results[mname].items():
            print(f"  {k}: {v:,.4f}" if k == "R2" else f"  {k}: {v:,.0f}")

    best_name = min(results, key=lambda n: results[n]["RMSE"])
    print(f"\nBest model by test RMSE: {best_name}")
    best = candidates[best_name]

    pred_best = best.predict(X_test)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, pred_best, alpha=0.6)
    lims = [min(y_test.min(), pred_best.min()), max(y_test.max(), pred_best.max())]
    ax.plot(lims, lims, "r--", label="perfect prediction")
    ax.set_xlabel("Actual price"); ax.set_ylabel("Predicted price")
    ax.set_title(f"{best_name}: actual vs predicted (test set)"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "actual_vs_predicted.png", dpi=150); plt.close(fig)

    if best_name == "Random Forest":
        names = best.named_steps["prep"].get_feature_names_out()
        imp = best.named_steps["model"].regressor_.feature_importances_
        top = pd.Series(imp, index=names).sort_values(ascending=False).head(12)
        print("\nTop 12 features the Random Forest relied on:\n", top.round(3))
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(x=top.values, y=top.index, ax=ax)
        ax.set_title("Most important features for predicting price")
        fig.tight_layout(); fig.savefig(out / "feature_importance.png", dpi=150); plt.close(fig)

    # ------------------------------------------------------------ 6. VALUE + RECOMMENDER
    heading(f"[{name}] STEP 6: VALUE-FOR-MONEY AND RECOMMENDER CHECK")
    # "Fair price" for EVERY item, predicted by a model that has NOT seen that item
    # (5-fold cross-validation), so an item is never judged by a model that memorised it.
    if groups is not None:
        df["fair_price"] = cross_val_predict(best, X, y, cv=GroupKFold(n_splits=5), groups=groups)
    else:
        df["fair_price"] = cross_val_predict(best, X, y, cv=5)
    df["value_gap_pct"] = (df["fair_price"] - df[PRICE]) / df["fair_price"] * 100
    df["value_rank"] = df["value_gap_pct"].rank(pct=True)
    print("value_gap_pct summary (positive = cheaper than specs suggest):")
    print(df["value_gap_pct"].describe().round(1))

    scored = recommender.add_feature_scores(df, cfg)
    for need, w in cfg["NEEDS"].items():
        assert abs(sum(w.values()) - 1) < 1e-9, f"weights for {need} must add up to 1"

    print("\nSanity checks: share of top-5 picks meeting a condition vs share in the whole budget pool")
    proxy_rows = []
    budgets = [int(df[PRICE].quantile(q)) for q in (0.5, 0.75, 0.9)]
    for chk in cfg["PROXY_CHECKS"]:
        for b in budgets:
            pool = scored[scored[PRICE] <= b]
            top5 = recommender.recommend(scored, cfg, chk["need"], b, value_weight=0.5, top_n=5)
            meets = lambda d: OPS[chk["op"]](d[chk["col"]], chk["value"])
            row = {"need": chk["need"], "condition": chk["label"], "budget": b,
                   "pool_size": int(len(pool)),
                   "top5_share": float(meets(top5).mean()),
                   "pool_share": float(meets(pool).mean())}
            proxy_rows.append(row)
            print(f"  {chk['need']:22s} {chk['label']} budget {b:>7,}: "
                  f"top-5 = {row['top5_share']:.0%}  vs pool = {row['pool_share']:.0%}")

    # ------------------------------------------------------------ SAVE
    heading(f"[{name}] SAVING FILES")
    best.fit(X, y)                                   # final model trained on all data
    joblib.dump(best, config.model_path(cfg))
    df.to_csv(out / "scored.csv", index=False)
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"n_rows": int(len(df)), "n_train": int(len(X_train)),
                   "n_test": int(len(X_test)), "models": results,
                   "best_model": best_name, "split": "grouped" if groups is not None else "random",
                   "proxy_eval": proxy_rows}, f, indent=2)
    print(f"Saved model to {config.model_path(cfg)} and results to {out}")


if __name__ == "__main__":
    wanted = sys.argv[1:] or list(config.CATEGORIES)
    for cat in wanted:
        if cat not in config.CATEGORIES:
            raise SystemExit(f"Unknown category '{cat}'. Choose from: {list(config.CATEGORIES)}")
        run_category(config.CATEGORIES[cat])
    print("\nDONE. Next: python -m streamlit run app.py")