"""
recommender.py
--------------
The recommendation logic, shared by every item category.
Every function receives `cfg` (the category's settings from config.py),
so nothing here is specific to laptops or phones.

Idea: final score = how well the item fits the user's NEED
                  + how good its VALUE FOR MONEY is (from the ML price model)
                  (+ optionally the dataset's rating, if RATING_WEIGHT > 0)
Only items within the user's BUDGET are considered.
"""
from urllib.parse import quote_plus


def add_feature_scores(df, cfg):
    """Adds columns s_<spec> with values between 0 and 1.

    Rank-type specs use a PERCENTILE RANK: 0.9 means 'better than about 90% of
    items in this dataset on this spec'. Simple to explain, and not thrown off
    by a few extreme values.
    """
    df = df.copy()
    for spec, d in cfg["SPECS"].items():
        if "equals" in d:
            s = (df[d["col"]] == d["equals"]).astype(float)
        elif d.get("flag"):
            s = df[d["col"]].astype(float)
        elif "cols" in d:
            a, b = d["cols"]
            s = (df[a] * df[b]).rank(pct=True)
        else:
            s = df[d["col"]].rank(pct=True)
            if d.get("invert"):
                s = 1 - s
        df[f"s_{spec}"] = s
    df["s_rating"] = df[cfg["RATING_COL"]].rank(pct=True)
    return df


def need_score(df, cfg, need):
    """Weighted sum of the spec scores that matter for this need (0 to 1)."""
    total = 0
    for spec, w in cfg["NEEDS"][need].items():
        total = total + w * df[f"s_{spec}"]
    return total


def recommend(df, cfg, need, budget, value_weight=0.5, top_n=5, brands=None, min_ram=None):
    """Return the top_n items within budget, best first.

    value_weight: 0 = only care about fit to need, 1 = only care about value for money.
    """
    pool = df[df[cfg["PRICE_COL"]] <= budget]
    if brands:
        pool = pool[pool[cfg["BRAND_COL"]].isin(brands)]
    if min_ram:
        pool = pool[pool[cfg["RAM_COL"]] >= min_ram]
    if pool.empty:
        return pool

    pool = pool.copy()
    pool["need_score"] = need_score(pool, cfg, need)
    core = (1 - value_weight) * pool["need_score"] + value_weight * pool["value_rank"]
    rw = cfg["RATING_WEIGHT"]
    pool["final_score"] = (1 - rw) * core + rw * pool["s_rating"]
    return pool.sort_values("final_score", ascending=False).head(top_n)


def _spec_text(row, cfg, spec):
    d = cfg["SPECS"][spec]
    if ("equals" in d or d.get("flag")) and row[f"s_{spec}"] != 1:
        return None                          # a yes/no spec that this item does not have
    return d["text"].format(**row.to_dict())


def explain(row, cfg, need):
    """A short plain-language reason for the recommendation."""
    weights = cfg["NEEDS"][need]
    # the three specs that contributed most to this item's need score
    contrib = {s: w * row[f"s_{s}"] for s, w in weights.items()}
    best = sorted(contrib, key=contrib.get, reverse=True)[:3]
    parts = [t for t in (_spec_text(row, cfg, s) for s in best) if t]
    text = f"Good for {need.lower()}: " + ", ".join(parts) + ". "

    gap = row["value_gap_pct"]
    if gap >= 3:
        text += f"Priced about {gap:.0f}% below what its specs usually cost."
    elif gap <= -3:
        text += f"Priced about {abs(gap):.0f}% above what its specs usually cost."
    else:
        text += "Priced about what its specs usually cost."
    return text


def search_link(name):
    """A Google Shopping search link, so the user can check live listings."""
    return "https://www.google.com/search?tbm=shop&q=" + quote_plus(f"{name} price India")