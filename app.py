"""
app.py - the Streamlit web app.   Run with:  python -m streamlit run app.py
Needs train.py to have been run first (it creates the files this app loads).
The app is category-agnostic: it reads everything from config.CATEGORIES.
"""
import json

import joblib
import pandas as pd
import streamlit as st

import config
import recommender

st.set_page_config(page_title="Smart Item Recommender", layout="wide")

CUR = config.CURRENCY
BY_SLUG = {cfg["SLUG"]: cfg for cfg in config.CATEGORIES.values()}


def required_files(cfg):
    """Files train.py must have produced for this category."""
    out = config.out_dir(cfg)
    return [out / "scored.csv", out / "metrics.json", config.model_path(cfg)]


def is_ready(cfg):
    return all(p.exists() for p in required_files(cfg))


@st.cache_data
def load_scored(slug):
    cfg = BY_SLUG[slug]
    df = pd.read_csv(config.out_dir(cfg) / "scored.csv")
    return recommender.add_feature_scores(df, cfg)


@st.cache_resource
def load_model(slug):
    return joblib.load(config.model_path(BY_SLUG[slug]))


@st.cache_data
def load_metrics(slug):
    cfg = BY_SLUG[slug]
    with open(config.out_dir(cfg) / "metrics.json", encoding="utf-8") as f:
        return json.load(f)


available = {name: cfg for name, cfg in config.CATEGORIES.items() if is_ready(cfg)}
if not available:
    missing = [name for name, cfg in config.CATEGORIES.items() if not is_ready(cfg)]
    st.error(
        "Model files not found. Run `python train.py` first, then restart the app.\n\n"
        f"Missing or incomplete categories: {', '.join(missing)}. "
        "You can train one with `python train.py Laptops` or `python train.py Smartphones`."
    )
    st.stop()

if len(available) < len(config.CATEGORIES):
    missing = [name for name in config.CATEGORIES if name not in available]
    st.warning(f"Skipping {', '.join(missing)} (not trained yet). Run `python train.py` to add it.")

category = st.sidebar.selectbox("What are you shopping for?", list(available))
cfg = available[category]
slug = cfg["SLUG"]
out = config.out_dir(cfg)

df = load_scored(slug)
model = load_model(slug)
metrics = load_metrics(slug)

st.title(f"Smart {cfg['ITEM_NAME'].title()} Recommender")
st.caption("Tell us what you need and your budget. A machine-learning price model "
           "helps find the options that give the most for your money.")

# ------------------------------------------------------------- sidebar inputs
st.sidebar.header("Your requirements")
need = st.sidebar.selectbox("What will you use it for?", list(cfg["NEEDS"]))
price_min, price_max = int(df[cfg["PRICE_COL"]].min()), int(df[cfg["PRICE_COL"]].max())
budget = st.sidebar.number_input(
    f"Maximum budget ({CUR.strip()})", min_value=price_min, max_value=price_max,
    value=min(cfg["BUDGET_DEFAULT"], price_max), step=cfg["BUDGET_STEP"])
brands = st.sidebar.multiselect(
    "Preferred brands (optional)", sorted(df[cfg["BRAND_COL"]].dropna().unique().tolist()))
min_ram = st.sidebar.selectbox(
    f"Minimum RAM (GB)", [0] + sorted(df[cfg["RAM_COL"]].dropna().unique().tolist()))
value_weight = st.sidebar.slider(
    "Fit to my need  <-->  Value for money", 0.0, 1.0, 0.5, 0.1,
    help=f"Left: pick the best match for the need. Right: prefer {cfg['ITEM_NAME']}s "
         "priced below what their specs normally cost.")
top_n = st.sidebar.slider("How many results?", 3, 10, 5)

tab1, tab2, tab3, tab4 = st.tabs(
    ["Recommendations", "Price check (what-if)", "Model results", "About & limitations"])

# ------------------------------------------------------------- tab 1
with tab1:
    results = recommender.recommend(
        df, cfg, need, budget, value_weight=value_weight, top_n=top_n,
        brands=brands, min_ram=min_ram if min_ram > 0 else None)

    if results.empty:
        st.warning(f"No {cfg['ITEM_NAME']}s match these filters. Try a higher budget, "
                   "fewer brands or a lower RAM.")
    else:
        st.subheader(f"Top {len(results)} for: {need} (budget up to {CUR}{budget:,.0f})")
        for rank, (_, r) in enumerate(results.iterrows(), start=1):
            with st.container(border=True):
                c1, c2 = st.columns([3, 1])
                c1.markdown(f"**{rank}. {r[cfg['ID_COL']]}**")
                c1.write(recommender.explain(r, cfg, need))
                c1.caption(cfg["CARD_CAPTION"].format(**r.to_dict()))
                c2.metric("Listed price", f"{CUR}{r[cfg['PRICE_COL']]:,.0f}")
                c2.caption(f"Model's fair price: {CUR}{r['fair_price']:,.0f}")
                c2.progress(float(r["need_score"]), text=f"Need match {r['need_score']:.0%}")
                c2.link_button("Search live listings", recommender.search_link(r[cfg["ID_COL"]]))
        with st.expander("See results as a table"):
            show = results[[cfg["ID_COL"], cfg["PRICE_COL"], "fair_price", "value_gap_pct",
                            "need_score", "final_score"]].round(2)
            st.dataframe(show, hide_index=True)

# ------------------------------------------------------------- tab 2
with tab2:
    st.subheader(f"Is this {cfg['ITEM_NAME']} priced fairly? And what if the specs changed?")
    st.write("Pick an item, change its specs, and the trained model estimates the price.")
    chosen = st.selectbox(f"Choose a {cfg['ITEM_NAME']}", sorted(df[cfg["ID_COL"]].dropna().unique()))
    base = df[df[cfg["ID_COL"]] == chosen].iloc[0]

    features = cfg["CAT_FEATURES"] + cfg["NUM_FEATURES"]
    row = base[features].to_frame().T
    row = row.astype({c: float for c in cfg["NUM_FEATURES"]})
    original_pred = float(model.predict(row)[0])

    cols = st.columns(len(cfg["WHAT_IF"]))
    changed = {}
    for col, widget in zip(cfg["WHAT_IF"], cols):
        values = sorted(df[col].dropna().unique().tolist())
        current = base[col]
        index = values.index(current) if current in values else 0
        changed[col] = widget.selectbox(col.replace("_", " ").title(), values, index=index)
    for col, value in changed.items():
        row[col] = value
    new_pred = float(model.predict(row)[0])

    m1, m2, m3 = st.columns(3)
    m1.metric("Listed price", f"{CUR}{base[cfg['PRICE_COL']]:,.0f}")
    m2.metric("Model's estimate (original specs)", f"{CUR}{original_pred:,.0f}")
    m3.metric("Model's estimate (your changes)", f"{CUR}{new_pred:,.0f}",
              delta=f"{new_pred - original_pred:,.0f}")
    st.caption("Estimates are approximate. See 'Model results' for how accurate the model is.")

# ------------------------------------------------------------- tab 3
with tab3:
    st.subheader("How well does the price model work?")
    st.write(f"Trained on {metrics['n_train']} rows, tested on {metrics['n_test']} unseen rows. "
             f"Best model: **{metrics['best_model']}**.")
    table = pd.DataFrame(metrics["models"]).T.rename(columns={"R2": "R-squared"})
    st.dataframe(table.style.format({"MAE": "{:,.0f}", "MSE": "{:,.0f}",
                                     "RMSE": "{:,.0f}", "R-squared": "{:.3f}"}))
    img = out / "actual_vs_predicted.png"
    if img.exists():
        st.image(str(img), caption="Closer to the dashed line = better prediction", width=450)
    imp = out / "feature_importance.png"
    if imp.exists():
        st.image(str(imp), caption="Which specs the Random Forest relied on", width=650)

    st.subheader("Recommender sanity check")
    if metrics.get("proxy_eval"):
        st.dataframe(pd.DataFrame(metrics["proxy_eval"]).rename(columns={
            "need": "Need", "condition": "Condition", "budget": "Budget",
            "pool_size": "Pool size", "top5_share": "Top-5 share", "pool_share": "Pool share"}),
            hide_index=True)
    else:
        st.write("No proxy check available for this dataset.")

    eda = out / "eda"
    if eda.exists() and list(eda.glob("*.png")):
        with st.expander("Data exploration charts from training"):
            for chart in sorted(eda.glob("*.png")):
                st.image(str(chart), caption=chart.stem.replace("_", " "))

# ------------------------------------------------------------- tab 4
with tab4:
    st.subheader("How it works")
    st.markdown(
        "1. **Budget filter**: only items at or below your budget are considered.\n"
        "2. **Need match**: each need (e.g. Gaming) gives different importance to specs that matter for it.\n"
        "3. **Value for money**: a Machine Learning model predicts a *fair price* from specs. "
        "If the listed price is lower, the item scores higher on value.\n"
        "4. **Ranking**: need match, value and the dataset's rating are combined into one score.")
    st.subheader("Limitations (please read)")
    st.markdown(
        "- The **need weights are design choices by the developer**, not learned from user behaviour.\n"
        "- There are **no user histories**, so it cannot personalise from past choices.\n"
        "- Prices are a **snapshot** from the dataset and may be out of date. "
        "Use the live-listing link to check.\n"
        "- The 'fair price' is an estimate with errors (see Model results).\n"
        + "".join(f"- {limitation}\n" for limitation in cfg["LIMITATIONS"]))
    st.markdown(f"**Dataset source:** {cfg['DATASET_SOURCE']}")
