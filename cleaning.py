"""
cleaning.py
-----------
One cleaning function per dataset. Cleaning is the only part of the project
that is allowed to know the dataset's quirks (which columns have gaps, etc.).
Every function prints a CHECK before it relies on an assumption.
"""
import pandas as pd


def _show_missing(df):
    missing = df.isna().sum()
    print("\nMissing values BEFORE cleaning (only columns that have any):")
    print(missing[missing > 0] if (missing > 0).any() else "none")


def _tidy(df, cfg):
    """Steps common to every dataset: tidy text, tidy brand names, drop bad prices."""
    for col in cfg["CAT_FEATURES"] + [cfg["ID_COL"]]:
        df[col] = df[col].astype(str).str.strip()
    df[cfg["BRAND_COL"]] = df[cfg["BRAND_COL"]].str.title()
    df = df[df[cfg["PRICE_COL"]] > 0].reset_index(drop=True)
    print("\nMissing values AFTER cleaning:", int(df.isna().sum().sum()))
    print("Rows after cleaning:", len(df))
    return df


# --------------------------------------------------------------- LAPTOPS
def clean_laptops(df, cfg):
    rows_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Duplicate rows removed: {rows_before - len(df)}")
    print("Repeated model names (kept, may be different variants):",
          df[cfg["ID_COL"]].duplicated().sum())
    _show_missing(df)

    print("\nCheck: GPU memory missing vs GPU type (verifies the fill rule below)")
    print(pd.crosstab(df["gpu_type"].fillna("Unknown"), df["gpu_vram_gb"].isna(),
                      rownames=["gpu_type"], colnames=["vram_missing"]))

    # Fill rules (ASSUMPTIONS - mention them in your report):
    #  - core-type counts missing -> 0  (that CPU has no such cores)
    #  - GPU memory missing -> 0        (integrated GPUs share system memory)
    #  - missing text details -> a label
    for col in ["cpu_p_cores", "cpu_e_cores", "cpu_lp_e_cores", "gpu_vram_gb"]:
        df[col] = df[col].fillna(0)
    df["cpu_suffix"] = df["cpu_suffix"].fillna("No suffix")
    for col in ["gpu_brand", "gpu_series", "gpu_model", "gpu_type"]:
        df[col] = df[col].fillna("Unknown")
    return _tidy(df, cfg)


# --------------------------------------------------------------- SMARTPHONES
def clean_phones(df, cfg):
    rows_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Duplicate rows removed: {rows_before - len(df)}")
    print("Repeated model names (kept, may be different variants):",
          df[cfg["ID_COL"]].duplicated().sum())
    _show_missing(df)

    print("\nCheck 1: are memory-card 'supported' and 'type' missing together?")
    print(pd.crosstab(df["memory_card_supported"].isna(), df["memory_card_type"].isna(),
                      rownames=["supported_missing"], colnames=["type_missing"]))
    print("\nCheck 2: front camera MP missing vs number of front cameras")
    print(pd.crosstab(df["front_camera_count"], df["front_camera_main_mp"].isna(),
                      rownames=["front_camera_count"], colnames=["mp_missing"]))

    # Fill rules (ASSUMPTIONS - mention them in your report):
    #  - front camera MP missing -> 0 (no front camera MP recorded)
    #  - memory card info missing -> "no card slot" (the dataset does not say; this is a guess)
    df["front_camera_main_mp"] = df["front_camera_main_mp"].fillna(0)
    df["memory_card_type"] = df["memory_card_type"].fillna("No card slot")
    df["memory_card_supported"] = (df["memory_card_supported"].astype(str).str.lower()
                                   .map({"true": 1, "false": 0}).fillna(0).astype(int))

    # Yes/no columns -> 1/0 numbers, so the model can use them
    for col in ["has_5g", "has_vo5g", "has_volte", "has_nfc", "has_ir_blaster", "fast_charging"]:
        df[col] = df[col].astype(int)

    odd = int((df["res_width_px"] < 300).sum())
    print(f"\nCheck 3: phones with screen width under 300 px (possible data errors, kept): {odd}")
    return _tidy(df, cfg)


# --------------------------------------------------------------- TABLETS
def clean_tablets(df, cfg):
    rows_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Fully duplicate rows removed: {rows_before - len(df)}")

    # The same tablet is listed once per colour: the rows are identical in every column
    # except TITLE (ratings, review counts and prices are shared). Keep one of each.
    before = len(df)
    same_except_title = [c for c in df.columns if c != "TITLE"]
    df = df.drop_duplicates(subset=same_except_title).reset_index(drop=True)
    print(f"Colour-variant rows removed (identical in every column except TITLE): {before - len(df)}")
    _show_missing(df)

    # Tidy column names (no brackets or capitals), so they match the rest of the project
    df = df.rename(columns={
        "TITLE": "title", "BRAND": "brand", "MODEL": "model",
        "RAM(GB)": "ram_gb", "ROM(GB)": "storage_gb", "DISPLAY_SIZE(inch)": "display_inches",
        "CONNECTIVITY_TYPE": "connectivity", "REAR_CAMERA(MP)": "rear_camera_mp",
        "FRONT_CAMERA(MP)": "front_camera_mp", "BATTERY(mAh)": "battery_mah",
        "VERSION": "os_name", "WARRENTY": "warranty_years", "RATINGS": "rating",
        "REVIEWS_COUNT": "reviews_count", "ORIGINAL_PRICE(INR)": "original_price",
        "FINAL_PRICE(INR)": "price", "DISCOUNT_PERCENT": "discount_percent",
        "EXCHANGE_DISCOUNT_PRICE(INR)": "exchange_discount"})

    # The price we model is the selling price (FINAL_PRICE). The columns below are derived
    # from prices, so they are NOT used as features (that would be cheating / leakage).
    print("\nCheck: correlation of original_price with price:",
          round(df["original_price"].corr(df["price"]), 2),
          "(so original_price, discount_percent and exchange_discount stay out of the model)")
    odd = int(((df["battery_mah"] < 1000) | (df["storage_gb"] <= 8)).sum())
    print(f"Check: very old/odd tablets (battery < 1000 mAh or storage <= 8 GB), kept: {odd}")

    df["title"] = df["title"].str.replace(r"\s+", " ", regex=True).str.strip().str.title()
    return _tidy(df, cfg)