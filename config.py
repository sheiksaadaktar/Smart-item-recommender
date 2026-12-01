"""
config.py
---------
ALL item-specific settings live in this file. The engine (train.py,
recommender.py, app.py) never mentions "laptop" or "phone".

TO ADD A NEW ITEM CATEGORY:
  1. put its CSV in the data folder
  2. write a clean_xxx() function in cleaning.py
  3. copy one of the blocks below, change the names, and add it to CATEGORIES.
Nothing else changes.
"""
from pathlib import Path

import cleaning

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"
CURRENCY = "Rs. "            # both datasets state Indian rupees
RANDOM_STATE = 42
TEST_SIZE = 0.2

# How to read a SPEC (used by the need weights below):
#   {"col": c}                      -> percentile rank of column c (higher = better)
#   {"col": c, "invert": True}      -> lower value is better (e.g. smaller screen = more compact)
#   {"cols": (a, b)}                -> percentile rank of a*b (e.g. width x height = resolution)
#   {"col": c, "equals": v}         -> 1 if column c equals v, else 0
#   {"col": c, "flag": True}        -> the 1/0 column itself
# "text" is the phrase shown in the "why recommended" explanation.

# ============================================================== LAPTOPS
LAPTOPS = {
    "NAME": "Laptops",
    "SLUG": "laptops",
    "ITEM_NAME": "laptop",
    "DATA_PATH": BASE_DIR / "data" / "Laptops Cleaned Dataset.csv",
    "DATASET_SOURCE": ("Laptops Cleaned Dataset, abhinavflac/laptops-specs-dataset, "
                       "https://github.com/abhinavflac/laptops-specs-dataset "
                       "(license: see the repository's LICENSE file)"),
    "CLEAN": cleaning.clean_laptops,

    "PRICE_COL": "price", "ID_COL": "model", "BRAND_COL": "brand",
    "RATING_COL": "rating", "RAM_COL": "ram_gb",
    "WHAT_IF": ("ram_gb", "storage_gb"),          # columns the what-if tab lets you change

    "CAT_FEATURES": ["brand", "device_category", "cpu_brand", "cpu_family", "cpu_series",
                     "cpu_suffix", "gpu_brand", "gpu_series", "gpu_model", "gpu_type", "os_name"],
    "NUM_FEATURES": ["cpu_core_count", "cpu_thread_count", "ram_gb", "storage_gb",
                     "display_width_px", "display_height_px", "display_size_inch",
                     "gpu_vram_gb", "warranty_years"],

    "SPECS": {
        "ram":        {"col": "ram_gb", "text": "RAM {ram_gb:g} GB"},
        "storage":    {"col": "storage_gb", "text": "{storage_gb:g} GB storage"},
        "cores":      {"col": "cpu_core_count", "text": "{cpu_core_count:g} CPU cores"},
        "vram":       {"col": "gpu_vram_gb", "text": "{gpu_vram_gb:g} GB graphics memory"},
        "screen":     {"col": "display_size_inch", "text": "{display_size_inch:g} inch screen"},
        "warranty":   {"col": "warranty_years", "text": "{warranty_years:g} yr warranty"},
        "resolution": {"cols": ("display_width_px", "display_height_px"),
                       "text": "{display_width_px}x{display_height_px} display"},
        "dedicated":  {"col": "gpu_type", "equals": "Dedicated", "text": "dedicated graphics card"},
        "compact":    {"col": "display_size_inch", "invert": True,
                       "text": "compact {display_size_inch:g} inch screen"},
    },

    # Need weights are OUR OWN DESIGN CHOICES, not learned from data. Each must add up to 1.
    "NEEDS": {
        "Gaming":                   {"vram": 0.30, "dedicated": 0.15, "cores": 0.15,
                                     "ram": 0.15, "resolution": 0.10, "storage": 0.15},
        "Coding / Programming":     {"ram": 0.30, "cores": 0.30, "storage": 0.20,
                                     "resolution": 0.10, "screen": 0.10},
        "College / Student":        {"ram": 0.25, "cores": 0.15, "storage": 0.15,
                                     "compact": 0.30, "warranty": 0.15},
        "Office / Everyday":        {"ram": 0.25, "storage": 0.25, "cores": 0.15,
                                     "screen": 0.15, "warranty": 0.20},
        "Video Editing / Creative": {"cores": 0.25, "ram": 0.25, "vram": 0.20,
                                     "resolution": 0.15, "storage": 0.15},
        "Travel / Portable":        {"compact": 0.40, "ram": 0.15, "storage": 0.15,
                                     "cores": 0.15, "warranty": 0.15},
    },

    # The dataset's rating column is not explained (scale/method unknown), so we do not use it.
    "RATING_WEIGHT": 0.0,

    # Sanity checks: share of top-5 picks that satisfy a condition, vs the share in the budget pool.
    "PROXY_CHECKS": [
        {"need": "Gaming", "col": "device_category", "op": "==", "value": "Gaming",
         "label": "category label = Gaming"},
        {"need": "Travel / Portable", "col": "device_category", "op": "==", "value": "Thin & Light",
         "label": "category label = Thin & Light"},
        {"need": "Travel / Portable", "col": "display_size_inch", "op": "<=", "value": 14,
         "label": "screen <= 14 inch (in score, not independent)"},
    ],

    "EDA": {"group_col": "device_category", "scatter_x": "ram_gb", "scatter_hue": "gpu_type"},
    "BUDGET_DEFAULT": 80000, "BUDGET_STEP": 5000,
    "CARD_CAPTION": ("{cpu_brand} {cpu_series} {cpu_model} | {ram_gb} GB RAM | "
                     "{storage_gb} GB storage | GPU: {gpu_model} | {display_size_inch} inch"),
    "LIMITATIONS": [
        "The dataset has no battery or weight columns, so 'portable' uses screen size only.",
    ],
}

# ============================================================== SMARTPHONES
PHONES = {
    "NAME": "Smartphones",
    "SLUG": "phones",
    "ITEM_NAME": "smartphone",
    "DATA_PATH": BASE_DIR / "data" / "Smartphones Cleaned Dataset.csv",
    "DATASET_SOURCE": ("Smartphones Cleaned Dataset, abhinavflac/smartphone-specs-india, "
                       "https://github.com/abhinavflac/smartphone-specs-india "
                       "(license: CC0 per the repository)"),
    "CLEAN": cleaning.clean_phones,

    "PRICE_COL": "price_inr", "ID_COL": "model", "BRAND_COL": "brand",
    "RATING_COL": "rating_score", "RAM_COL": "ram_gb",
    "WHAT_IF": ("ram_gb", "storage_gb"),

    "CAT_FEATURES": ["brand", "processor_brand", "processor_name", "os_name", "memory_card_type"],
    "NUM_FEATURES": ["core_count", "clock_speed_ghz", "ram_gb", "storage_gb", "display_inches",
                     "res_width_px", "res_height_px", "refresh_rate_hz", "battery_mah",
                     "charging_watt", "rear_camera_count", "front_camera_count",
                     "rear_camera_main_mp", "front_camera_main_mp", "has_5g", "has_vo5g",
                     "has_volte", "has_nfc", "has_ir_blaster", "fast_charging",
                     "memory_card_supported"],

    "SPECS": {
        "ram":        {"col": "ram_gb", "text": "RAM {ram_gb:g} GB"},
        "storage":    {"col": "storage_gb", "text": "{storage_gb:g} GB storage"},
        "cores":      {"col": "core_count", "text": "{core_count:g}-core processor"},
        "clock":      {"col": "clock_speed_ghz", "text": "{clock_speed_ghz:g} GHz processor"},
        "refresh":    {"col": "refresh_rate_hz", "text": "{refresh_rate_hz:g} Hz display"},
        "battery":    {"col": "battery_mah", "text": "{battery_mah:g} mAh battery"},
        "charging":   {"col": "charging_watt", "text": "{charging_watt:g} W charging"},
        "rear_cam":   {"col": "rear_camera_main_mp", "text": "{rear_camera_main_mp:g} MP rear camera"},
        "front_cam":  {"col": "front_camera_main_mp", "text": "{front_camera_main_mp:g} MP front camera"},
        "screen":     {"col": "display_inches", "text": "{display_inches:g} inch screen"},
        "resolution": {"cols": ("res_width_px", "res_height_px"),
                       "text": "{res_width_px}x{res_height_px} display"},
        "compact":    {"col": "display_inches", "invert": True,
                       "text": "compact {display_inches:g} inch screen"},
        "fiveg":      {"col": "has_5g", "flag": True, "text": "5G support"},
    },

    "NEEDS": {
        "Gaming":               {"refresh": 0.25, "ram": 0.20, "clock": 0.15,
                                 "cores": 0.10, "battery": 0.15, "resolution": 0.15},
        "Camera / Photography": {"rear_cam": 0.40, "front_cam": 0.15, "resolution": 0.15,
                                 "storage": 0.15, "ram": 0.15},
        "Battery / Long usage": {"battery": 0.50, "charging": 0.30, "storage": 0.10, "ram": 0.10},
        "Everyday / Budget":    {"ram": 0.25, "storage": 0.20, "battery": 0.25,
                                 "fiveg": 0.15, "cores": 0.15},
        "Student":              {"ram": 0.20, "storage": 0.20, "battery": 0.25,
                                 "charging": 0.15, "fiveg": 0.10, "screen": 0.10},
        "Compact / One-hand":   {"compact": 0.50, "battery": 0.15, "ram": 0.15,
                                 "cores": 0.10, "rear_cam": 0.10},
    },

    "RATING_WEIGHT": 0.0,

    # Thresholds below are starting points: check them against YOUR EDA before reporting.
    "PROXY_CHECKS": [
        {"need": "Gaming", "col": "refresh_rate_hz", "op": ">=", "value": 120,
         "label": "refresh rate >= 120 Hz (in score, not independent)"},
        {"need": "Camera / Photography", "col": "rear_camera_main_mp", "op": ">=", "value": 50,
         "label": "rear camera >= 50 MP (in score, not independent)"},
        {"need": "Battery / Long usage", "col": "battery_mah", "op": ">=", "value": 5000,
         "label": "battery >= 5000 mAh (in score, not independent)"},
    ],

    "EDA": {"group_col": "processor_brand", "scatter_x": "ram_gb", "scatter_hue": "has_5g"},
    "BUDGET_DEFAULT": 20000, "BUDGET_STEP": 1000,
    "CARD_CAPTION": ("{processor_name} | {ram_gb} GB RAM | {storage_gb} GB storage | "
                     "{battery_mah} mAh | {rear_camera_main_mp:g} MP camera | {display_inches} inch"),
    "LIMITATIONS": [
        "Camera quality is judged by megapixels only, which is a weak measure of real photo quality.",
        "Some phone rows may have odd values (e.g. very small screen resolutions); they were kept.",
    ],
}

# ============================================================== TABLETS
TABLETS = {
    "NAME": "Tablets",
    "SLUG": "tablets",
    "ITEM_NAME": "tablet",
    "DATA_PATH": BASE_DIR / "data" / "Tablets_Cleaned_Data.csv",
    "DATASET_SOURCE": ("Tablets_Cleaned_Data.csv (Flipkart tablet listings, India), "
                       "https://github.com/Sampathkumarpujari0806/"
                       "price-determinants-of-tablets-in-the-Indian-Market-eda-webscrapping "
                       "(license and collection date: FILL IN after checking the repository)"),
    "CLEAN": cleaning.clean_tablets,

    # "price" here is the FINAL (discounted) selling price in the dataset.
    "PRICE_COL": "price", "ID_COL": "title", "BRAND_COL": "brand",
    "RATING_COL": "rating", "RAM_COL": "ram_gb",
    "WHAT_IF": ("ram_gb", "storage_gb"),

    # Same tablet in different colours/sellers must stay on one side of the train/test split.
    "GROUP_COLS": ["brand", "model", "ram_gb", "storage_gb", "display_inches", "connectivity"],

    # No processor column exists in this dataset. The model name was tested and did not help
    # on unseen tablets, so it is left out.
    "CAT_FEATURES": ["brand", "connectivity", "os_name"],
    "NUM_FEATURES": ["ram_gb", "storage_gb", "display_inches", "rear_camera_mp",
                     "front_camera_mp", "battery_mah", "warranty_years"],

    "SPECS": {
        "ram":       {"col": "ram_gb", "text": "RAM {ram_gb:g} GB"},
        "storage":   {"col": "storage_gb", "text": "{storage_gb:g} GB storage"},
        "screen":    {"col": "display_inches", "text": "{display_inches:g} inch screen"},
        "compact":   {"col": "display_inches", "invert": True,
                      "text": "compact {display_inches:g} inch screen"},
        "battery":   {"col": "battery_mah", "text": "{battery_mah:g} mAh battery"},
        "rear_cam":  {"col": "rear_camera_mp", "text": "{rear_camera_mp:g} MP rear camera"},
        "front_cam": {"col": "front_camera_mp", "text": "{front_camera_mp:g} MP front camera"},
        "warranty":  {"col": "warranty_years", "text": "{warranty_years:g} yr warranty"},
        "cellular":  {"col": "connectivity", "equals": "wi-fi+sim", "text": "SIM / mobile data support"},
    },

    # No gaming need: the dataset has no processor information.
    "NEEDS": {
        "Entertainment / Streaming":  {"screen": 0.35, "battery": 0.25, "storage": 0.20,
                                       "ram": 0.10, "warranty": 0.10},
        "Study / Note-taking":        {"ram": 0.25, "storage": 0.20, "battery": 0.25,
                                       "screen": 0.15, "warranty": 0.15},
        "Reading / Portable":         {"compact": 0.55, "battery": 0.20, "storage": 0.15,
                                       "warranty": 0.10},
        "Video calls / Meetings":     {"front_cam": 0.40, "rear_cam": 0.10, "screen": 0.15,
                                       "battery": 0.15, "ram": 0.10, "cellular": 0.10},
        "Travel / On the go":         {"cellular": 0.30, "compact": 0.25, "battery": 0.30,
                                       "storage": 0.15},
        "Productivity / Multitasking": {"ram": 0.40, "storage": 0.25, "screen": 0.20,
                                        "battery": 0.15},
    },

    "RATING_WEIGHT": 0.0,

    # Thresholds are starting points: check them against YOUR EDA before reporting.
    "PROXY_CHECKS": [
        {"need": "Entertainment / Streaming", "col": "display_inches", "op": ">=", "value": 11,
         "label": "screen >= 11 inch (in score, not independent)"},
        {"need": "Study / Note-taking", "col": "ram_gb", "op": ">=", "value": 6,
         "label": "RAM >= 6 GB (in score, not independent)"},
        {"need": "Video calls / Meetings", "col": "front_camera_mp", "op": ">=", "value": 8,
         "label": "front camera >= 8 MP (in score, not independent)"},
        {"need": "Reading / Portable", "col": "display_inches", "op": "<=", "value": 8.7,
         "label": "screen <= 8.7 inch (in score, not independent)"},
    ],

    "EDA": {"group_col": "os_name", "scatter_x": "ram_gb", "scatter_hue": "connectivity"},
    "BUDGET_DEFAULT": 30000, "BUDGET_STEP": 2000,
    "CARD_CAPTION": ("{brand} | {ram_gb} GB RAM | {storage_gb} GB storage | {display_inches} inch | "
                     "{battery_mah} mAh | {rear_camera_mp:g} MP rear | {connectivity}"),
    "LIMITATIONS": [
        "The tablet dataset has no processor, resolution or charging columns, so those are not considered.",
        "Tablet prices are the discounted selling prices on one shopping site at scrape time (date not stated).",
        "About 25% of the original rows (224 of 885) were the same tablet in different colours and were merged.",
        "Apple tablets are about 40% of the cleaned data (263 of 661), so the price model is strongly brand-driven.",
    ],
}

CATEGORIES = {"Laptops": LAPTOPS, "Smartphones": PHONES, "Tablets": TABLETS}


def out_dir(cfg):
    return OUTPUT_DIR / cfg["SLUG"]


def model_path(cfg):
    return MODEL_DIR / f"{cfg['SLUG']}_price_model.joblib"