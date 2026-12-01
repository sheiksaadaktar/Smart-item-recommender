# Smart Item Recommender

A recommendation engine that matches a buyer's **need and budget** to laptops, smartphones and tablets. A trained machine-learning model predicts a fair price from specifications, which gives each item a value-for-money score.

## How it works
1. Choose a category, a need (e.g. Gaming, Camera, Study) and a maximum budget.
2. Items above the budget are removed.
3. Each item gets a need score: a weighted sum of how it ranks on the specs that matter for that need. The weights are design choices, not learned from data.
4. A Random Forest or Linear Regression model predicts each item's fair price. The value score ranks how far the listed price is below it.
5. The final score blends need match and value, using the Fit-versus-Value slider.

The datasets contain no user ratings or histories, so this is a content-based (knowledge-based) recommender and cannot personalise from past behaviour.

## Results (unseen test data)
| Category | Rows used | Best model | MAE (Rs.) | RMSE (Rs.) | R-squared |
| --- | --- | --- | --- | --- | --- |
| Laptops | 992 | Random Forest | 12,132 | 24,620 | 0.917 |
| Smartphones | 758 | Linear Regression | 3,898 | 8,792 | 0.876 |
| Tablets | 661 (from 885) | Random Forest | 11,776 | 20,864 | 0.794 |

Tablets use a grouped train/test split (the same tablet in different colours never appears in both), so their score is not directly comparable with the other two.

## Project structure
- `app.py` Streamlit app
- `config.py` all item-specific settings (add a category here)
- `cleaning.py` one cleaning function per dataset
- `recommender.py` need scoring, ranking and explanations
- `train.py` cleaning, EDA charts, model training and evaluation
- `models/` saved price models (.joblib)
- `outputs/` per-category results, metrics and charts
- `data/` the three CSV files go here (not included, see below)

## How to run
pip install -r requirements.txt
python train.py
python -m streamlit run app.py

`train.py` is optional because the trained models and results are included. Tested with Python 3.12.

## Datasets
- Laptops Cleaned Dataset: https://github.com/abhinavflac/laptops-specs-dataset (licence: [FILL IN])
- Smartphones Cleaned Dataset: https://github.com/abhinavflac/smartphone-specs-india (licence: CC0 per the repository)
- Tablets_Cleaned_Data.csv (Flipkart listings): https://github.com/Sampathkumarpujari0806/price-determinants-of-tablets-in-the-Indian-Market-eda-webscrapping (licence: [FILL IN])

Download the CSVs into `data/` with the names used in `config.py` if you want to re-run `train.py`.

## Limitations
- Need weights are design choices. There are no user histories. Prices are a snapshot of unspecified date.
- The tablet data has no processor column. Camera quality is judged by megapixels only.

## Author
[FILL IN: your name, roll number, college, course, instructor]

requirements.txt
pandas
numpy
matplotlib
seaborn
scikit-learn
streamlit
joblib

For exact versions, run this in PowerShell and paste its output instead of the plain names:
python -m pip freeze | findstr /i "pandas numpy scikit-learn streamlit matplotlib seaborn joblib"

.gitignore
__pycache__/
*.pyc
data/