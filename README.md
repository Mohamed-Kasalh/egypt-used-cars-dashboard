# Egypt Used Cars Market Dashboard

Data Analysis course project. A Python dashboard (Streamlit) built on the Hatla2ee used-cars dataset from Kaggle
(33,559 raw ads, Oct 2023 to Feb 2024; 21,380 clean listings).

## Run
```
python -m venv .venv
source .venv/bin/activate      # fish: source .venv/bin/activate.fish | Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
The dashboard opens at http://localhost:8501

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit interface, one page with 7 sections |
| `data_cleaning.py` | Preprocessing pipeline, validation, storage of added cars |
| `analysis.py` | Statistics, outliers, scaling, probability, sampling, deal check |
| `data/hatla2ee_scraped_data.csv` | Raw dataset |
| `data/added_cars.csv` | Created automatically when someone adds a car |

## Sections of the page
Dashboard (bar, pie, scatter, line, area) | Preprocessing | EDA & statistics (histogram + KDE, box plot, heatmap) |
Aggregation (groupby, agg, pivot table) | Probability | Sampling | Add data (form, CSV upload, Deal Check)

## Notes
- CSV upload accepts UTF-8 files separated by a comma or a semicolon (Excel in Arabic/European settings saves with `;`).
- Tested with Python 3.14, streamlit 1.68, pandas 3.1, numpy 2.5, plotly 7.2, scipy 1.18, scikit-learn 1.9, seaborn 0.13, matplotlib 3.11.
