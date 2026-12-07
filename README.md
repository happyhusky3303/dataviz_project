# Beyond Accuracy

This project uses the UCI Adult dataset to predict whether annual income exceeds $50,000. It compares logistic regression and XGBoost, visualizes feature contributions with SHAP, and examines differences in model errors across demographic groups.

## Run the project

Download `adult.data` and `adult.test` from the [UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult) and place them in the project folder.

```bash
python -m pip install pandas numpy scikit-learn xgboost matplotlib seaborn ucimlrepo
python 02_train_models.py
python 03_explain_models.py
python 04_publication_figures.py
```

Open `01_data_exploration.ipynb` in Jupyter to see the initial data exploration. Git ignores the raw data, generated figures, and report folder.
