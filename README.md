# Checking heart disease risk

An app that estimates the chance of heart disease from 13 clinic measurements. It is a learning project and must not be used to diagnose anyone.

**Try it:** [dsfp5app.streamlit.app](https://dsfp5app.streamlit.app)

## Data

The Cleveland heart disease data from the UCI collection, using [this Kaggle copy](https://www.kaggle.com/datasets/cherngs/heart-disease-cleveland-uci): 297 patients, of whom 137 had heart disease. It had no missing values and no repeated rows.

## Method

I kept 20% of patients aside for testing, put all measurements on the same scale, and trained two models.

| Model | Accuracy | F1 score | ROC-AUC |
|---|---|---|---|
| Logistic regression | 73.3% | 0.724 | 0.842 |
| Random forest | 70.0% | 0.690 | 0.848 |

I picked logistic regression because it had the higher F1 score. Random forest was slightly ahead on ROC-AUC. The test group is only 60 people, so these differences are too small to rank the models with confidence.

## Files

| File | What it is |
|---|---|
| `app.py` | The app |
| `heart-disease-prediction.ipynb` | Data checks, charts and training |
| `heart_model.pkl`, `scaler.pkl` | The saved model and scaling |

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Author

Mubarak Adesola Adedeji. [LinkedIn](https://linkedin.com/in/mubarak-adedeji-776804273), [GitHub](https://github.com/Mubydeji)

## Licence

MIT. You may use, change and build on this if you give credit.
