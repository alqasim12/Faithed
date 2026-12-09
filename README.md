# Baghdad AI Hackathon — Track 2: Smart Fraud Detection in Electronic Payments

> The dataset is synthetic and used for educational simulation. This project is a prototype and is not a production fraud detection system.

## Team
- Team name: ______________________
- Member 1: ______________________
- Member 2: ______________________
- Member 3 (optional): ______________________
- Member 4 (optional): ______________________
- GitHub repository link: ______________________ (add after publishing)
- Live demo link (GitHub Pages, optional): ______________________

## Project description
Electronic payments (cards, mobile wallets) are growing fast in Iraq, and fraudulent transactions are rare but costly. This project builds a binary classifier that flags suspicious transactions (`Is_Fraud` = 1) while keeping false alarms on normal customers low. Pipeline: **Data Cleaning → Preprocessing → Class Imbalance Handling → Model Training → Validation → Prediction**.

## Data
- `iraq_fraud_train.csv`: 615 rows with the label `Is_Fraud`. `iraq_fraud_test.csv`: 120 rows without the label.
- Columns: `Transaction_ID` (not used as a feature), `Hour_of_Day`, `City`, `Payment_Method`, `Merchant_Category`, `Device_Type`, `Amount_IQD`, `Distance_From_Home_km`, `Tx_Count_Last_1H`, `Account_Age_Days`, `Is_Foreign_IP`.
- Imbalanced: after cleaning, 90 of 600 transactions are fraud (15%). The data also has deliberate errors (duplicates, spelling variants, missing and impossible values, extreme amounts).

## Data cleaning and preprocessing
**Row-wise rules (fixed constants, no statistics learned from data):**
1. Removed exact duplicate rows (615 → 600).
2. Unified `City` (27 spellings in English/Arabic → 7 cities) and `Payment_Method` (18 spellings → 5 methods); the notebook asserts the counts and that test categories exist in train.
3. Impossible values set to missing: amount <= 0, hour outside 0–23, negative distance or account age, distance > 20,000 km, account age >= 100 years.
4. Missing `Device_Type` → `Unknown`.

**Learned steps (inside the sklearn `Pipeline`, re-fitted on the training part of every CV fold, so no data leakage):**
- **Outliers in `Amount_IQD`:** a few amounts are extreme (500,000,000 and 999,999,999 IQD). They are kept, not deleted. The amount is log-transformed and winsorized (capped) with Tukey fences on the log scale (Q1 − 1.5·IQR, Q3 + 1.5·IQR). On the training split the fences are 5,961 and 9,037,311 IQD: 6 high and 1 low values were capped, while every legitimate large amount (largest below the fence: 4,776,200 IQD) is untouched. The log scale is used because amounts are right-skewed, and raw-scale fences would cap legitimate large amounts.
- Missing numeric values → median. `StandardScaler` for Logistic Regression only (trees do not need it). One-Hot encoding for categorical columns.

## Class imbalance
`class_weight='balanced'` in all three models (SMOTE is not used) plus stratified splits. The threshold is the default 0.5 (no threshold tuning).

## Models and validation
Stratified 80/20 split of the cleaned training data (`Xtr` / `Xva`; validation = 120 rows, 18 fraud). The three models are compared with Repeated Stratified 5-fold CV (3 repeats) on `Xtr` only. `Xva` is used only to report metrics, and the test file is never used for training or model selection.

| Model | CV F1 (mean) | CV F1 (min) | Val F1 | Val Precision | Val Recall |
|---|---|---|---|---|---|
| Logistic Regression | 0.984 | 0.963 | 1.000 | 1.000 | 1.000 |
| **Random Forest (selected)** | 0.988 | 0.963 | 1.000 | 1.000 | 1.000 |
| HistGradientBoosting | 0.977 | 0.933 | 0.973 | 0.947 | 1.000 |

**Why Random Forest:** it has the highest mean repeated-CV F1 on the training split (0.988; next best Logistic Regression 0.984). The margin is small, so the choice is not decisive; Random Forest was kept because it needs no feature scaling and handles skewed numeric features. The validation split contains only 18 fraud rows, so validation scores are noisy, and the perfect validation scores of some models reflect the synthetic data, not real-world performance. The selected model is then retrained on all cleaned training data and predicts the test file: **17 of 120** test transactions are flagged as fraud.

## Files
| File | Purpose |
|---|---|
| `fraud_detection_track2.ipynb` | Full pipeline with saved outputs |
| `predictions.csv` | Final predictions: `Transaction_ID`, `Is_Fraud` (120 rows, same IDs and order as the test file) |
| `iraq_fraud_train.csv`, `iraq_fraud_test.csv` | Challenge data (needed to re-run the notebook) |
| `index.html` | Interactive demo "Fraud Radar" (works offline; can be hosted with GitHub Pages) |
| `requirements.txt` | Python dependencies |

## How to run
```bash
pip install -r requirements.txt
jupyter notebook fraud_detection_track2.ipynb   # or upload to Google Colab with the two CSV files
```
Run all cells in order; the last cell checks and regenerates `predictions.csv`. Tested with scikit-learn 1.9.1, pandas 3.0.6, numpy 2.5.4, matplotlib 3.11.2.

## Interactive demo (`index.html`)
Open the file in any browser, or enable GitHub Pages (Settings → Pages → deploy from the `main` branch, root folder). The page embeds the Random Forest produced by the notebook (its 150 trees, amount fences and medians are exported to JSON; its probabilities match the notebook's on every test row) and runs it locally in the browser. It offers scenario presets, a risk gauge, a "what drives the risk" breakdown and a replay of the test transactions. It is an educational prototype on synthetic data and is not connected to any bank or real payment system.
