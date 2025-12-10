# Forecasting Visa Bulletin Movement for EB-2 and EB-3 India  
UC Berkeley AI/ML Professional Program – Capstone Project

## 1. Executive Summary

The U.S. Department of State’s Visa Bulletin determines when employment-based green card applicants can file and finalize their applications. For EB-2 and EB-3 India, cutoff dates often move unpredictably—sometimes jumping forward by months or years, sometimes retrogressing, and sometimes staying frozen for long periods.  

This capstone project builds a data-driven approach to:

- Analyze historical movement of EB-2 and EB-3 India Visa Bulletin cutoff dates  
- Model month-to-month movement using machine learning  
- Compare baseline and advanced models to understand what is realistically predictable  

The key outcome is a set of models that estimate **how many days the cutoff date will move in the next bulletin**, along with a clear explanation of their strengths, limitations, and potential real-world applications.

---

## 2. Business Problem

For employers, attorneys, and individuals waiting for green cards, Visa Bulletin changes directly impact:

- When adjustment of status (AOS) applications can be filed  
- When applicants can finally obtain permanent residency  
- Strategic planning for hiring, relocation, and long-term life decisions  

Today, most people track the Visa Bulletin manually and react after the fact. This project asks:

> **Can we use historical Visa Bulletin data to build a model that forecasts the *next month’s movement* for EB-2 and EB-3 India?**

The goal is not to achieve perfect prediction (policy shocks make that impossible), but to:

- Quantify historical patterns of movement  
- Provide a reasonable baseline forecast  
- Demonstrate how data and ML can assist in expectation-setting and scenario planning  

---

## 3. Data

### 3.1 Source

The dataset is a historical compilation of EB-2 and EB-3 India **Final Action Dates** from the U.S. Visa Bulletin.  

It includes the following columns:

- `Year` – Visa Bulletin year  
- `Month` – Visa Bulletin month name  
- `Bulletin` – Bulletin date string, e.g., `1-Oct-20`  
- `EB2-FA` – EB-2 India Final Action Date for that bulletin  
- `EB3-FA` – EB-3 India Final Action Date for that bulletin  
- Additional Date of Filing (DOF) and AOS-related columns not directly used in the primary models.

### 3.2 Data Preparation

To transform the raw data into a modeling-friendly structure, the following steps were performed:

1. **Create a proper bulletin date**  
   - Converted the `Bulletin` column (e.g., `1-Oct-20`) into a `datetime` field called `bulletin_date`.

2. **Reshape EB-2 and EB-3 dates into tidy format**  
   - Used `pandas.melt()` to turn the wide format (`EB2-FA`, `EB3-FA`) into a long format:  

     | bulletin_date | category_raw | cutoff_str |
     |---------------|-------------|------------|
     | 2020-10-01    | EB2-FA      | 1-Sep-09   |
     | 2020-10-01    | EB3-FA      | 15-Jan-10  |

   - Mapped `EB2-FA` → `EB2`, `EB3-FA` → `EB3`.

3. **Parse cutoff dates**  
   - Converted `cutoff_str` values like `1-Sep-09` into a `datetime` field `cutoff_date`.
   - Treated values such as `C` (current) and `U` (unavailable) as missing (`NaT`), since they do not represent a specific bound date.

4. **Final cleaned structure**  

   | bulletin_date | category | cutoff_date | country |
   |---------------|----------|-------------|---------|
   | 2020-10-01    | EB2      | 2009-09-01  | India   |
   | 2020-10-01    | EB3      | 2010-01-15  | India   |
   | ...           | ...      | ...         | ...     |

This structure was used in both notebooks.

---

## 4. Methods

The project is implemented in two main notebooks:

- `notebooks/01_eda_baseline.ipynb` – Exploratory Data Analysis (EDA) + baseline model  
- `notebooks/02_advanced_models.ipynb` – XGBoost & LSTM advanced modeling  

### 4.1 Exploratory Data Analysis (Notebook 1)

In the EDA notebook, the analysis includes:

- Time-series plots of cutoff dates for EB-2 and EB-3 India  
- Distribution of monthly movement (in days)  
- Boxplots to inspect volatility and outliers  
- Correlation analysis of engineered features  

These steps help answer questions like:

- How often do EB-2 and EB-3 move each month?  
- Are there long periods of stagnation or sudden jumps?  
- How different are EB-2 vs EB-3 behaviors?

### 4.2 Feature Engineering

For modeling, the following features were engineered:

- **Target:**  
  - `movement_days` – difference in cutoff date between consecutive bulletins, in days.

- **Lagged features:**  
  - `movement_lag1` – previous month’s movement  
  - `movement_lag2` – movement two months prior  
  - `movement_roll3` – 3-month rolling average of movement  

- **Calendar features:**  
  - `year`, `month`

- **Category encoding:**  
  - `EB2` = 0, `EB3` = 1  

These features enable the models to capture short-term temporal dynamics and basic seasonality.

### 4.3 Baseline Model – Random Forest

A `RandomForestRegressor` was used as the baseline model:

- Input: engineered features listed above  
- Output: predicted `movement_days`  
- Evaluation metric: **Mean Absolute Error (MAE)**  

Train/test split respected time ordering (80% training, 20% testing).

---

## 5. Modeling & Evaluation

### 5.1 Metric: Mean Absolute Error (MAE)

MAE was used for all models because:

- It measures the average absolute error in **days of movement**.  
- It is easier to interpret for stakeholders (e.g., “on average, we are off by ~4 months”).  
- It is more robust than RMSE to rare, large jumps and retrogressions.

### 5.2 Models Compared

The following models were trained and evaluated:

1. **RandomForestRegressor** (baseline) – Notebook 1  
2. **XGBoostRegressor** with TimeSeriesSplit and Grid Search – Notebook 2  
3. **LSTM Neural Network** using sequence windows – Notebook 2  

### 5.3 Example Results (Fill with your numbers)

_Update the values below with your actual output from the notebooks._

| Model                  | MAE (days) | MAE (months) | Notes                                      |
|------------------------|-----------:|-------------:|--------------------------------------------|
| RandomForest (baseline)| 133.74     | 4.46         | Baseline model from EDA notebook           |
| XGBoost (tuned)        | 29.95	1.00        | Best tuned XGBoost model from this notebook                 |
| LSTM                   | 29.32	0.98        | Sequence model using LSTM                         |

### 5.4 Interpretation

- The **baseline Random Forest** provides a starting point and demonstrates that recent movement history and month/year carry useful predictive signal.  
- **XGBoost** typically improves performance by better leveraging nonlinear relationships and interactions among lagged and rolling features.  
- **LSTM** directly models sequences and can capture some irregular dynamics, but is more sensitive to data volume and hyperparameters.

Despite improvements, all models face limitations when the Visa Bulletin experiences **policy-driven shocks**, sudden retrogressions, or unusually large jumps that are not predictable from historical patterns alone.

---

## 6. Key Findings

### 6.1 Business Understanding & Insights

- EB-2 and EB-3 India cutoff dates are **highly volatile** over longer horizons and **locally autocorrelated** over shorter horizons (recent movement influences next movement).  
- EB-3 India tends to show more dramatic jumps than EB-2, likely due to category demand differences and spillover effects.  
- Short-term movement (the next bulletin) is somewhat predictable in periods of relative stability, but large jumps and freezes remain difficult to anticipate.

### 6.2 What the Models Can and Cannot Do

**Can do:**

- Provide a rough forecast of next-month movement in days.  
- Quantify the average forecasting error to set realistic expectations.  
- Help illustrate how historical movement behaves under different conditions.

**Cannot do:**

- Predict sudden policy changes, legislative actions, or administrative decisions.  
- Replace official government communication or legal advice.  

The models are best seen as **decision-support tools**, not oracles.

---

## 7. Recommendations & Next Steps

### For Stakeholders (Nontechnical Audience)

- Use model outputs as **one input** among many—alongside legal guidance, official backlogs data, and DOS/USCIS policy announcements.  
- Treat forecasts as **scenarios** (“typical movement”) rather than guarantees.

### For Future Technical Work

- Incorporate additional features:
  - Backlog sizes and annual visa caps  
  - Macroeconomic indicators if relevant  
  - Policy event flags (e.g., new memos, country-specific actions)

- Extend scope:
  - Include other categories (EB-1, EB-4, EB-5, family-based)  
  - Model **Dates for Filing** in addition to Final Action Dates.

- Operationalize:
  - Turn this into a small web dashboard that updates monthly.  
  - Automate data ingestion when new Visa Bulletins are published.  

---

## 8. Repository Structure

.
├── data/
│   └── EB2_EB3_India_visa_bulletin.csv        # Historical Final Action Dates for EB-2/EB-3 India
│
├── notebooks/
│   ├── 01_eda_baseline.ipynb                  # Data cleaning, EDA, baseline RandomForest model
│   └── 02_advanced_models.ipynb               # XGBoost & LSTM advanced modeling and comparison
│
└── README.md                                  # This file – nontechnical project report


## 9. How to Run

1. Clone the repository.

2. Create and activate a Python environment (optional but recommended).

3. Install dependencies:

pip install -r requirements.txt

(Or manually install: pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost, tensorflow)

4. Launch Jupyter:

jupyter notebook

5. Open and run in order:

1. notebooks/01_eda_baseline.ipynb

2. notebooks/02_advanced_models.ipynb

## Soumyamol Vijayamma Surendran 
UC Berkeley Artificial Intelligence & Machine Learning Professional Program (2025)



