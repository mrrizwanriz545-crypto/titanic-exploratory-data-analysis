# Elevate Labs AI & ML Internship — Task 2: Exploratory Data Analysis (EDA)

## 📌 Project Overview
This repository contains the complete **Exploratory Data Analysis (EDA)** submission for **Task 2** of the **Elevate Labs AI & ML Internship (Ministry of MSME, Govt. of India)**. Using the **Titanic Passenger Dataset**, this project applies descriptive statistics, distribution diagnostics, outlier detection, and bivariate/multivariate visualizations to uncover underlying patterns and prepare actionable insights for downstream machine learning modeling.

---

## 🛠️ Tools & Libraries Used
* **Python 3**
* **Pandas & NumPy** — Data loading, summary statistics, missing value auditing, and aggregation
* **Matplotlib & Seaborn** — Histograms, KDE curves, boxplots, correlation heatmaps, and pairplots
* **Plotly** — Interactive multi-dimensional scatter dashboard (`screenshots/interactive_eda_dashboard.html`)
* **Jupyter Notebook** — Reproducible step-by-step analysis (`EDA_Titanic.ipynb`)

---

## 📂 Repository Structure
```text
Elevate-Labs-AI-ML-Task-2-EDA/
├── data/
│   └── titanic.csv                                 # Dataset (891 rows, 12 features)
├── screenshots/
│   ├── 01_categorical_survival_analysis.png        # Survival counts by Gender & Class
│   ├── 02_numeric_histograms.png                   # Histograms with KDE, Mean & Median
│   ├── 03_numeric_boxplots.png                     # Outlier detection & subgroup boxplots
│   ├── 04_correlation_matrix.png                   # Pearson correlation heatmap
│   ├── 05_feature_pairplot.png                     # Pairwise scatter & KDE distributions
│   ├── 06_missing_values_heatmap.png               # Missing data visualization
│   └── interactive_eda_dashboard.html              # Interactive Plotly scatter dashboard
├── EDA_Titanic.ipynb                               # Interactive Jupyter Notebook
├── eda_analysis.py                                 # Standalone Python EDA script
├── requirements.txt                                # Python dependencies
├── .gitignore                                      # Git ignore rules
└── README.md                                       # Project documentation & interview Q&A
```

---

## 📊 Summary Statistics & Data Audit

| Feature | Count | Mean | Median (50%) | Std Dev | Min | 25% (Q1) | 75% (Q3) | Max | Skewness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Survived** | 891 | 0.48 | 0.00 | 0.50 | 0.00 | 0.00 | 1.00 | 1.00 | — |
| **Pclass** | 891 | 2.28 | 3.00 | 0.85 | 1.00 | 1.00 | 3.00 | 3.00 | — |
| **Age** | 714 | 29.38 | 28.10 | 13.84 | 0.40 | 19.73 | 38.50 | 68.90 | **0.24** |
| **SibSp** | 891 | 0.53 | 0.00 | 1.13 | 0.00 | 0.00 | 1.00 | 8.00 | **4.07** |
| **Parch** | 891 | 0.41 | 0.00 | 0.85 | 0.00 | 0.00 | 1.00 | 6.00 | **2.76** |
| **Fare** | 891 | 34.22 | 17.57 | 46.63 | 2.24 | 10.67 | 35.52 | 512.33 | **3.87** |

### Missing Values Summary
* **`Cabin`**: 672 missing (`75.42%`) — Heavily concentrated in 2nd and 3rd Class (informative missingness indicating lack of a private cabin).
* **`Age`**: 177 missing (`19.87%`) — Best imputed using median age grouped by `Pclass` and `Sex`.
* **`Embarked`**: 2 missing (`0.22%`) — Best imputed with the mode (`S` - Southampton).

---

## 🔍 Visual Findings & Feature-Level Inferences

### 1. Survival Breakdown by Gender & Passenger Class
![Categorical Survival Analysis](screenshots/01_categorical_survival_analysis.png)
* **Gender Disparity:** Female passengers had an **81.04%** survival rate compared to **29.61%** for males, reflecting the *"women and children first"* evacuation protocol.
* **Class Advantage:** 1st Class passengers achieved a **67.81%** survival rate, substantially higher than 2nd Class (**46.24%**) and 3rd Class (**40.00%**).

### 2. Feature Distributions & Skewness (Histograms + KDE)
![Numeric Histograms](screenshots/02_numeric_histograms.png)
* **`Age` (Skewness = `0.24`):** Approximately bell-shaped and symmetric, centered around a mean of `29.38` years and median of `28.10` years.
* **`Fare` (Skewness = `3.87`):** Strongly right-skewed; the mean (`$34.22`) is nearly double the median (`$17.57`) due to luxury 1st Class tickets reaching `$512.33`.
* **`SibSp` (`4.07`) & `Parch` (`2.76`):** Heavily zero-inflated, showing most passengers traveled solo.

### 3. Outlier Detection (Boxplots)
![Numeric Boxplots](screenshots/03_numeric_boxplots.png)
* **`Fare` Outliers:** Numerous upper-tail outliers exist above the upper whisker (`Q3 + 1.5 * IQR`), driven almost entirely by 1st Class suite fares.
* **`Age` Across Classes:** 1st Class passengers are noticeably older (median ~38) than 3rd Class passengers (median ~25), and children in 2nd/3rd Class had visibly higher survival rates than older adults in those classes.

### 4. Correlation Matrix & Multivariate Pairplot
| Correlation Matrix | Feature Pairplot |
| :---: | :---: |
| ![Correlation Matrix](screenshots/04_correlation_matrix.png) | ![Feature Pairplot](screenshots/05_feature_pairplot.png) |

* **`Pclass` vs. `Fare` ($r = -0.62$):** Strongest negative correlation—higher passenger class (lower numeric value `1`) corresponds to significantly higher ticket fares.
* **`Pclass` vs. `Age` ($r = -0.36$):** Older passengers disproportionately occupied 1st Class cabins.
* **`Survived` Correlations:** Among numeric variables, `Pclass` ($r = -0.23$) and `Fare` ($r = +0.19$) show the strongest linear associations with survival.

### 5. Missing Data Pattern
![Missing Values Heatmap](screenshots/06_missing_values_heatmap.png)

---

## 🚀 How to Run Locally
1. Clone this repository:
   ```bash
   git clone https://github.com/<your-username>/Elevate-Labs-AI-ML-Task-2-EDA.git
   cd Elevate-Labs-AI-ML-Task-2-EDA
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Python script or open the Jupyter Notebook:
   ```bash
   python eda_analysis.py
   # OR
   jupyter notebook EDA_Titanic.ipynb
   ```

---

## 💡 Internship Interview Questions & Answers

### 1. What is the purpose of EDA?
Exploratory Data Analysis (EDA) is the initial step in any data science or machine learning workflow aimed at understanding the underlying structure, distributions, anomalies, missing values, and relationships within a dataset before applying predictive models. It helps validate assumptions, guide feature engineering, and prevent garbage-in, garbage-out modeling errors.

### 2. How do boxplots help in understanding a dataset?
Boxplots summarize a feature's five-number summary (**minimum, Q1, median, Q3, and maximum**) in a compact visual format. They immediately reveal:
* **Central tendency** (median line) and **spread** (Interquartile Range, `IQR = Q3 - Q1`).
* **Skewness** (asymmetry of the box and whiskers around the median).
* **Outliers** (individual points falling beyond `Q1 - 1.5×IQR` or `Q3 + 1.5×IQR`).

### 3. What is correlation and why is it useful?
Correlation quantifies the strength and direction of a linear (Pearson) or monotonic (Spearman) relationship between two numerical variables, ranging from `-1` (perfect negative) to `+1` (perfect positive), with `0` indicating no linear relationship. It is useful for identifying predictive features correlated with the target variable and detecting redundant features.

### 4. How do you detect skewness in data?
Skewness can be detected both **statistically** and **visually**:
* **Statistically:** Computing the skewness coefficient (`df.skew()`). Values near `0` indicate symmetry, `> +0.5` indicates right (positive) skewness, and `< -0.5` indicates left (negative) skewness. Comparing **Mean vs. Median** also helps (`Mean > Median` indicates right skew).
* **Visually:** Using histograms with KDE curves or boxplots to inspect tail length.

### 5. What is multicollinearity?
Multicollinearity occurs when two or more independent (predictor) features in a dataset are highly correlated with each other (e.g., `Pclass` and `Fare`, or `Cabin` deck and `Pclass`). In linear and logistic regression models, multicollinearity inflates the variance of coefficient estimates, making feature weights unstable and difficult to interpret. It can be diagnosed using a **correlation matrix** or **Variance Inflation Factor (VIF)**.

### 6. What tools do you use for EDA?
* **Data Manipulation & Statistics:** `Pandas`, `NumPy`, `SciPy`
* **Static Visualizations:** `Matplotlib`, `Seaborn`
* **Interactive Visualizations:** `Plotly`
* **Automated Profiling & Notebooks:** `Jupyter Notebook`, `ydata-profiling`

### 7. Can you explain a time when EDA helped you find a problem?
During EDA on the Titanic dataset, inspecting missing values and feature distributions uncovered two critical issues:
1. **`Cabin` was over 75% missing**, and missingness was not random—it occurred predominantly in 3rd Class. Simply dropping rows with missing values would have wiped out three-quarters of the dataset and biased the sample toward wealthy 1st Class passengers.
2. **`Fare` had extreme right skewness (`3.87`)** with maximum values over `$512` compared to a median of `$17.57`, signaling the need for log-transformation (`np.log1p`) and median-based rather than mean-based statistics.

### 8. What is the role of visualization in ML?
Visualization bridges raw numbers and human intuition across the entire ML lifecycle:
* **Pre-modeling:** Reveals class imbalances, skewed features, nonlinear relationships, and outliers that dictate preprocessing and model choice.
* **Post-modeling:** Evaluates model behavior through confusion matrices, ROC/PR curves, residual plots, and feature importance charts, making findings communicable to both technical and non-technical stakeholders.
