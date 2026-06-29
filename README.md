# IITM Data Science Pipeline (Enterprise Churn Analysis)

An enterprise-grade, end-to-end Machine Learning pipeline that automates synthetic data generation, advanced feature preprocessing, multi-model optimization, and diagnostic evaluation.

## 🚀 Key Features
- **Synthetic Data Engine**: Simulates realistic industrial customer data (demographics, usage metrics, missing indices).
- **Automated Preprocessing**: Seamlessly handles missing value imputation and scaling for numerical columns, alongside one-hot encoding for categorical variables via `ColumnTransformer`.
- **Hyperparameter Grid Optimization**: Explores parameter spaces for Logistic Regression, Random Forest, and Gradient Boosting simultaneously using `GridSearchCV`.
- **Champion Model Selector**: Automatically identifies, validates, and deploys the best-performing algorithm based on F1-Score metrics.
- **Diagnostic Visualizations**: Generates detailed classification matrices and evaluation analytics directly after execution.

## 🛠️ Tech Stack & Dependencies
- **Language**: Python 3.8+
- **Data Manipulation**: `numpy`, `pandas`
- **Machine Learning**: `scikit-learn`
- **Visualization**: `matplotlib`, `seaborn`

## ⚙️ Installation & Usage

1. Clone the repository:
   ```bash
   git clone https://github.com
   cd iitm-data-science-pipeline
   ```

2. Install dependencies:
   ```bash
   pip install numpy pandas scikit-learn matplotlib seaborn
   ```

3. Run the complete pipeline script:
   ```bash
   python final_data_project.py
   ```

## 📊 Pipeline Architecture
1. **[1/5]** Simulates dataset and saves locally as `enterprise_churn_data.csv`.
2. **[2/5]** Audits structural feature types (Numeric vs. Categorical).
3. **[3/5]** Evaluates models and selects the top-performing framework.
4. **[4/5]** Generates comprehensive performance reports (Precision, Recall, ROC-AUC).
5. **[5/5]** Displays confusion matrix visuals and clears cache.
