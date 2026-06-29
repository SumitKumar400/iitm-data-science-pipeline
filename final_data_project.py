import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_auc_score

warnings.filterwarnings('ignore')

class IITMDataPipeline:
    def __init__(self):
        self.pipeline = None
        self.best_model_name = None
        self.X_train, self.X_test, self.y_train, self.y_test = [None] * 4

    def generate_synthetic_data(self, filename="enterprise_churn_data.csv"):
        print("[1/5] Generating industrial dataset...")
        np.random.seed(42)
        n_samples = 1500
        
        data = pd.DataFrame({
            'Customer_Age': np.random.randint(18, 75, size=n_samples),
            'Annual_Income': np.random.normal(65000, 20000, size=n_samples),
            'Credit_Score': np.random.randint(300, 850, size=n_samples),
            'Monthly_App_Usage_Hrs': np.random.exponential(scale=15, size=n_samples),
            'Subscription_Type': np.random.choice(['Basic', 'Standard', 'Premium'], size=n_samples, p=[0.5, 0.3, 0.2]),
            'Tech_Support_Tickets': np.random.poisson(lam=2, size=n_samples),
            'Region': np.random.choice(['North', 'South', 'East', 'West'], size=n_samples),
            'Missing_Indicator': [np.nan if i % 12 == 0 else np.random.rand() for i in range(n_samples)],
            'Churn': np.random.choice([0, 1], size=n_samples, p=[0.75, 0.25])
        })
        data.to_csv(filename, index=False)
        print(f"Dataset successfully created and saved as: '{filename}'")
        return filename

    def execute_pipeline(self, data_path, target_column):
        print("[2/5] Loading data and auditing structures...")
        df = pd.read_csv(data_path)
        
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

        print(f"Features Detected -> Numeric: {len(numeric_features)} | Categorical: {len(categorical_features)}")

        # Numeric Transformation Pipeline
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        # Categorical Transformation Pipeline
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first'))
        ])

        # Bundle Preprocessing Engine
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ])

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )

        print("[3/5] Initializing Multi-Model Grid Optimization...")
        classifiers = {
            'Logistic_Regression': (LogisticRegression(max_iter=1000), {
                'classifier__C': [0.1, 1.0, 10.0]
            }),
            'Random_Forest': (RandomForestClassifier(random_state=42), {
                'classifier__n_estimators':,
                'classifier__max_depth': [5, 10]
            }),
            'Gradient_Boosting': (GradientBoostingClassifier(random_state=42), {
                'classifier__learning_rate': [0.05, 0.1],
                'classifier__n_estimators': [50, 100]
            })
        }

        best_score = 0
        best_model = None

        for name, (clf, params) in classifiers.items():
            model_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                             ('classifier', clf)])
            
            grid_search = GridSearchCV(model_pipeline, params, cv=3, scoring='f1', n_jobs=-1)
            grid_search.fit(self.X_train, self.y_train)
            
            print(f" -> Optimized {name} | Best Train F1-Score: {grid_search.best_score_:.4f}")
            
            if grid_search.best_score_ > best_score:
                best_score = grid_search.best_score_
                best_model = grid_search.best_estimator_
                self.best_model_name = name

        self.pipeline = best_model
        print(f"\n🏆 Champion Model Selected: {self.best_model_name}")

    def evaluate_and_plot(self):
        print("\n[4/5] Running Evaluations on Evaluation Holdout...")
        predictions = self.pipeline.predict(self.X_test)
        probabilities = self.pipeline.predict_proba(self.X_test)[:, 1]

        print("\n================== CLASSIFICATION REPORT ==================")
        print(classification_report(self.y_test, predictions))
        print(f"Accuracy Score : {accuracy_score(self.y_test, predictions):.4f}")
        print(f"ROC-AUC Score  : {roc_auc_score(self.y_test, probabilities):.4f}")
        print("===========================================================")

        print("\n[5/5] Visualizing Diagnostics and Matrix Plots...")
        cm = confusion_matrix(self.y_test, predictions)
        
        plt.figure(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Retained', 'Churned'], 
                    yticklabels=['Retained', 'Churned'])
        plt.title(f'Confusion Matrix - {self.best_model_name}')
        plt.ylabel('Actual Category')
        plt.xlabel('Predicted Category')
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    engine = IITMDataPipeline()
    generated_file = engine.generate_synthetic_data()
    engine.execute_pipeline(data_path=generated_file, target_column='Churn')
    engine.evaluate_and_plot()
    
    if os.path.exists(generated_file):
        os.remove(generated_file)
        print("\nPipeline execution complete. Cache files cleared clean.")
