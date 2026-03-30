import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
import joblib
import os



def load_processed_data(filepath):
    print('Loading processed data...')
    return pd.read_csv(filepath)

def prepare_data(df):

    df = df.drop(columns=['gender', 'Residence_type', 'smoking_status_formerly smoked', 'smoking_status_smokes', 'smoking_status_never smoked'], axis=1)

    X = df.drop('stroke', axis=1)
    y = df['stroke']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    smote = SMOTE(random_state=42)
    X__train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

    return X__train_resampled, X_test_scaled, y_train_resampled, y_test, scaler

#     pipeline = Pipeline([
#         ('scaler', StandardScaler()),
#         ('smote', SMOTE(random_state=42)),
#         ('model',LogisticRegression(
#         C=10,class_weight=None,
#         penalty= 'l2',
#         random_state=42,
#         max_iter=1000))
# ])
#     pipeline.fit(X_train, y_train)

def train_and_evaluate(X_train, X_test, y_train, y_test):

    print('Training Logistic Regression model...')

    model = LogisticRegression(
        C=10,class_weight=None,
        penalty= 'l2',
        random_state=42,
        max_iter=1000)
    
    model.fit(X_train,y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred))


    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)
    print("\n--- Metrics ---")
    print("Accuracy:", acc)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1:", f1)
    print("ROC-AUC:", roc)

    return model

def save_artifacts(model, scaler, model_path, scaler_path):
    """Saves the trained model and the scaler for future use."""
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"Model and scaler saved to {os.path.dirname(model_path)}")


if __name__ == "__main__":
    DATA_PATH = "./data/processed/clean_stroke_data.csv"
    MODEL_OUTPUT = "./models/logistic_regression.pkl"
    SCALER_OUTPUT = "./models/scaler.pkl"
    
    df = load_processed_data(DATA_PATH)
    X_train, X_test, y_train, y_test, scaler = prepare_data(df)
    trained_model = train_and_evaluate(X_train, X_test, y_train, y_test)
    
    save_artifacts(trained_model, scaler, MODEL_OUTPUT, SCALER_OUTPUT)