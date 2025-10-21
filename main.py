
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Generate synthetic student data
np.random.seed(42)
n_samples = 100

data = {
    'StudentID': range(1, n_samples + 1),
    'Gender': np.random.choice(['Male', 'Female'], n_samples),
    'Age': np.random.randint(18, 25, n_samples),
    'HighSchoolGPA': np.random.uniform(2.5, 4.0, n_samples),
    'SATScore': np.random.randint(900, 1600, n_samples),
    'FamilyIncome': np.random.randint(30000, 150000, n_samples),
    'StudyHoursPerWeek': np.random.randint(5, 40, n_samples),
    'OnlinePlatformUsage': np.random.uniform(5, 60, n_samples), #minutes per day
    'ExtracurricularActivities': np.random.choice(['Yes', 'No'], n_samples),
    'GraduatedIn4Years': np.random.choice([0, 1], n_samples, p=[0.3, 0.7]) # 0: No, 1: Yes (70% graduation rate)
}

df = pd.DataFrame(data)

# Preprocessing
label_encoder = LabelEncoder()
df['Gender'] = label_encoder.fit_transform(df['Gender']) # Male: 1, Female: 0
df['ExtracurricularActivities'] = label_encoder.fit_transform(df['ExtracurricularActivities']) # Yes: 1, No: 0

# Feature Scaling
X = df.drop(['StudentID', 'GraduatedIn4Years'], axis=1)
y = df['GraduatedIn4Years']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model Training (Logistic Regression)
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Visualization (optional - requires matplotlib and seaborn)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# Feature Importance (Logistic Regression)
feature_importance = pd.DataFrame({'Feature': X.columns, 'Importance': abs(model.coef_[0])})
feature_importance = feature_importance.sort_values('Importance', ascending=False)
print("\nFeature Importance:")
print(feature_importance)