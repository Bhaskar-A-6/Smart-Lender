import numpy as np 
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from sklearn.metrics import accuracy_score,confusion_matrix,classification_report,f1_score
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score

import pickle
import warnings

warnings.filterwarnings('ignore')

# 1. Load Data
df = pd.read_csv("loan_prediction.csv")

numerical_features = df.select_dtypes(include = [np.number]).columns
categorical_features = df.select_dtypes(include=['object']).columns

# 2. Handle Missing Values
df['Gender'] = df['Gender'].fillna(df['Gender'].mode()[0])
df['Married'] = df['Married'].fillna(df['Married'].mode()[0])
df['Dependents'] = df['Dependents'].str.replace('+','')
df['Dependents'] = df['Dependents'].fillna(df['Dependents'].mode()[0])
df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].mode()[0])
df['Self_Employed'] = df['Self_Employed'].fillna(df['Self_Employed'].mode()[0])
df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode()[0])
df['Credit_History'] = df['Credit_History'].fillna(df['Credit_History'].mode()[0])

# 3. Encode Categorical Variables to Numbers
df['Gender'] = df['Gender'].map({'Male':1, 'Female':0})

df['Dependents'] = df['Dependents'].map({'0':0, '1':1, '2':2, '3':3})

df['Married'] = df['Married'].map({'Yes':1, 'No':0})

df['Self_Employed'] = df['Self_Employed'].map({'Yes':1, 'No':0})

df['Property_Area'] = df['Property_Area'].map({
    'Urban':2,
    'Semiurban':1,
    'Rural':0
})

df['Education'] = df['Education'].map({
    'Graduate':1,
    'Not Graduate':0
})
print(df.dtypes)
# Aggressively strip spaces and force 'Y' to 1 and 'N' to 0 as integers
df['Loan_Status'] = np.where(df['Loan_Status'].astype(str).str.strip() == 'Y', 1, 0)

# Force Integer Types
df['CoapplicantIncome'] = df['CoapplicantIncome'].astype("int64")
df['LoanAmount'] = df['LoanAmount'].astype("int64")
df['Loan_Amount_Term'] = df['Loan_Amount_Term'].astype("int64")
df['Credit_History'] = df['Credit_History'].astype("int64")

le = LabelEncoder()
df['Loan_ID'] = le.fit_transform(df.Loan_ID)

# 4. Handle Imbalanced Data
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek

# FIXED: Added 'sampling_strategy='
smote = SMOTETomek(sampling_strategy=0.90) 

y = df['Loan_Status']
x = df.drop(columns=['Loan_Status', 'Loan_ID']) 
print(x.dtypes)

# THIS IS THE FIX: Automatically convert any leftover text into numbers!
# x = pd.get_dummies(x, drop_first=True)

# Now SMOTE will only see numbers
x_bal, y_bal = smote.fit_resample(x, y)

# 5. Scale the Data
scaler = StandardScaler()
x_bal = scaler.fit_transform(x_bal)
x_bal = pd.DataFrame(x_bal)
print("Features Preview:\n", x.head())

# 6. Train/Test Split
x_train, x_test, y_train, y_test = train_test_split(x_bal, y_bal, test_size = 0.33, random_state = 42)

# 7. Initialize and Train XGBoost
xg = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=4,
    random_state=42,
    eval_metric='logloss'
)
xg.fit(x_train, y_train)

# 8. Evaluate Model
yPred = xg.predict(x_test)
y_pred1 = xg.predict(x_train)

print("\n****XGBoost Classifier****")
print("Confusion matrix:")
print(confusion_matrix(y_test, yPred)) 

print("\nClassification report:")
print(classification_report(y_test, yPred))

xgboost_test_accuracy = accuracy_score(y_test, yPred)
xgboost_train_accuracy = accuracy_score(y_train, y_pred1)

print("Testing accuracy:", xgboost_test_accuracy)
print("Training accuracy:", xgboost_train_accuracy)

print("F1 Score (Weighted):", f1_score(y_test, yPred, average='weighted'))

cv = cross_val_score(xg, x_train, y_train, cv=5)
print("cross_val_score:  ", np.mean(cv))

# 9. Save Model
pickle.dump(xg, open('model.pkl','wb'))
print("\nModel saved successfully as 'model.pkl'!")