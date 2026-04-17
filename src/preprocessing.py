import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

def load_data(path):
    df = pd.read_csv(path)
    df = df.drop('customer_id', axis=1)
    X = df.drop('churn', axis=1)
    y = df['churn']
    return X,y

def preprocess_data(df):
    df1 = df.copy()
    
    df1['credit_score_bins'] = pd.cut(df1['credit_score'], bins=10, labels=False)
    df1['age_bins'] = pd.cut(df1['age'], bins=10, labels=False)
    df1['gender_age_bins'] = df1['gender'] +'_'+ df1['age_bins'].astype(str)
    
    return df1

def transform(X):
    num_cols = ['credit_score','age', 'balance', 'estimated_salary' ]
    cat_cols = ['country','gender','gender_age_bins']
    bin_cols = ['credit_score_bins','age_bins','tenure','products_number','credit_card','active_member']

    preprocessor = ColumnTransformer([
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
        ], remainder='passthrough')

    X_transformed = preprocessor.fit_transform(X)
    return X_transformed, preprocessor


def split_data(X,y):
    return train_test_split(X, y, test_size=0.2, random_state=42)

def handle_imbalance(X_train, y_train):
    sm = SMOTE(sampling_strategy='minority', random_state=42)
    X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)
    return X_train_sm, y_train_sm