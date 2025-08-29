import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')


def preprocessing(df, target_column, test_size=0.2, random_state=42):
    
    X = df.drop(columns=[target_column]).copy()
    y = df[target_column].copy()
    
    # Funzione per rimuovere outlier tramite IQR
    def remove_outliers_iqr(data_col, factor=1.5):
        Q1 = data_col.quantile(0.25)
        Q3 = data_col.quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - factor * IQR
        upper = Q3 + factor * IQR
        return data_col.where((data_col >= lower) & (data_col <= upper))
    
    for col in X.columns:
        X[col] = remove_outliers_iqr(X[col])
    
    X = X.fillna(X.median())
    
    y = y.loc[X.index]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"\nDimensioni dataset: Train {X_train.shape}, Test {X_test.shape}")
    
    data = {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test
    }
    
    return data


def gradient_boosting_training(data):
    
    required_keys = ['X_train', 'X_test', 'y_train', 'y_test']
    if not all(key in data for key in required_keys):
        raise ValueError(f"Assenza di: {required_keys}")
    
    X_train, X_test = data['X_train'], data['X_test']
    y_train, y_test = data['y_train'], data['y_test']
    
    params = {
        'n_estimators': 50,
        'learning_rate': 0.1,
        'max_depth': 6,
        'subsample': 0.8,
        'min_samples_split': 10,
        'min_samples_leaf': 4,
        'random_state': 42
    }
    
    # Inizializzazione del modello
    model = GradientBoostingRegressor(**params)
    
    # Training
    model.fit(X_train, y_train)
    
    train_mse, test_mse = [], []
    train_r2, test_r2 = [], []
    
    for y_train_pred in model.staged_predict(X_train):
        train_mse.append(mean_squared_error(y_train, y_train_pred))
        train_r2.append(r2_score(y_train, y_train_pred))
    
    for y_test_pred in model.staged_predict(X_test):
        test_mse.append(mean_squared_error(y_test, y_test_pred))
        test_r2.append(r2_score(y_test, y_test_pred))
    
    fig, axes = plt.subplots(1, 2, figsize=(16,5))

    # Grafico MSE
    axes[0].plot(train_mse, label='Train MSE')
    axes[0].plot(test_mse, label='Test MSE')
    axes[0].set_xlabel('Numero di alberi')
    axes[0].set_ylabel('MSE')
    axes[0].set_title('Andamento MSE')
    axes[0].legend()
    axes[0].grid(True)

    # Grafico R²
    axes[1].plot(train_r2, label='Train R²')
    axes[1].plot(test_r2, label='Test R²')
    axes[1].set_xlabel('Numero di alberi')
    axes[1].set_ylabel('R²')
    axes[1].set_title('Andamento R²')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()
    
    return model


path_csv = 'ModelloHealth\\data\\model_health_impact\\air_quality_health_impact_data.csv'
root_dir = os.path.dirname(os.getcwd())
path_Dataset = os.path.join(root_dir, path_csv)

df = pd.read_csv(path_Dataset)

df = df.copy()
df = df.drop(columns=['HealthImpactClass', 'HospitalAdmissions', 'CardiovascularCases', 'RespiratoryCases', 'RecordID'])
df_processed = preprocessing(df, 'HealthImpactScore')


model = gradient_boosting_training(df_processed)
joblib.dump(model, 'models\\model_health_impact\\gb_model.pkl')
