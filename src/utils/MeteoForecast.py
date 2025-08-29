import pandas as pd
import numpy as np
import pickle
import os

# -----------------------------
# Calcolo delle statistiche giornaliere (media e deviazione standard) 
# dal dataset storico e salvataggio in un file pickle.
# -----------------------------
def calculate_and_save_daily_stats(historical_data, filename='daily_stats.pkl'):

    daily_stats = historical_data.groupby(['month', 'day', 'Longitude', 'Latitude']).agg({
        'temperature': ['mean', 'std'],
        'humidity': ['mean', 'std'],
        'wind_speed': ['mean', 'std']
    })

    daily_stats.columns = ['_'.join(col) for col in daily_stats.columns]
    daily_stats = daily_stats.reset_index()

    with open(filename, 'wb') as f:
        pickle.dump(daily_stats, f)

    print(f"Daily stats calcolate e salvate in {filename}")
    return


# -----------------------------
# Generazione di una previsione meteo per un giorno specifico   
# data una latitudine e longitudine specifiche
# -----------------------------
def generate_single_day_forecast(latitude, longitude, target_date, daily_stats_file='daily_stats.pkl', random_seed=42):
    np.random.seed(random_seed)
    
    with open(daily_stats_file, 'rb') as f:
        daily_stats = pickle.load(f)
    
    if isinstance(target_date, str):
        target_date = pd.to_datetime(target_date)
    
    stats = daily_stats[
        (daily_stats['Latitude'] == latitude) &
        (daily_stats['Longitude'] == longitude) &
        (daily_stats['month'] == target_date.month) & 
        (daily_stats['day'] == target_date.day)
    ]
    
    if len(stats) > 0:
        temp = np.random.normal(stats.iloc[0]['temperature_mean'], stats.iloc[0]['temperature_std'])
        hum = np.random.normal(stats.iloc[0]['humidity_mean'], stats.iloc[0]['humidity_std'])
        wind = np.random.normal(stats.iloc[0]['wind_speed_mean'], stats.iloc[0]['wind_speed_std'])
    else:
        temp = np.random.normal(daily_stats['temperature_mean'].mean(), daily_stats['temperature_std'].mean())
        hum = np.random.normal(daily_stats['humidity_mean'].mean(), daily_stats['humidity_std'].mean())
        wind = np.random.normal(daily_stats['wind_speed_mean'].mean(), daily_stats['wind_speed_std'].mean())
    
    hum = np.clip(hum, 0, 100)
    wind = max(0, wind)
    
    return {
        'date': target_date.strftime('%d-%m-%Y'),
        'temperature': round(temp, 2),
        'humidity': round(hum, 2),
        'wind_speed': round(wind, 2)
    }


if __name__ == "__main__":
    root_dir = os.path.dirname(os.getcwd())
    path_dataset = 'ModelloHealth\\data\\model_pollution_forecast\\DatasetHealth.csv'
    percorso_dataset = os.path.join(root_dir, path_dataset)

    df = pd.read_csv(percorso_dataset)

    calculate_and_save_daily_stats(df)