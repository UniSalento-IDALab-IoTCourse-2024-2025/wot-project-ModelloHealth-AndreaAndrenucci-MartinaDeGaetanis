import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

root_dir = os.path.dirname(os.getcwd())
path_dataset = 'ModelloHealth\\data\\model_pollution_forecast\\Dataset.csv'
percorso_dataset = os.path.join(root_dir, path_dataset)

df = pd.read_csv(percorso_dataset)

df_health = df[["data_di_misurazione", "Longitude", "Latitude", "NO2_valore_inquinante_misurato", "O3_valore_inquinante_misurato", "PM10_valore_inquinante_misurato", "PM2.5_valore_inquinante_misurato", "SO2_valore_inquinante_misurato", "u10", "v10", "t2m", "d2m"]].copy()

# Funzione umidità relativa
def calculate_humidity_from_dewpoint(t2m_kelvin, d2m_kelvin):
    temp_c = t2m_kelvin - 273.15
    dewpoint_c = d2m_kelvin - 273.15

    #Formula Magnus per umidità relativa
    a, b = 17.27, 237.7
    alpha_temp = (a * temp_c) / (b + temp_c)
    alpha_dew = (a * dewpoint_c) / (b + dewpoint_c)
    humidity = 100 * np.exp(alpha_dew - alpha_temp)
    return np.clip(humidity, 0, 100)

# Funzione vento
def calculate_wind_speed(u10, v10):
    wind_speed = np.sqrt(u10**2 + v10**2)
    return wind_speed


df_health["humidity"] = calculate_humidity_from_dewpoint(df_health["t2m"], df_health["d2m"]).round(2)
df_health["wind_speed"] = calculate_wind_speed(df_health["u10"], df_health["v10"]).round(2)
df_health["temperature"] = df_health["t2m"].round(2)
df_health = df_health.drop(["u10", "v10", "t2m", "d2m"], axis=1)

# Creazione features temporali
df_health['data_di_misurazione'] = pd.to_datetime(df_health['data_di_misurazione'])

years = df_health['data_di_misurazione'].dt.year
months = df_health['data_di_misurazione'].dt.month
days = df_health['data_di_misurazione'].dt.day
hours = df_health['data_di_misurazione'].dt.hour
days_of_week = df_health['data_di_misurazione'].dt.dayofweek

df_health.insert(1, 'year', years)
df_health.insert(2, 'month', months)
df_health.insert(3, 'day', days)

df_health = df_health.rename(columns={
    "NO2_valore_inquinante_misurato": "NO2",
    "O3_valore_inquinante_misurato": "O3",
    "PM10_valore_inquinante_misurato": "PM10",
    "PM2.5_valore_inquinante_misurato": "PM2.5",
    "SO2_valore_inquinante_misurato": "SO2"
})

root_dir = os.path.dirname(os.getcwd())
csv_path = os.path.join(root_dir,"ModelloHealth", "data", "model_pollution_forecast", "DatasetHealth.csv")
df_health.to_csv(csv_path, index=False)
