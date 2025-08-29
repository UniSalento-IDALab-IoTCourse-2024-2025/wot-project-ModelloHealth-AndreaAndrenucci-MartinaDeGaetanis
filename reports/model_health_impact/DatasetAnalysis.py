import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')


path_csv = 'ModelloHealth\\data\\model_health_impact\\air_quality_health_impact_data.csv'
root_dir = os.path.dirname(os.getcwd())
path_Dataset = os.path.join(root_dir, path_csv)

df = pd.read_csv(path_Dataset)

df = df.copy()

#numero rigehe e colonne
print("Numero di righe e colonne:")
print(df.shape)
print('\n')

#statistiche riassuntive solo per le colonne numeriche
print("Statistiche riassuntive delle colonne numeriche:")
print (df.describe())
print('\n')

#ricerca dei valori nulli e dei duplicati
print("Numero di valori nulli per ciascuna colonna:")
df_null = df.isnull().sum().to_frame(name='Missing Values')
print(df_null)
print('\n')

print("Il numero delle righe duplicate è: " +  str(df.duplicated().sum()))
print('\n')

#Identificazione degli outlier
#Sono stati individuati outliers in 3 features: RespiratoryCases, CardiovascularCases & HospitalAdmissions
def count_outliers(column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df[column][(df[column] < lower_bound) | (df[column] > upper_bound)]
    return len(outliers)

outliers = []
for index, col in enumerate(df.columns):
    outliers.append({
        'Feature' : col,
        'Num of outliers' : count_outliers(col)
    })
print(pd.DataFrame(outliers))


custom_palette = ['#FF6F61', '#FFA07A', '#FFDAB9', '#FFF5E1']

sns.set_palette(custom_palette)

for col in df.columns:
    plt.figure(figsize=(10, 6))
    sns.boxplot(x=col, data=df, palette=custom_palette)
    
    plt.title(f'Boxplot of {col}', fontdict={'font': 'Serif', 'color': 'k', 'size': 16, 'weight': 'bold'})
    
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.tick_params(axis='x', colors='k')  
    ax.tick_params(axis='y', colors='k')  
    ax.xaxis.label.set_color('k')  
    ax.yaxis.label.set_color('k')  
    
    #plt.show()


#Distribuzione delle features
#Si nota che in generale le distribuzioni sono asimmetriche
for col in df.columns:
    plt.figure(figsize=(10, 6))
    sns.kdeplot(x=col, data=df, fill=True, color='#A6B37D')
    
    plt.title(f'Distribution of {col}', fontdict={'font': 'Serif', 'color': 'k', 'size': 16, 'weight': 'bold'})
    
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.tick_params(axis='x', colors='k')  
    ax.tick_params(axis='y', colors='k')  
    ax.xaxis.label.set_color('k')  
    ax.yaxis.label.set_color('k')  
    
    #plt.show()

#matrice di correlazione
plt.figure(figsize=(25, 20))
num_deatures = df.columns.tolist()
num_deatures.remove('RecordID')
corr_matrix = df[num_deatures].corr()
sns.heatmap(corr_matrix, annot=True, cmap = ['#FFF5E0', '#FFD59C', '#FFB36B', '#FF8C42', '#E65C3C'], fmt='.3f')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
#plt.show()