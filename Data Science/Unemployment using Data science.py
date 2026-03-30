import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px


df1 = pd.read_csv(r"C:\Users\Computer House\Desktop\Data Science\Unemployment in India.csv", sep='\t')
df2 = pd.read_csv(r"C:\Users\Computer House\Desktop\Data Science\Unemployment_Rate_upto_11_2020.csv", sep='\t')

# Combine datasets 
df = pd.concat([df1, df2], ignore_index=True)
 
df.columns = df.columns.str.strip()

#  Check columns 
print("Columns:", df.columns)

# Rename columns 
df.rename(columns={
    'Estimated Unemployment Rate (%)': 'Unemployment_Rate',
    'Estimated Employed': 'Employed',
    'Estimated Labour Participation Rate (%)': 'Labour_Participation'
}, inplace=True)

# --- Convert Date column 
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

# Save combined dataset
df.to_csv("combined_unemployment_data.csv", index=False)


print(df.head())
print(df.shape)


print(df.isnull().sum())
print(df.describe())

print(df.groupby('Region')['Unemployment_Rate'].mean())
print(df.groupby('Region')['Unemployment_Rate'].max().sort_values(ascending=False))


sns.histplot(df['Unemployment_Rate'], kde=True)
plt.title("Unemployment Rate Distribution")
plt.show()

plt.figure(figsize=(12,6))
sns.barplot(x='Region', y='Unemployment_Rate', data=df)
plt.xticks(rotation=90)
plt.title("Unemployment Rate by Region")
plt.show()

sns.lineplot(x='Date', y='Unemployment_Rate', data=df)
plt.xticks(rotation=45)
plt.title("Unemployment Rate Over Time")
plt.show()

# --- Map Visualization ---
if 'latitude' in df.columns and 'longitude' in df.columns:
    fig = px.scatter_geo(
        df,
        lat='latitude',
        lon='longitude',
        color='Unemployment_Rate',
        hover_name='Region',
        size='Unemployment_Rate',
        title="Unemployment Rate in India"
    )
    fig.show()

# --- Machine Learning ---
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

X = df[['Employed','Labour_Participation']]
y = df['Unemployment_Rate']


X = X.dropna()
y = y.loc[X.index]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2)

model = LinearRegression()
model.fit(X_train,y_train)

pred = model.predict(X_test)
print("Model R2 Score:", r2_score(y_test, pred))