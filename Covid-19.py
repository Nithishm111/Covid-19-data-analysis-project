# Importing required libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Step 1: Import the dataset
df = pd.read_csv("https://raw.githubusercontent.com/SR1608/Datasets/main/covid-data.csv", sep=",")

# Step 2: High Level Data Understanding
print("2a. Shape (rows, columns):", df.shape)
print("\n2b. Data Types:\n", df.dtypes)
print("\n2c. Info:")
df.info()
print("\n2d. Describe:\n", df.describe(include='all'))

# Step 3: Low Level Data Understanding
print("\n3a. Unique locations:", df['location'].nunique())
print("\n3b. Continent with max frequency:\n", df['continent'].value_counts().idxmax())
print("\n3c. Max & Mean total_cases:", df['total_cases'].max(), df['total_cases'].mean())
print("\n3d. Quartiles of total_deaths:\n", df['total_deaths'].quantile([0.25, 0.5, 0.75]))
print("\n3e. Continent with max human_development_index:", df.groupby('continent')['human_development_index'].max().idxmax())
print("\n3f. Continent with min gdp_per_capita:", df.groupby('continent')['gdp_per_capita'].min().idxmin())

# Step 4: Filter the dataframe with selected columns
df = df[['continent', 'location', 'date', 'total_cases', 'total_deaths', 'gdp_per_capita', 'human_development_index']]

# Step 5: Data Cleaning
df = df.drop_duplicates()  # 5a
print("\n5b. Missing values:\n", df.isnull().sum())
df = df.dropna(subset=['continent'])  # 5c
df = df.fillna(0)  # 5d

# Step 6: Date time format
df['date'] = pd.to_datetime(df['date'])  # 6a
df['month'] = df['date'].dt.month  # 6b

# Step 7: Data Aggregation
df_groupby = df.groupby('continent').max().reset_index()  # 7a, 7b
print("\n7. Grouped DataFrame:\n", df_groupby)

# Step 8: Feature Engineering
df_groupby['total_deaths_to_total_cases'] = df_groupby['total_deaths'] / df_groupby['total_cases']

# Step 9: Data Visualization

# 9a. Univariate analysis on gdp_per_capita
plt.figure(figsize=(8, 5))
sns.histplot(df['gdp_per_capita'], kde=True)
plt.title('Distribution of GDP per Capita')
plt.xlabel('GDP per Capita')
plt.ylabel('Frequency')
plt.show()

# 9b. Scatter plot of total_cases & gdp_per_capita
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x='gdp_per_capita', y='total_cases')
plt.title('Total Cases vs GDP per Capita')
plt.xlabel('GDP per Capita')
plt.ylabel('Total Cases')
plt.show()

# 9c. Pairplot on df_groupby
sns.pairplot(df_groupby)
plt.suptitle('Pairplot for Grouped Data', y=1.02)
plt.show()

# 9d. Bar plot of continent with total_cases
sns.catplot(data=df_groupby, x='continent', y='total_cases', kind='bar', height=5, aspect=2)
plt.title('Total Cases by Continent')
plt.xlabel('Continent')
plt.ylabel('Total Cases')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Step 10: Save the df_groupby dataframe to CSV
df_groupby.to_csv("df_groupby.csv", index=False)
print("\n10. Data saved to 'df_groupby.csv'")
