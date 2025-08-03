# train_model.py

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import pickle

# Load dataset
df = pd.read_csv('Bengaluru_House_Data.csv')

# Drop irrelevant columns
df = df.drop(['area_type', 'availability', 'society', 'balcony'], axis=1)
df = df.dropna()

# Create 'bhk' from 'size'
df['bhk'] = df['size'].apply(lambda x: int(x.split(' ')[0]))

# Convert 'total_sqft' to numeric
def convert_sqft_to_num(x):
    try:
        return float(x)
    except:
        tokens = x.split('-')
        if len(tokens) == 2:
            return (float(tokens[0]) + float(tokens[1])) / 2
        return None

df['total_sqft'] = df['total_sqft'].apply(convert_sqft_to_num)
df = df.dropna()

# Keep only numerical columns for this basic model
df = df[['total_sqft', 'bath', 'bhk', 'price']]

# Train/test split
X = df[['total_sqft', 'bath', 'bhk']]
y = df['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Save model
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model trained and saved as model.pkl")
