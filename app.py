import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Sample data
data = {
    'Hours': [1, 2, 3, 4, 5, 6, 7, 8],
    'Scores': [20, 30, 40, 50, 60, 70, 80, 90]
}

df = pd.DataFrame(data)

X = df[['Hours']]
y = df['Scores']

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
pickle.dump(model, open('model.pkl', 'wb'))

print("Model saved successfully")