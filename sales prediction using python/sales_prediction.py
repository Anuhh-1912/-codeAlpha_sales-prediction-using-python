import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load Dataset
data = pd.read_csv("Advertising Budget and data.csv")

# Input and Output
X = data[['TV Ad Budget ($)', 'Radio Ad Budget ($)',
       'Newspaper Ad Budget ($)']]
y = data['Sales ($)']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Model
model = LinearRegression()

# Train Model
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Print first 10 predictions
print(predictions[:10])
model = LinearRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Model trained successfully!")
