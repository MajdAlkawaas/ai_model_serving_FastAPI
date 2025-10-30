from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestRegressor
from sklearn import linear_model

from sklearn.metrics import mean_squared_error, r2_score
import os
import pickle



# Load the dataset
diabetes = load_diabetes()
X, y = diabetes.data, diabetes.target


print(f"Dataset shape {X.shape}")
print(f"Features: {diabetes.feature_names}")
print(f"Target range: {y.min():.1f} to {y.max():.1f}")

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training samples: {X_train.shape[0]}")
print(f"Test samples: {X_test.shape[0]}")

###########################################################

# Train Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    max_depth=10
)

model.fit(X_train, y_train)


# Make prediction and evaluate
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse:.2f}")
print(f"R2 Score: {r2:.3f}")
###########################################################

# Saved the trained model
os.makedirs('model', exist_ok=True)

with open('app/models/diabetes_model_RF.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model trained and saved successfully")

###########################################################
###########################################################


# instantiate the model (using the default parameters)
reg  = linear_model.Ridge(alpha=.5)

# fit the model with data
reg .fit(X_train, y_train)

y_pred = reg .predict(X_test)

# Saved the trained model
os.makedirs('model', exist_ok=True)

with open('app/models/diabetes_model_reg.pkl', 'wb') as f:
    pickle.dump(reg, f)

print("Model trained and saved successfully")

