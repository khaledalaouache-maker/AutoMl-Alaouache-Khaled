import h2o

from h2o.automl import H2OAutoML
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

print("=== AutoML Demo with H2O ===")

# Step 1: Create sample data (replace this with your actual data)
print("1. Creating sample dataset...")
X, y = make_classification(
n_samples=1000,
n_features=20,
n_informative=15,
n_redundant=5,
random_state=42
)

# Convert to DataFrame
feature_names = [f'feature_{i}' for i in range(X.shape[1])]
df = pd.DataFrame(X, columns=feature_names)
df['target'] = y

print(f"Dataset shape: {df.shape}")
print(f"Target distribution:\n{df['target'].value_counts()}")

# Step 2: Initialize H2O
print("\n2. Initializing H2O...")
h2o.init()

# Convert pandas DataFrame to H2O Frame
h2o_df = h2o.H2OFrame(df)

# Step 3: Define features and target
print("\n3. Setting up AutoML...")
x = h2o_df.columns
y = "target"
x.remove(y)

print(f"Features: {len(x)}")
print(f"Target: {y}")

# Step 4: Split the data
train, test = h2o_df.split_frame(ratios=[0.8], seed=42)
print(f"Training set: {train.shape[0]} rows")
print(f"Test set: {test.shape[0]} rows")

# Step 5: Run AutoML
print("\n4. Running AutoML (this may take a few minutes)...")
aml = H2OAutoML(
max_models=10, # Maximum number of models
seed=42, # Reproducibility
max_runtime_secs=300, # 5 minutes max runtime
verbosity="info" # Show progress
)

aml.train(x=x, y=y, training_frame=train)

# Step 6: Display results
print("\n5. AutoML Results:")
print("\nLeaderboard (Top Models):")
lb = aml.leaderboard
print(lb.head())

# Step 7: Get the best model
print(f"\nBest Model: {aml.leader.model_id}")
best_model = aml.leader

# Step 8: Make predictions
print("\n6. Making predictions...")
predictions = best_model.predict(test)
print("Predictions sample:")
print(predictions.head())

# Step 9: Model performance
print("\n7. Model Performance:")
performance = best_model.model_performance(test)
print(performance)

# Step 10: Shutdown H2O
print("\n8. Shutting down H2O...")
h2o.cluster().shutdown()

print("\n=== AutoML Complete ===")