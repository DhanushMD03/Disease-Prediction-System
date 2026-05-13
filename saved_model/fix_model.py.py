import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# 1. Load your training data
# If your files are inside a folder named 'Data', change the path to 'Data/training_data.csv'
train_df = pd.read_csv('training_data.csv')

# 2. Prepare the data (Separate symptoms from the disease name)
# Assuming 'prognosis' is the column with the disease names
X = train_df.drop('prognosis', axis=1)
y = train_df['prognosis']

# 3. Create and train a brand new model
print("Training a new model... please wait.")
model = RandomForestClassifier()
model.fit(X.values, y)

# 4. Save it to the 'saved_model' folder
if not os.path.exists('saved_model'):
    os.makedirs('saved_model')

joblib.dump(model, './saved_model/random_forest.joblib')
print("Success! New model saved to ./saved_model/random_forest.joblib")