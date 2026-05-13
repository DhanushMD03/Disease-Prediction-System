import pandas as pd 
from sklearn.ensemble import RandomForestClassifier 
import joblib 
import os 
train_df = pd.read_csv('training_data.csv') 
X = train_df.drop('prognosis', axis=1) 
y = train_df['prognosis'] 
model = RandomForestClassifier().fit(X.values, y) 
if not os.path.exists('saved_model'): os.makedirs('saved_model') 
joblib.dump(model, './saved_model/random_forest.joblib') 
print('Success! Model created.') 
