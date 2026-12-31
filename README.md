# 1. Importing Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
 
# 2. Loading Dataset
df = pd.read_csv("Boston.csv")
 
# Display column names
print("Dataset Columns:", df.columns.tolist())
 
# 3. Data Preprocessing
# Select input and output columns
X = df.iloc[:, :-1]
y = df.iloc[:, -1]
 
# Remove missing values
data = pd.concat([X, y], axis=1).dropna()
X = data.iloc[:, :-1]
y = data.iloc[:, -1]
 
# 4. Train and Test Splitting
X_train, X_test, y_train, y_test = train_test_split(
	X, y, test_size=0.2, random_state=42)
 
# 5. Model Training
model = LinearRegression()
model.fit(X_train, y_train)
 
# 6. Testing and Evaluation
y_pred = model.predict(X_test)
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
 
# 7. Prediction
new_house = X.iloc[[0]].copy()
prediction = model.predict(new_house)
print("Predicted House Price:", prediction[0])
 
