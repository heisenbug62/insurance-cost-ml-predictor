import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# load data
df = pd.read_csv('insurance.csv')

# convert categorical → numeric
df = pd.get_dummies(df, drop_first=True)

# split features
X = df.drop('charges', axis=1)
y = df['charges']

# train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# model
model = LinearRegression()
model.fit(X_train, y_train)

# prediction
y_pred = model.predict(X_test)

# evaluation
# print("MAE:", mean_absolute_error(y_test, y_pred))
# print("R2:", r2_score(y_test, y_pred))

joblib.dump(model, "insurance_model.pkl")