import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from flask import Flask, render_template, request

app = Flask(__name__)


data = pd.read_csv("house_data.csv")


X = data[["City", "Town", "Area", "SquareFeet", "Bedrooms"]]
y = data["Price"]


categorical_features = ["City", "Town", "Area"]
numeric_features = ["SquareFeet", "Bedrooms"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numeric_features)
    ]
)


model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model.fit(X_train, y_train)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    city = request.form["city"]
    town = request.form["town"]
    area = request.form["area"]
    sqft = int(request.form["sqft"])
    bedrooms = int(request.form["bedrooms"])

    sample = pd.DataFrame([{
        "City": city,
        "Town": town,
        "Area": area,
        "SquareFeet": sqft,
        "Bedrooms": bedrooms
    }])

    predicted_price = model.predict(sample)[0]
    return render_template("result.html", price=round(predicted_price, 2))

if __name__ == "__main__":
    app.run(debug=True)
