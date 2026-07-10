from flask import Flask, request
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans

# -----------------------------
# Sample Dataset
# -----------------------------
data = {
    "Rainfall": [120,50,180,90,200,70,160,60,150,80],
    "WaterLevel": [6.5,3.2,8.1,4.5,9.0,3.8,7.5,3.5,7.0,4.0],
    "Humidity": [80,60,90,70,95,65,88,62,85,68],
    "Temperature": [30,35,28,32,27,34,29,33,30,31],
    "Flood": [1,0,1,0,1,0,1,0,1,0]
}

df = pd.DataFrame(data)

# -----------------------------
# Machine Learning Model (KNN)
# -----------------------------
X = df[["Rainfall","WaterLevel","Humidity","Temperature"]]
y = df["Flood"]

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)

# -----------------------------
# K-Means Clustering
# -----------------------------
kmeans = KMeans(n_clusters=2, random_state=0)
clusters = kmeans.fit_predict(df[["Rainfall","WaterLevel"]])

# -----------------------------
# Graph
# -----------------------------
plt.scatter(df["Rainfall"], df["WaterLevel"], c=clusters)
plt.xlabel("Rainfall")
plt.ylabel("Water Level")
plt.title("Flood Risk Clusters")
plt.show()

# -----------------------------
# Flask Web App
# -----------------------------
app = Flask(__name__)

@app.route("/")
def home():
    return """
    <h2>Rising Waters: Flood Prediction</h2>

    <form action="/predict" method="post">

    Rainfall:<br>
    <input name="rainfall"><br><br>

    Water Level:<br>
    <input name="water"><br><br>

    Humidity:<br>
    <input name="humidity"><br><br>

    Temperature:<br>
    <input name="temp"><br><br>

    <input type="submit" value="Predict">

    </form>
    """

@app.route("/predict", methods=["POST"])
def predict():

    rainfall = float(request.form["rainfall"])
    water = float(request.form["water"])
    humidity = float(request.form["humidity"])
    temp = float(request.form["temp"])

    sample = np.array([[rainfall, water, humidity, temp]])

    prediction = model.predict(sample)

    if prediction[0] == 1:
        result = "Flood Likely"
    else:
        result = "No Flood"

    return f"""
    <h2>Prediction Result</h2>

    <h3>{result}</h3>

    <a href="/">Predict Again</a>
    """

if __name__ == "__main__":
    app.run(debug=True)
