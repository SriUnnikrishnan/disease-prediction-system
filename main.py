from sklearn.tree import DecisionTreeClassifier
from flask import Flask, render_template, request
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier()
app = Flask(__name__)

# Load and train model
data = pd.read_csv("data.csv")
X = data.drop("disease", axis=1)
y = data["disease"]

model = DecisionTreeClassifier()
model.fit(X, y)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        fever = int(request.form["fever"])
        cough = int(request.form["cough"])
        headache = int(request.form["headache"])
        fatigue = int(request.form["fatigue"])

        input_data = pd.DataFrame([[fever, cough, headache, fatigue]],
                                  columns=["fever", "cough", "headache", "fatigue"])

        prediction = model.predict(input_data)[0]

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)