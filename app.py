from flask import Flask, request, jsonify
import pickle
from src.preprocess import clean_text

app = Flask(__name__)

model = pickle.load(open("model/model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))


@app.route("/")
def home():
    return "Spam Detection API Running!"


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    message = clean_text(data["message"])

    vec = vectorizer.transform([message])
    result = model.predict(vec)[0]

    return jsonify({"prediction": "Spam" if result == 1 else "Not Spam"})


if __name__ == "__main__":
    app.run(debug=True)
