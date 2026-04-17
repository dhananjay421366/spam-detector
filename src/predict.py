import pickle
from preprocess import clean_text

# Load model
model = pickle.load(open("model/model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

def predict_spam(message):
    message = clean_text(message)
    vec = vectorizer.transform([message])
    result = model.predict(vec)[0]
    return "Spam" if result == 1 else "Not Spam"

# Test
if __name__ == "__main__":
    msg = input("Enter message: ")
    print(predict_spam(msg))