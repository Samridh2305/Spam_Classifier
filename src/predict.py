import pickle

# Load model
with open("models/svm_model.pkl", "rb") as f:
    classifier = pickle.load(f)

with open("models/vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Sample prediction
sample = ["Congratulations! You won a free ticket. Call now!"]

sample_tfidf = vectorizer.transform(sample)
prediction = classifier.predict(sample_tfidf)

if prediction[0] == 1:
    print("Spam")
else:
    print("Not Spam")