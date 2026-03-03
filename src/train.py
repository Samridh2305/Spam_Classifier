import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import pickle
import os

def train_model():
    data = pd.read_csv("dataset/spam.csv", encoding='latin-1')
    data = data.iloc[:, 0:2]
    data.columns = ['label', 'message']
    data['label'] = data['label'].map({'ham': 0, 'spam': 1})

    X_train, X_test, y_train, y_test = train_test_split(
        data['message'],
        data['label'],
        test_size=0.2,
        random_state=0
    )

    vectorizer = TfidfVectorizer()
    X_train_tfidf = vectorizer.fit_transform(X_train)

    classifier = SVC(kernel='linear', random_state=0)
    classifier.fit(X_train_tfidf, y_train)

    os.makedirs("models", exist_ok=True)

    with open("models/svm_model.pkl", "wb") as f:
        pickle.dump(classifier, f)

    with open("models/vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("Model trained and saved successfully.")

if __name__ == "__main__":
    train_model()