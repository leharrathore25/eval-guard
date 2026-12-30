import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report

df = pd.read_csv("comments.csv")
X_train, X_test, y_train, y_test = train_test_split(df["text"], df["label"], test_size=0.2, random_state=42)
vectorizer = TfidfVectorizer(max_features=30000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
baseline = DummyClassifier(strategy="most_frequent").fit(X_train_vec, y_train)
model = LogisticRegression().fit(X_train_vec, y_train)
print(classification_report(y_test, model.predict(X_test_vec)))
