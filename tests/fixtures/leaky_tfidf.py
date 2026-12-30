import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df = pd.read_csv("comments.csv")
df["age"] = df["age"].fillna(df["age"].mean())
vectorizer = TfidfVectorizer(max_features=30000)
X = vectorizer.fit_transform(df["text"])
X_train, X_test, y_train, y_test = train_test_split(X, df["label"], test_size=0.2)
model = LogisticRegression().fit(X_train, y_train)
print(accuracy_score(y_test, model.predict(X_test)))
