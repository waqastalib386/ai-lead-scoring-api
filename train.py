import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
import pickle

df = pd.read_csv("data/leads.csv")

le = LabelEncoder()
df["lead_source"] = le.fit_transform(df["lead_source"])

X = df.drop("converted", axis=1)
y = df["converted"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

with open("model/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("model/encoder.pkl", "wb") as f:
    pickle.dump(le, f)
