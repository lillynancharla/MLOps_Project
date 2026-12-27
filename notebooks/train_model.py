import pandas as pd
import joblib
import mlflow

from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

df = pd.read_csv("data/tickets.csv")

X = df[["Priority"]]
y = df["Category"]

model = make_pipeline(
    OneHotEncoder(handle_unknown="ignore"),
    DecisionTreeClassifier(random_state=42)
)

model.fit(X, y)

predictions = model.predict(X)
accuracy = accuracy_score(y, predictions)

joblib.dump(model, "models/ticket_model.pkl")

mlflow.set_experiment("Ticket_Classification")

with mlflow.start_run():
    mlflow.log_param("model_type", "Decision Tree")
    mlflow.log_param("input_feature", "Priority")
    mlflow.log_metric("training_accuracy", accuracy)

print("Model training completed!")
print("Training accuracy:", accuracy)
