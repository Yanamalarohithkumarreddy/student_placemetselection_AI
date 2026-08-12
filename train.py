import pandas as pd
df=pd.read_csv('data/student.csv')
print(df)

#data splitting
X = df[[
    "aptitude",
    "technical",
    "communication",
    "projects"
]]
y = df["placement"]


print("Features:")
print(X)
print("\nTarget:")
print(y)


#train test split method
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

#random forest algorithm
from sklearn.ensemble import RandomForestClassifier


model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# model training
model.fit(X_train,y_train)

#Accuracy
from sklearn.metrics import accuracy_score

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)


new_student = [[80, 85, 75, 3]]

prediction = model.predict(new_student)

if prediction[0] == 1:
    print("Prediction: Student is likely to get placed")
else:
    print("Prediction: Student may not get placed")


import joblib

joblib.dump(model, "model/placement_model.pkl")

print("Model saved successfully!")