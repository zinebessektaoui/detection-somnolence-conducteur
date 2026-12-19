import os

open_path = "Open"
closed_path = "Closed"

open_images = os.listdir(open_path)
closed_images = os.listdir(closed_path)

print("Nombre des images yeux ouverts :", len(open_images))
print("Nombre des images yeux fermés :", len(closed_images))

import pandas as pd


df = pd.read_csv("eye_dataset_features.csv")


X = df[[
    "EAR",
    "WH_ratio",
    "mean_intensity",
    "std_intensity",
    "area",
    "aspect_ratio",
    "edge_density",
    "brightness"
]]
y = df["label"]

print(X.head())
print(y.head())

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Train: {X_train.shape[0]} lignes | Test: {X_test.shape[0]} lignes")

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


model = RandomForestClassifier(n_estimators=100, random_state=42)


model.fit(X_train, y_train)


y_pred = model.predict(X_test)


print(f"Accuracy du modèle : {accuracy_score(y_test, y_pred):.2%}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

import cv2
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# -----------------------------

# -----------------------------

open_path = "Open"
closed_path = "Closed"

data = []

# -----------------------------

# -----------------------------

def get_eye_features(img):

    
    img = cv2.resize(img, (100,100))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    
    gray = cv2.equalizeHist(gray)

    
    gray = cv2.GaussianBlur(gray,(5,5),0)

    
    _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return None

    c = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(c)

    roi = gray[y:y+h, x:x+w]

    mean_intensity = np.mean(roi)

    std_intensity = np.std(roi)

    area = cv2.contourArea(c)

    aspect_ratio = w / h

    edges = cv2.Canny(roi,50,150)

    edge_density = np.sum(edges > 0) / (w*h)

    wh_ratio = h / w

    ear = wh_ratio

    brightness = np.max(roi) - np.min(roi)

    return [
        ear,
        wh_ratio,
        mean_intensity,
        std_intensity,
        area,
        aspect_ratio,
        edge_density,
        brightness
    ]


# -----------------------------
# CLOSED images
# -----------------------------

for img_name in os.listdir(closed_path):

    img_path = os.path.join(closed_path, img_name)

    img = cv2.imread(img_path)

    if img is None:
        continue

    features = get_eye_features(img)

    if features:
        data.append(features + [0])


# -----------------------------
# OPEN images
# -----------------------------

for img_name in os.listdir(open_path):

    img_path = os.path.join(open_path, img_name)

    img = cv2.imread(img_path)

    if img is None:
        continue

    features = get_eye_features(img)

    if features:
        data.append(features + [1])


# -----------------------------
# dataframe
# -----------------------------

df = pd.DataFrame(data, columns=[
    "EAR",
    "WH_ratio",
    "mean_intensity",
    "std_intensity",
    "area",
    "aspect_ratio",
    "edge_density",
    "brightness",
    "label"
])

df.to_csv("eye_dataset_features.csv", index=False)

print("Dataset créé avec succès !")


# -----------------------------
# training
# -----------------------------

X = df[[
    "EAR",
    "WH_ratio",
    "mean_intensity",
    "std_intensity",
    "area",
    "aspect_ratio",
    "edge_density",
    "brightness"
]]

y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.15,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=500,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy :", accuracy*100,"%")

print("\nClassification Report:\n")

print(classification_report(y_test, y_pred))

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# -----------------------------
# Feature Importance Graph
# -----------------------------
plt.figure(figsize=(8,6))
plt.barh(X.columns, model.feature_importances_, color='skyblue')
plt.title("Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.tight_layout()
plt.savefig("feature_importance.png")  
plt.close()  

# -----------------------------
# Confusion Matrix Graph
# -----------------------------
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="coolwarm", linewidths=1, linecolor='black', cbar=False)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")  
plt.close() 

# -----------------------------
# test new image
# -----------------------------

test_images = ["test1.jpg", "test2.jpg"]

for img_name in test_images:

    img = cv2.imread(img_name)

    if img is None:
        print(img_name, "not found")
        continue

    features = get_eye_features(img)

    if features is not None:
        features_df = pd.DataFrame([features], columns=X.columns)
        prediction = model.predict(features_df)
        if prediction[0] == 1:
            result = "OPEN"
        else:
            result = "CLOSED"

        print(img_name, ":", result)

    else:
        print(img_name, ": Eye not detected")

        # -----------------------------
# camera detection
# -----------------------------

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

   
    features = get_eye_features(frame)

    if features is not None:

        features_df = pd.DataFrame([features], columns=X.columns)

        prediction = model.predict(features_df)

        if prediction[0] == 1:
            text = "EYE OPEN"
        else:
            text = "EYE CLOSED"

        cv2.putText(frame, text, (50,50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0,255,0), 2)

    cv2.imshow("Eye Detection", frame)

    #=======
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()