import csv
from pathlib import Path

import joblib
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

root = Path(__file__).resolve().parent

# X holds the measurements. y holds the correct sign for each row.
X, y = [], []
with (root / "data" / "sample.csv").open(newline="") as file:
    reader = csv.reader(file)
    header = next(reader)

    for line, row in enumerate(reader, start=2):
        if len(row) != 129:
            raise ValueError(f"CSV line {line}: expected 129 columns, got {len(row)}")
        y.append(row[0])
        X.append([float(value) for value in row[1:]])

# Set aside 20 of your 80 examples before the classifier sees them.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

# Each row shows what happened to examples of one actual sign.
labels = sorted(set(y))
matrix = confusion_matrix(y_test, predictions, labels=labels)
print("Predicted columns:", " | ".join(labels))
for label, counts in zip(labels, matrix):
    print(f"Actual {label:18} {counts.tolist()}")

correct = sum(guess == answer for guess, answer in zip(predictions, y_test))
print(f"Correct: {correct}/{len(y_test)}")

# Now that evaluation is done, use all 80 examples for the live version.
model.fit(X, y)
model_path = root / "Models" / "sign_classifier.joblib"
model_path.parent.mkdir(exist_ok=True)
joblib.dump(model, model_path)
print("Saved:", model_path)