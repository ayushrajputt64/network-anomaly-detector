import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import urllib.request

# ─── 1. LOAD DATASET ───────────────────────────────────────────────────────────
print("Downloading NSL-KDD dataset...")

train_url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.txt"
test_url  = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest+.txt"

columns = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes","land",
    "wrong_fragment","urgent","hot","num_failed_logins","logged_in","num_compromised",
    "root_shell","su_attempted","num_root","num_file_creations","num_shells",
    "num_access_files","num_outbound_cmds","is_host_login","is_guest_login",
    "count","srv_count","serror_rate","srv_serror_rate","rerror_rate",
    "srv_rerror_rate","same_srv_rate","diff_srv_rate","srv_diff_host_rate",
    "dst_host_count","dst_host_srv_count","dst_host_same_srv_rate",
    "dst_host_diff_srv_rate","dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate",
    "dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"
]

df_train = pd.read_csv(train_url, names=columns)
df_test  = pd.read_csv(test_url,  names=columns)
df = pd.concat([df_train, df_test], ignore_index=True)
df.drop("difficulty", axis=1, inplace=True)

print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# ─── 2. SIMPLIFY LABELS (normal vs attack) ─────────────────────────────────────
df["label"] = df["label"].apply(lambda x: "normal" if x.strip() == "normal" else "attack")
print(f"\nClass distribution:\n{df['label'].value_counts()}")

# ─── 3. ENCODE CATEGORICAL FEATURES ───────────────────────────────────────────
print("\nEncoding features...")
le = LabelEncoder()
for col in ["protocol_type", "service", "flag"]:
    df[col] = le.fit_transform(df[col])

df["label"] = le.fit_transform(df["label"])  # attack=0, normal=1

# ─── 4. SPLIT FEATURES AND TARGET ─────────────────────────────────────────────
X = df.drop("label", axis=1)
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training samples: {len(X_train)} | Test samples: {len(X_test)}")

# ─── 5. TRAIN RANDOM FOREST ────────────────────────────────────────────────────
print("\nTraining Random Forest... (this takes ~20 seconds)")
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
print("Training complete!")

# ─── 6. EVALUATE ──────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {acc * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["attack", "normal"]))

# ─── 7. PLOT CONFUSION MATRIX ─────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["attack", "normal"],
            yticklabels=["attack", "normal"])
plt.title("Confusion Matrix — NSL-KDD Network Anomaly Detector")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()
print("Saved: confusion_matrix.png")

# ─── 8. PLOT FEATURE IMPORTANCE ───────────────────────────────────────────────
importances = pd.Series(model.feature_importances_, index=X.columns)
top10 = importances.nlargest(10)

plt.figure(figsize=(8, 5))
top10.sort_values().plot(kind="barh", color="#534AB7")
plt.title("Top 10 Most Important Features")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.show()
print("Saved: feature_importance.png")

print("\nDone! Check your folder for the two saved charts.")