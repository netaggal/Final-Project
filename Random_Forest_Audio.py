import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================================
# 1. טעינת הנתונים מתוך Audio_Features
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE_DIR, "audio_features.csv"))
df["Actor_ID"] = df["File_Name"].apply(lambda x: x.split("_")[0])

emotion_order = ["ANG", "HAP", "FEA", "DIS", "NEU", "SAD"]
feature_cols = [c for c in df.columns if c not in ["File_Name", "Emotion", "Actor_ID"]]

X = df[feature_cols]
y = df["Emotion"]
groups = df["Actor_ID"]

# ==========================================
# 2. חלוקה ל-Train / Test לפי שחקן
# ==========================================
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# ==========================================
# 3. אימון מודל Random Forest מכויל (נגד Overfitting)
# ==========================================
rf = RandomForestClassifier(
    n_estimators=300,      # יותר עצים ליציבות גבוהה יותר
    max_depth=12,          # הגבלת עומק העץ (לפחות אוברפיטינג: נסה גם 10)
    min_samples_leaf=5,    # מינימום 5 דוגמאות בעלה (לפחות אוברפיטינג: נסה גם 8)
    min_samples_split=10,  # מינימום 10 דוגמאות כדי לפצל צומת
    max_features=0.25,     # כל פיצול בודק 25% מהפיצ'רים
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)

train_acc = accuracy_score(y_train, rf.predict(X_train))
y_pred = rf.predict(X_test)
test_acc = accuracy_score(y_test, y_pred)

print(f"Train Accuracy: {train_acc:.4f}")
print(f"Test Accuracy:  {test_acc:.4f}")
print(f"Overfitting Gap: {train_acc - test_acc:.4f}\n")
print(classification_report(y_test, y_pred))

# ==========================================
# 4. מטריצת בלבול (Confusion Matrix)
# ==========================================
cm = confusion_matrix(y_test, y_pred, labels=emotion_order)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=emotion_order, yticklabels=emotion_order)
plt.title(f"Tuned Random Forest Confusion Matrix (Accuracy: {test_acc*100:.1f}%)")
plt.xlabel("Predicted Emotion")
plt.ylabel("True Emotion")
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "random_forest_tuned_cm.png"), dpi=150)
plt.show()

# ==========================================
# 5. גרף 15 הפיצ'רים החשובים ביותר
# ==========================================
importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)

plt.figure(figsize=(10, 6))
importances.head(15)[::-1].plot(kind="barh", color="seagreen")
plt.title("Top 15 Most Important Features (Tuned Random Forest)")
plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.grid(axis="x", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "random_forest_tuned_feature_importance.png"), dpi=150)
plt.show()