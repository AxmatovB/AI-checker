"""Ma'lumotni tayyorlash, modellarni yaratish va baholash (GUI'siz qism)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    accuracy_score, average_precision_score,
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb

from .config import RANDOM_STATE

REQUIRED_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
SCALED_COLUMNS = ("Time", "Amount")


def load_csv(path):
    """creditcard.csv ni o'qiydi va ustunlarni tekshiradi."""
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            "CSV faylda kerakli ustunlar yo'q: " + ", ".join(missing)
            + ". Kaggle'dagi creditcard.csv faylini tanlang.")
    return df


def split_and_scale(df, test_size=0.2, random_state=RANDOM_STATE):
    """X/y ga ajratadi, stratified train/test bo'ladi va Time, Amount ni
    miqyoslaydi.

    Scaler faqat TRAIN qismiga o'rgatiladi (fit), test qismiga esa faqat
    qo'llanadi (transform) — shunda test ma'lumoti o'rgatishga "sizmaydi".
    """
    X = df.drop("Class", axis=1).copy()
    y = df["Class"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)
    X_train = X_train.copy()
    X_test = X_test.copy()
    scalers = {}
    for col in SCALED_COLUMNS:
        sc = StandardScaler()
        X_train[col] = sc.fit_transform(X_train[[col]]).ravel()
        X_test[col] = sc.transform(X_test[[col]]).ravel()
        scalers[col] = sc
    return X_train, X_test, y_train, y_test, scalers


def scale_input(X, scalers):
    """Yangi tranzaksiya(lar)ga o'sha scalerlarni qo'llaydi."""
    X = X.copy()
    for col, sc in scalers.items():
        X[col] = sc.transform(X[[col]]).ravel()
    return X


def apply_smote(X_train, y_train, random_state=RANDOM_STATE):
    """Faqat train to'plamiga SMOTE qo'llaydi."""
    return SMOTE(random_state=random_state).fit_resample(X_train, y_train)


def get_model(name, y_fit, random_state=RANDOM_STATE):
    """Model obyektini qaytaradi.

    `y_fit` — model o'rgatiladigan y (SMOTE'dan keyingi yoki oldingi).
    Klass og'irligi shu y bo'yicha hisoblanadi: SMOTE ishlatilgan bo'lsa
    klasslar allaqachon teng, shuning uchun qo'shimcha og'irlik berilmaydi
    (aks holda fraud klassi ikki marta kuchaytirilib, noto'g'ri signallar
    ko'payadi).
    """
    y_fit = np.asarray(y_fit)
    n_pos = int((y_fit == 1).sum())
    n_neg = int((y_fit == 0).sum())
    balanced = n_pos > 0 and n_neg / n_pos < 1.5
    class_weight = None if balanced else "balanced"
    ratio = 1.0 if balanced else n_neg / max(n_pos, 1)

    if name == "Logistic Regression":
        # Kuchli regulyarizatsiya: C=0.01. scikit-learn 1.10+ da C o'rniga
        # alpha=1/C ishlatiladi, eski versiyalarda esa faqat C bor.
        reg = ({"alpha": 100.0} if "alpha" in LogisticRegression().get_params()
               else {"C": 0.01})
        return LogisticRegression(random_state=random_state, max_iter=1000,
                                  class_weight=class_weight, **reg)
    if name == "Decision Tree":
        return DecisionTreeClassifier(random_state=random_state, max_depth=10,
                                      class_weight=class_weight,
                                      min_samples_leaf=5)
    if name == "Random Forest":
        return RandomForestClassifier(random_state=random_state,
                                      n_estimators=100,
                                      class_weight=class_weight, n_jobs=-1,
                                      max_depth=12)
    if name == "XGBoost":
        return xgb.XGBClassifier(random_state=random_state, n_estimators=200,
                                 max_depth=6, learning_rate=0.1,
                                 scale_pos_weight=ratio,
                                 eval_metric="auc", verbosity=0, n_jobs=-1)
    if name == "LightGBM":
        return lgb.LGBMClassifier(random_state=random_state, n_estimators=200,
                                  max_depth=8, learning_rate=0.05,
                                  scale_pos_weight=ratio, verbosity=-1,
                                  n_jobs=-1)
    raise ValueError(f"Noma'lum model: {name}")


def evaluate(model, X_test, y_test):
    """Bashorat qiladi va metrikalarni qaytaradi (threshold = 0.5)."""
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "roc_auc":   roc_auc_score(y_test, proba),
        "pr_auc":    average_precision_score(y_test, proba),
        "f1":        f1_score(y_test, pred, zero_division=0),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall":    recall_score(y_test, pred, zero_division=0),
        "accuracy":  accuracy_score(y_test, pred),
        "model_obj": model,
    }
    return pred, proba, metrics


def pick_winner(all_metrics):
    """ROC-AUC bo'yicha eng yaxshi modelni tanlaydi."""
    return max(all_metrics, key=lambda n: all_metrics[n]["roc_auc"])
