# 🔍 Kredit Karta Firibgarligi Aniqlash Tizimi
### Ma'lumotlarni Intellektual Tahlil — Variant 4

> 5 ta Machine Learning model birgalikda ishlaydi.  
> Dataset: 284,807 ta haqiqiy bank tranzaksiyasi (Kaggle — ULB).  
> Natija: Fraud yoki Normal — 97%+ aniqlik bilan.

---

## 📋 Talablar

- Python **3.8** yoki undan yuqori
- Internet (o'rnatish uchun, bir marta)
- `creditcard.csv` fayli (Kaggle dan yuklab olingan)

---

## ⚙️ Kutubxonalarni O'rnatish

### 🐧 Linux (Ubuntu / Debian)

```bash
# 1. Python va pip borligini tekshir
python3 --version
pip3 --version

# 2. Agar tkinter yo'q bo'lsa (GUI uchun kerak)
sudo apt-get install python3-tk

# 3. Barcha kutubxonalarni o'rnat
pip3 install pandas scikit-learn imbalanced-learn matplotlib seaborn xgboost lightgbm Pillow --break-system-packages

# 4. Agar --break-system-packages ishlamasa
pip3 install pandas scikit-learn imbalanced-learn matplotlib seaborn xgboost lightgbm Pillow --user
```

### 🪟 Windows

```cmd
:: 1. Python borligini tekshir (CMD yoki PowerShell da)
python --version
pip --version

:: 2. Barcha kutubxonalarni o'rnat
pip install pandas scikit-learn imbalanced-learn matplotlib seaborn xgboost lightgbm Pillow

:: Agar xatolik chiqsa, yangilab ko'r
pip install --upgrade pip
pip install pandas scikit-learn imbalanced-learn matplotlib seaborn xgboost lightgbm Pillow
```

### 🍎 macOS

```bash
# 1. Homebrew orqali Python o'rnatish (agar yo'q bo'lsa)
brew install python3

# 2. Kutubxonalarni o'rnat
pip3 install pandas scikit-learn imbalanced-learn matplotlib seaborn xgboost lightgbm Pillow

# Agar xatolik chiqsa
pip3 install --user pandas scikit-learn imbalanced-learn matplotlib seaborn xgboost lightgbm Pillow
```

---

## ▶️ Dasturni Ishga Tushirish

### 🐧 Linux

```bash
# Fayl joylashgan papkaga o't
cd ~/Desktop/MIT\ maruza/

# Ishga tushir
python3 fraud_detection_v2.py
```

### 🪟 Windows

```cmd
:: Fayl joylashgan papkaga o't
cd C:\Users\<ISMING>\Desktop\

:: Ishga tushir
python fraud_detection_v2.py
```

### 🍎 macOS

```bash
# Fayl joylashgan papkaga o't
cd ~/Desktop/

# Ishga tushir
python3 fraud_detection_v2.py
```

---

## 🚀 Ishlatish Qo'llanmasi

Dastur ochilgandan keyin quyidagi tartibda ish qiling:

```
1️⃣  "📁 creditcard.csv Tanlash" tugmasini bosing
    └─ Yuklab olingan creditcard.csv faylini ko'rsating

2️⃣  Modellarni tanlang (barcha 5 tasi tavsiya etiladi)
    ├─ 🔵 Logistic Regression  — klassik baseline
    ├─ 🟠 Decision Tree        — daraxt modeli
    ├─ 🟢 Random Forest        — 100 ta daraxt
    ├─ 🔴 XGBoost              — gradient boosting
    └─ 🟣 LightGBM             — eng tez va aniq

3️⃣  "▶ TAHLILNI BOSHLASH" tugmasini bosing
    └─ 10 qadam ko'rinadi, har biri batafsil tushuntiriladi
    └─ Vaqt: ~3-10 daqiqa (kompyuter tezligiga qarab)

4️⃣  Tahlil tugagandan keyin:
    ├─ "🖼 GALEREYANI OCHISH"  → 10 ta grafik batafsil tafsir bilan
    └─ "🧪 REAL TEST"          → tranzaksiya simulatsiyasi

5️⃣  Real Test oynasida:
    ├─ "✅ Normal Namuna" — haqiqiy normal tranzaksiya yuklanadi
    ├─ "🚨 Fraud Namuna"  — haqiqiy fraud tranzaksiya yuklanadi
    └─ "🔍 TEKSHIRISH"   → 5 model ovoz beradi, natija chiqadi
```

---

## 📁 Natijalar

Tahlil tugagandan keyin `Desktop/Test/` papkasida quyidagi fayllar paydo bo'ladi:

| Fayl | Nima ko'rsatadi |
|------|----------------|
| `01_dataset_overview.png` | Dataset umumiy ko'rinishi |
| `02_missing_and_distribution.png` | Bo'sh qiymatlar va taqsimot |
| `03_correlation_heatmap.png` | O'zgaruvchilar korrelyatsiyasi |
| `04_smote_comparison.png` | SMOTE oldin/keyin taqqoslash |
| `05_all_models_comparison.png` | 5 model taqqoslamasi |
| `06_roc_curves.png` | ROC va Precision-Recall |
| `07_confusion_matrices.png` | Barcha modellar Confusion Matrix |
| `08_feature_importance.png` | Eng muhim belgilar |
| `09_winner_model_deep.png` | G'olib model chuqur tahlili |
| `10_final_summary.png` | Yakuniy xulosa |
| `natijalar_xulosa.txt` | Barcha natijalar matn ko'rinishida |

---

## ❓ Tez-Tez Uchraydigan Xatolar

### `ModuleNotFoundError: No module named 'tkinter'`
```bash
# Linux
sudo apt-get install python3-tk

# macOS
brew install python-tk
```

### `ImportError: cannot import name 'ImageTk' from 'PIL'`
```bash
pip3 install --upgrade Pillow --break-system-packages
# yoki
pip3 install --upgrade Pillow --user
```

### `ModuleNotFoundError: No module named 'lightgbm'`
```bash
pip3 install lightgbm --break-system-packages
```

### `ModuleNotFoundError: No module named 'xgboost'`
```bash
pip3 install xgboost --break-system-packages
```

### Dastur juda sekin ishlayapti
- Bu normal — 284,807 ta ma'lumot katta hajm
- Random Forest va XGBoost ko'proq vaqt oladi (~2-5 daqiqa)
- Sabr qiling, progress bar ko'rinadi

---

## 📊 Dataset Haqida

- **Manba:** [Kaggle — ULB Machine Learning Group](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Fayl:** `creditcard.csv` (150.83 MB)
- **Hajmi:** 284,807 ta tranzaksiya
- **Ustunlar:** Time, V1...V28 (PCA), Amount, Class
- **Fraud ulushi:** 492 ta (0.172%) — imbalanced dataset

---

## 🎓 Loyiha Haqida

```
Talaba  : [Ismingiz]
Fan     : Ma'lumotlarni Intellektual Tahlil
Variant : 4 — Fraud Detection
Dataset : Credit Card Fraud Detection (Kaggle)
Modellar: Logistic Regression, Decision Tree,
          Random Forest, XGBoost, LightGBM
Metrika : ROC-AUC (asosiy), F1, Precision, Recall
```

---

*Savollar bo'lsa — README ni qayta o'qing yoki xato xabarini to'liq ko'chiring.*
