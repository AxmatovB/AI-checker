<p align="center">
  <img src="assets/banner.png" alt="Fraudulent Transaction Detector — kredit karta firibgarligini aniqlash" width="100%">
</p>

<p align="center">
  <a href="#haqida">Haqida</a> ·
  <a href="#natijalar">Natijalar</a> ·
  <a href="#dastur-oynalari">Dastur oynalari</a> ·
  <a href="#ornatish">O'rnatish</a> ·
  <a href="#ishga-tushirish">Ishga tushirish</a> ·
  <a href="#qanday-ishlaydi">Qanday ishlaydi</a> ·
  <a href="#loyiha-tuzilmasi">Tuzilma</a> ·
  <a href="#dataset">Dataset</a> ·
  <a href="#testlar">Testlar</a> ·
  <a href="#ozgarishlar">O'zgarishlar</a> ·
  <a href="#litsenziya">Litsenziya</a>
</p>

## Haqida

Kredit karta tranzaksiyalarida firibgarlikni (fraud) aniqlovchi o'quv loyihasi. "Ma'lumotlarni intellektual tahlil" fani, 4-variant.

- **5 ta model:** Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM.
- **Muvozanatsiz ma'lumot:** fraud atigi 0.173%, shuning uchun train qismiga SMOTE qo'llanadi.
- **Tkinter GUI:** 10 qadamli jarayon logi, 10 ta grafik galereyasi va "Real Test" oynasi.
- **Oynasiz rejim:** `--headless` bilan hamma qadamlar terminalda bajariladi.

## Natijalar

Quyidagi raqamlar shu repodagi kodni [Kaggle creditcard.csv](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) ustida ishga tushirib o'lchangan (2026-12-18, Python 3.12):

`python fraud_detection.py --headless` · test ulushi 20% (stratified) · `random_state=42` · SMOTE faqat train qismiga · threshold 0.5

Test to'plami: 56,962 tranzaksiya, shundan 98 tasi fraud.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Topilgan fraud | Noto'g'ri signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** ★ | **0.9799** | 0.8307 | 0.5321 | 0.8469 | 0.6535 | 83 / 98 | 73 |
| XGBoost | 0.9774 | **0.8556** | **0.6176** | 0.8571 | **0.7179** | 84 / 98 | 52 |
| Logistic Regression | 0.9701 | 0.7149 | 0.0586 | **0.9184** | 0.1102 | 90 / 98 | 1,445 |
| LightGBM | 0.9685 | 0.8111 | 0.4508 | 0.8878 | 0.5979 | 87 / 98 | 106 |
| Decision Tree | 0.8950 | 0.4262 | 0.0790 | 0.8061 | 0.1439 | 79 / 98 | 921 |

★ Dastur g'olibni ROC-AUC bo'yicha tanlaydi. PR-AUC, Precision va F1 bo'yicha esa XGBoost oldinda: u kamroq noto'g'ri signal beradi.

Accuracy jadvalda yo'q, chunki bu datasetda u aldamchi: hamma tranzaksiyani "normal" deb aytgan model ham 99.83% accuracy oladi.

<p align="center"><img src="docs/images/05_all_models_comparison.png" alt="Barcha modellar taqqoslamasi" width="100%"></p>
<p align="center"><img src="docs/images/07_confusion_matrices.png" alt="Barcha modellar confusion matrix" width="100%"></p>
<p align="center"><img src="docs/images/06_roc_curves.png" alt="ROC va Precision-Recall egri chiziqlari" width="100%"></p>

<details>
<summary>Boshqa grafiklar</summary>

<p align="center"><img src="docs/images/01_dataset_overview.png" alt="Dataset umumiy ko'rinishi" width="100%"></p>
<p align="center"><img src="docs/images/04_smote_comparison.png" alt="SMOTE oldin va keyin" width="100%"></p>
<p align="center"><img src="docs/images/08_feature_importance.png" alt="Feature importance" width="100%"></p>
<p align="center"><img src="docs/images/10_final_summary.png" alt="Yakuniy xulosa" width="100%"></p>

</details>

## Dastur oynalari

| Asosiy oyna | Galereya | Real Test |
|---|---|---|
| <img src="docs/images/gui-done.png" alt="Asosiy oyna"> | <img src="docs/images/gui-gallery.png" alt="Galereya"> | <img src="docs/images/gui-realtest.png" alt="Real Test"> |

Skrinshotlar Linux'da olingan, shuning uchun shrift va ranglar Windows yoki macOS'dagidan biroz farq qilishi mumkin.

## O'rnatish

Python 3.9 yoki yangiroq kerak (sinov Python 3.12 da o'tgan).

```bash
git clone https://github.com/AxmatovB/Fraudulent-transaction-detector.git
cd Fraudulent-transaction-detector
python -m venv .venv
```

Virtual muhitni yoqing:

```bash
# Linux / macOS
source .venv/bin/activate
```

```cmd
:: Windows
.venv\Scripts\activate
```

Kutubxonalarni o'rnating:

```bash
pip install -r requirements.txt
```

GUI uchun tkinter kerak. Windows va macOS'dagi python.org o'rnatuvchisida u bor. Linux'da va Homebrew Python'da alohida o'rnatiladi:

```bash
sudo apt-get install python3-tk   # Ubuntu / Debian
brew install python-tk            # macOS (Homebrew Python)
```

So'ng `creditcard.csv` ni Kaggle'dan yuklab, `data/` papkasiga qo'ying ([data/README.md](data/README.md)).

## Ishga tushirish

**GUI:**

```bash
python fraud_detection.py
```

`data/creditcard.csv` bo'lsa, u avtomatik tanlanadi. Bo'lmasa, "creditcard.csv Tanlash" tugmasi bilan ko'rsating.

1. Modellarni va test ulushini tanlang, SMOTE'ni yoqing yoki o'chiring.
2. "TAHLILNI BOSHLASH" ni bosing. Log har bir qadamni tushuntirib boradi.
3. Tugagach "GALEREYANI OCHISH" da 10 ta grafikni tafsiri bilan ko'ring.
4. "REAL TEST" da test to'plamidan normal yoki fraud tranzaksiya oling va 5 model ovozini ko'ring.

**Oynasiz rejim:**

```bash
python fraud_detection.py --headless
python fraud_detection.py --headless --csv path/to/creditcard.csv --out natijalar/
python fraud_detection.py --headless --models XGBoost LightGBM --no-smote --test-size 0.3
```

Natijalar standart holatda `results/` papkasiga yoziladi (`--out` yoki `FRAUD_OUTPUT_DIR` bilan o'zgartiriladi):

| Fayl | Mazmuni |
|---|---|
| `01_dataset_overview.png` | Klass taqsimoti, vaqt va summa grafiklari |
| `02_missing_and_distribution.png` | Bo'sh qiymatlar, V1–V6 taqsimoti |
| `03_correlation_heatmap.png` | V1–V14, Amount, Time, Class korrelyatsiyasi |
| `04_smote_comparison.png` | SMOTE oldin va keyin, PCA 2D |
| `05_all_models_comparison.png` | 5 model metrikalari |
| `06_roc_curves.png` | ROC va Precision-Recall egri chiziqlari |
| `07_confusion_matrices.png` | Har bir model confusion matrix |
| `08_feature_importance.png` | RF, XGBoost, LightGBM uchun top-20 belgi |
| `09_winner_model_deep.png` | G'olib model: threshold tahlili, radar, jadval |
| `10_final_summary.png` | Yakuniy xulosa |
| `natijalar_xulosa.txt` | Barcha metrikalar matn ko'rinishida |
| `metrics.json` | Metrikalar JSON'da (faqat `--headless`) |

Bu kompyuterda `--headless` to'liq tahlil taxminan 80 soniya oldi. Vaqt protsessorga bog'liq. GUI esa logni o'qish oson bo'lishi uchun qadamlar orasida ataylab to'xtab turadi, shuning uchun u sekinroq.

## Qanday ishlaydi

1. **O'qish:** CSV yuklanadi va kerakli 31 ta ustun borligi tekshiriladi.
2. **EDA:** bo'sh qiymatlar, duplikatlar, klass taqsimoti va summa statistikasi.
3. **Bo'lish va miqyoslash:** stratified train/test bo'linadi. `Time` va `Amount` uchun `StandardScaler` faqat train qismiga o'rgatiladi.
4. **SMOTE:** faqat train qismiga qo'llanadi (227,845 → 454,902 qator). Test to'plami haqiqiy taqsimotda qoladi.
5. **Modellar:** SMOTE'dan keyin klasslar teng, shuning uchun qo'shimcha og'irlik berilmaydi. SMOTE o'chirilsa, `class_weight="balanced"` va `scale_pos_weight` ishlatiladi.
6. **Baholash:** ROC-AUC, PR-AUC, F1, Precision, Recall, Accuracy va confusion matrix.
7. **Grafiklar va xulosa:** 10 ta PNG va matnli hisobot.

## Loyiha tuzilmasi

```
Fraudulent-transaction-detector/
├── fraud_detection.py        # ishga tushirish: GUI yoki --headless
├── fraud_detector/
│   ├── config.py             # ranglar, model nomlari, papkalar
│   ├── core.py               # o'qish, bo'lish, SMOTE, modellar, metrikalar
│   ├── plots.py              # 10 ta grafik va matnli xulosa
│   ├── cli.py                # oynasiz tahlil
│   └── gui/
│       ├── app.py            # asosiy oyna
│       ├── gallery.py        # grafiklar galereyasi
│       └── real_test.py      # tranzaksiyani tekshirish oynasi
├── tests/test_pipeline.py    # tezkor testlar (sun'iy ma'lumotda)
├── data/README.md            # creditcard.csv shu yerga qo'yiladi
├── docs/images/              # README rasmlari
├── assets/                   # banner va uni yaratuvchi skript
├── requirements.txt
└── LICENSE
```

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), ULB Machine Learning Group, Kaggle.

| Xususiyat | Qiymat |
|---|---|
| Tranzaksiyalar | 284,807 (2 kun, `Time` 0–172,792 soniya) |
| Fraud | 492 ta (0.173%) |
| Ustunlar | `Time`, `V1`–`V28` (PCA), `Amount`, `Class` |
| Bo'sh qiymatlar | 0 |
| To'liq takrorlangan qatorlar | 1,081 |
| O'rtacha summa | normal $88.29, fraud $122.21 |
| Mediana summa | normal $22.00, fraud $9.25 |

Bu qiymatlar faylning o'zidan hisoblangan. Fayl 150 MB bo'lgani uchun repoga qo'shilmagan.

## Testlar

```bash
python -m unittest discover -s tests -v
```

Testlar sun'iy ma'lumotda bir necha soniyada ishlaydi, haqiqiy dataset kerak emas. Ular scaler faqat train'ga o'rgatilishini, SMOTE'dan keyin ikki marta og'irlik berilmasligini, noto'g'ri CSV rad etilishini va to'liq tahlil 10 ta grafik yaratishini tekshiradi.

## O'zgarishlar

**v2.0 (2026-12-18)**

- `StandardScaler` endi faqat train qismiga o'rgatiladi. Avval butun datasetga o'rgatilardi va test ma'lumoti o'rgatishga sizardi.
- SMOTE'dan keyin fraud klassi ikkinchi marta kuchaytirilmaydi. Avval XGBoost'ga `scale_pos_weight≈577` berilardi va u ko'p noto'g'ri signal berardi. Shu sozlamada o'lchanganda XGBoost'ning Precision'i 0.2464 → 0.6176, F1'i 0.3848 → 0.7179 bo'ldi, ROC-AUC esa 0.9800 → 0.9774.
- GUI endi fon oqimidan yangilanmaydi (Tkinter thread-safe emas). Bu tasodifiy qotish va xatolarning oldini oladi.
- Qayta tahlilda eski modellar va eski grafiklar tozalanadi.
- "Real Test" namunalari test to'plamidan olinadi, modellar ularni o'rgatishda ko'rmagan.
- Xulosada SMOTE holati to'g'ri yoziladi, Precision 0 bo'lganda xato bermaydi.
- Eskirgan parametrlar yangilandi (`use_label_encoder`, `boxplot(labels=)`, LogisticRegression `C`).
- Bitta 2,400 qatorli fayl `fraud_detector/` paketiga bo'lindi, `--headless` rejimi, testlar, `requirements.txt`, `.gitignore` va litsenziya qo'shildi.
- Natijalar `Desktop/Test/` o'rniga loyihadagi `results/` papkasiga yoziladi.

## Litsenziya

[MIT](LICENSE) © 2026 Axmatov Boburjon
