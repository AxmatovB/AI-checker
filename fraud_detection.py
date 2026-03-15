"""
╔══════════════════════════════════════════════════════════════════╗
║   KREDIT KARTA FIRIBGARLIGI ANIQLASH — PROFESSIONAL TIZIM      ║
║   5 ta Model  |  Galereya  |  Batafsil Tahlil  |  Variant 4   ║
╚══════════════════════════════════════════════════════════════════╝

MODELLAR:
  1. Logistic Regression  — klassik baseline
  2. Decision Tree        — tushunarli daraxt modeli
  3. Random Forest        — ko'p daraxt ensemble
  4. XGBoost             — gradient boosting, juda kuchli
  5. LightGBM            — eng tez va aniq ensemble

ISHLATISH:
  python3 fraud_detection_v2.py
  → Fayl tanlang → Tahlilni boshlang → Galereya tugmasini bosing
"""

# ══════════════════════════════════════════════════════
#  KUTUBXONALAR
# ══════════════════════════════════════════════════════
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading, os, sys, time
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, f1_score, precision_score,
    recall_score, accuracy_score
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from PIL import Image, ImageTk   # rasm ko'rsatish uchun

# ══════════════════════════════════════════════════════
#  RANGLAR
# ══════════════════════════════════════════════════════
BG_DARK      = "#0d1117"
BG_CARD      = "#161b22"
BG_BORDER    = "#30363d"
ACCENT_BLUE  = "#58a6ff"
ACCENT_GREEN = "#3fb950"
ACCENT_RED   = "#f85149"
ACCENT_YELL  = "#d29922"
ACCENT_PURP  = "#bc8cff"
TEXT_MAIN    = "#e6edf3"
TEXT_MUTED   = "#8b949e"
TEXT_WHITE   = "#ffffff"

MODEL_COLORS = {
    "Logistic Regression": "#58a6ff",
    "Decision Tree":       "#f0883e",
    "Random Forest":       "#3fb950",
    "XGBoost":             "#f85149",
    "LightGBM":            "#bc8cff",
}

plt.rcParams.update({
    'figure.facecolor': '#161b22',
    'axes.facecolor':   '#0d1117',
    'axes.edgecolor':   '#30363d',
    'axes.labelcolor':  '#e6edf3',
    'text.color':       '#e6edf3',
    'xtick.color':      '#8b949e',
    'ytick.color':      '#8b949e',
    'grid.color':       '#21262d',
    'grid.alpha':       0.5,
    'legend.facecolor': '#161b22',
    'legend.edgecolor': '#30363d',
})

# ══════════════════════════════════════════════════════
#  NATIJALAR PAPKASI
# ══════════════════════════════════════════════════════
def get_output_dir():
    desktop = Path.home() / "Desktop"
    if not desktop.exists():
        desktop = Path.home()
    out = desktop / "Test"
    out.mkdir(parents=True, exist_ok=True)
    return out

OUTPUT_DIR = get_output_dir()

# ══════════════════════════════════════════════════════
#  GALEREYA OYNASI
# ══════════════════════════════════════════════════════
class GalleryWindow:
    """
    Saqlangan PNG rasmlarni ko'rsatuvchi galereya.
    ← → tugmalar bilan rasmlar orasida o'tiladi.
    Har bir rasmning batafsil tarifi ko'rsatiladi.
    """

    # Har bir fayl uchun sarlavha va tavsif
    DESCRIPTIONS = {
        "01_dataset_overview.png": {
            "title": "1 — Dataset Umumiy Ko'rinishi",
            "desc": (
                "Bu 4 ta grafik datasetning asosiy xususiyatlarini ko'rsatadi.\n\n"
                "◉  DONUT GRAFIK (yuqori chap)\n"
                "   Klass taqsimotini ko'rsatadi. Ko'k qism — normal tranzaksiyalar,\n"
                "   qizil qism — firibgarlik (fraud). Ko'rib turganingizdek, fraud\n"
                "   juda kichik ulushni tashkil qiladi (~0.17%). Bu 'imbalanced\n"
                "   dataset' degan muammoni keltirib chiqaradi.\n\n"
                "◉  SCATTER PLOT (yuqori o'ng)\n"
                "   Har bir nuqta = bitta tranzaksiya. X o'qi — vaqt (soniyada),\n"
                "   Y o'qi — to'lov miqdori ($). Qizil nuqtalar — fraud tranzaksiyalar.\n"
                "   Ko'rinib turibdiki, fraud ko'proq kichik miqdorlarda uchraydi.\n\n"
                "◉  HISTOGRAM (pastki chap)\n"
                "   Normal va fraud tranzaksiyalarning to'lov miqdori taqsimoti.\n"
                "   Fraud tranzaksiyalar odatda $0–$500 oralig'ida ko'p.\n\n"
                "◉  BOXPLOT (pastki o'ng)\n"
                "   O'rtacha, min, max va outlier qiymatlarni ko'rsatadi.\n"
                "   Fraud da Amount median pastroq, lekin outlierlar ko'p."
            )
        },
        "02_missing_and_distribution.png": {
            "title": "2 — Missing Values va Taqsimot",
            "desc": (
                "Bu grafik ma'lumot sifatini va o'zgaruvchilar taqsimotini ko'rsatadi.\n\n"
                "◉  MISSING VALUES (chap)\n"
                "   Har bir ustundagi bo'sh qiymatlar soni. Agar to'liq yashil bo'lsa —\n"
                "   hech qanday bo'sh qiymat yo'q, preprocessing osonroq bo'ladi.\n\n"
                "◉  V1–V6 TAQSIMOTI (o'ng panellar)\n"
                "   Asosiy PCA o'zgaruvchilarining normal taqsimoti.\n"
                "   Ko'k — normal tranzaksiyalar, qizil — fraud tranzaksiyalar.\n"
                "   Agar ikki rang bir-biridan farq qilsa — bu belgi fraud aniqlashda\n"
                "   foydali ekanligini anglatadi.\n\n"
                "Bundan nimani bilamiz:\n"
                "   → Bo'sh qiymatlar yo'qligi — yaxshi sifatli dataset\n"
                "   → V1, V2, V3 da fraud va normal juda farqlanadi — muhim belgilar\n"
                "   → Bu belgilar modelga fraudni aniqlashda ko'p yordam beradi"
            )
        },
        "03_correlation_heatmap.png": {
            "title": "3 — Korrelyatsiya Xaritasi (Heatmap)",
            "desc": (
                "Bu grafik barcha o'zgaruvchilar orasidagi bog'liqlikni ko'rsatadi.\n\n"
                "◉  HEATMAP NIMA?\n"
                "   Har bir katakcha ikkita ustun orasidagi korrelyatsiyani ko'rsatadi.\n"
                "   +1.0 (to'q ko'k) = to'liq musbat bog'liqlik\n"
                "    0.0 (oq/och)    = bog'liqlik yo'q\n"
                "   -1.0 (to'q qizil) = to'liq manfiy bog'liqlik\n\n"
                "◉  CLASS USTUNI (oxirgi qator/ustun)\n"
                "   Bu ustun fraud bilan eng ko'p bog'liq belgilarni ko'rsatadi.\n"
                "   Rangı qoʻngʻiroq bo'lgan belgilar — fraud aniqlashda eng muhim.\n\n"
                "◉  PCA O'ZGARUVCHILARI\n"
                "   V1-V28 bir-biri bilan korrelyatsiyasi juda past — bu yaxshi!\n"
                "   PCA maqsadi ham shunday qilish — har bir belgi mustaqil ma'lumot beradi.\n\n"
                "Bundan nimani bilamiz:\n"
                "   → Kuchli korrelyatsiyali belgilarni olib tashlash mumkin edi,\n"
                "     lekin bu datasetda unday belgilar kam\n"
                "   → Barcha PCA belgilari mustaqil — modelga to'liq beramiz"
            )
        },
        "04_smote_comparison.png": {
            "title": "4 — SMOTE Oldin va Keyin",
            "desc": (
                "Bu grafik SMOTE algoritmining ta'sirini ko'rsatadi.\n\n"
                "◉  MUAMMO NIMA EDI?\n"
                "   Normal: ~227,000 ta  ████████████████████████████████\n"
                "   Fraud:     ~394 ta  █  (juda kam!)\n"
                "   Model ko'proq normal ko'rgani uchun fraudni 'shovqin' deb o'tkazib\n"
                "   yuboradi. Accuracy 99.8% bo'lsa ham, fraud topilmaydi!\n\n"
                "◉  SMOTE NIMA QILDI?\n"
                "   Mavjud fraud namunalar orasida yangi 'sun'iy' fraud namunalar\n"
                "   matematik interpolatsiya bilan yaratdi. Natijada:\n"
                "   Normal: ~227,000 ta  ████████████████████████████████\n"
                "   Fraud:  ~227,000 ta  ████████████████████████████████\n\n"
                "◉  2D VIZUALIZATSIYA\n"
                "   PCA yordamida ko'p o'lchovli ma'lumot 2 o'lchovga tushirildi.\n"
                "   Ko'k nuqtalar — haqiqiy fraud, yashil nuqtalar — SMOTE yaratgan fraud.\n"
                "   Ko'rinib turibdiki, yangi namunalar haqiqiylari yonida joylashadi.\n\n"
                "Bundan nimani bilamiz:\n"
                "   → SMOTE dan keyin model fraud larni yaxshiroq o'rganadi\n"
                "   → Sun'iy namunalar realistic — ular haqiqiy fraud yonida"
            )
        },
        "05_all_models_comparison.png": {
            "title": "5 — Barcha Modellar Taqqoslamasi",
            "desc": (
                "Bu grafik 5 ta modelning barcha metrikalar bo'yicha taqqoslamasini ko'rsatadi.\n\n"
                "◉  ROC-AUC (eng muhim metrika)\n"
                "   1.0 = mukammal model, 0.5 = tasodifiy taxmin\n"
                "   Fraud detection uchun eng ishonchli metrika.\n"
                "   Imbalanced dataset da Accuracy aldatishi mumkin, ROC-AUC aldamaydi.\n\n"
                "◉  F1-SCORE\n"
                "   Precision va Recall ning uyg'un o'rtachasi.\n"
                "   Fraud topish va noto'g'ri signal bermaslik balansini ko'rsatadi.\n\n"
                "◉  PRECISION\n"
                "   'Model FRAUD dedi — haqiqatan fraudmi?'\n"
                "   Yuqori Precision = kam soxta signal (kam noto'g'ri ogohlantirish).\n\n"
                "◉  RECALL\n"
                "   'Barcha haqiqiy fraudlardan nechtasini topdi?'\n"
                "   Yuqori Recall = kam fraud o'tkazib yuborildi.\n\n"
                "◉  ACCURACY\n"
                "   Umumiy to'g'rilik. Imbalanced datasetda aldamchi bo'lishi mumkin.\n\n"
                "G'OLIB MODEL — eng uzun chiziqli model, hammasi bo'yicha ustunlik qiladi."
            )
        },
        "06_roc_curves.png": {
            "title": "6 — ROC Egri Chiziqlari",
            "desc": (
                "ROC (Receiver Operating Characteristic) — modelning sifatini ko'rsatuvchi eng\n"
                "muhim grafik. Fraud detection da bu asosiy o'lchov.\n\n"
                "◉  GRAFIK NIMA DEGANI?\n"
                "   X o'qi = FPR (False Positive Rate) — normal tranzaksiyalarni fraud\n"
                "              deb belgilash xatosi. Pastroq = yaxshiroq.\n"
                "   Y o'qi = TPR (True Positive Rate = Recall) — haqiqiy fraudlarni\n"
                "              topish darajasi. Yuqoriroq = yaxshiroq.\n\n"
                "◉  IDEAL MODEL\n"
                "   Yuqori chap burchakka yaqin egri chiziq = mukammal model.\n"
                "   Ko'k diagonal chiziq = tasodifiy taxmin (AUC = 0.5).\n\n"
                "◉  AUC (Area Under Curve)\n"
                "   Egri chiziq ostidagi maydon. Qancha katta = shuncha yaxshi.\n"
                "   0.95+ = a'lo, 0.90+ = yaxshi, 0.80+ = qoniqarli.\n\n"
                "◉  PRECISION-RECALL (o'ng grafik)\n"
                "   Imbalanced dataset uchun ROC dan ham muhimroq bo'lishi mumkin.\n"
                "   Yuqori chap burchakka yaqin = yaxshiroq.\n\n"
                "Bundan nimani bilamiz:\n"
                "   → Qaysi model eng katta AUC ga ega — o'sha g'olib\n"
                "   → Barcha modellar 0.5 dan ancha yuqori — SMOTE ishladi!"
            )
        },
        "07_confusion_matrices.png": {
            "title": "7 — Confusion Matrix (Chalkashlik Jadvali)",
            "desc": (
                "Har bir model uchun confusion matrix — bashoratlarni haqiqat bilan taqqoslaydi.\n\n"
                "◉  4 TA KATAK NIMANI ANGLATADI?\n\n"
                "   ┌─────────────────┬─────────────────┐\n"
                "   │  TN (To'g'ri    │  FP (Xato       │\n"
                "   │  Normal)        │  Signal)        │\n"
                "   │  Normal → Normal│  Normal → Fraud │\n"
                "   │  ✅ Yaxshi      │  ⚠️ Noqulaylik  │\n"
                "   ├─────────────────┼─────────────────┤\n"
                "   │  FN (O'tkazib   │  TP (To'g'ri    │\n"
                "   │  Yuborilgan!)   │  Fraud Topildi) │\n"
                "   │  Fraud → Normal │  Fraud → Fraud  │\n"
                "   │  ❌ Xavfli!     │  ✅ Maqsad!     │\n"
                "   └─────────────────┴─────────────────┘\n\n"
                "◉  ENG MUHIM KATAK — TP (pastki o'ng)\n"
                "   Bu qancha fraud topilganini ko'rsatadi. Qancha katta = shuncha yaxshi.\n\n"
                "◉  ENG XAVFLI KATAK — FN (pastki chap)\n"
                "   O'tkazib yuborilgan fraudlar. Bank uchun eng katta zarar.\n"
                "   Bu raqam imkon qadar kichik bo'lishi kerak.\n\n"
                "Bundan nimani bilamiz:\n"
                "   → Har bir model nechta fraudni topdi va nechta o'tkazdi\n"
                "   → FN kam bo'lgan model banklar uchun afzalroq"
            )
        },
        "08_feature_importance.png": {
            "title": "8 — Belgilarning Ahamiyatliligi",
            "desc": (
                "Bu grafik qaysi belgilar (ustunlar) fraud aniqlashda eng ko'p yordam\n"
                "berganini ko'rsatadi.\n\n"
                "◉  FEATURE IMPORTANCE NIMA?\n"
                "   Random Forest va XGBoost modellarida har bir belgi modelning\n"
                "   qarorini qanchalik ta'sir qilganini hisoblash mumkin.\n"
                "   Uzunroq chiziq = muhimroq belgi.\n\n"
                "◉  V1, V2, V3... NIMA?\n"
                "   Bu belgilar PCA (Principal Component Analysis) bilan yaratilgan.\n"
                "   Asl ma'lumot (karta raqami, manzil, vaqt) maxfiylik sababli\n"
                "   o'zgartirilgan. Shuning uchun V1...V28 deb nomlangan.\n\n"
                "◉  AMOUNT VA TIME\n"
                "   Bu ikki belgi o'zgartirilmagan asl qiymatlar.\n"
                "   Amount (to'lov miqdori) ko'pincha muhim belgi bo'ladi.\n\n"
                "◉  TOP 5 BELGI (qizil)\n"
                "   Eng muhim 5 ta belgi alohida rangda ko'rsatilgan.\n"
                "   Ular modeldagi 'asosiy guvohlar' — fraud yoki normal qarorini\n"
                "   asosan shu belgilar belgilaydi.\n\n"
                "Bundan nimani bilamiz:\n"
                "   → Muhim bo'lmagan belgilarni olib tashlash mumkin (feature selection)\n"
                "   → Top belgilar orqali fraud naqshini tushunish mumkin"
            )
        },
        "09_winner_model_deep.png": {
            "title": "9 — G'OLIB MODEL Chuqur Tahlili",
            "desc": (
                "Bu grafik eng yaxshi natija ko'rsatgan modelning chuqur tahlilini o'z ichiga oladi.\n\n"
                "◉  EHTIMOLLIK TAQSIMOTI (yuqori chap)\n"
                "   Model har bir tranzaksiya uchun 0 dan 1 gacha fraud ehtimolligini beradi.\n"
                "   Ko'k = normal tranzaksiyalar (0 ga yaqin ehtimollik)\n"
                "   Qizil = fraud tranzaksiyalar (1 ga yaqin ehtimollik)\n"
                "   Ikki rang qanchalik ajralgan = model shuncha yaxshi.\n\n"
                "◉  THRESHOLD TAHLILI (yuqori o'ng)\n"
                "   'Qaysi ehtimollikdan yuqori bo'lsa fraud deylik?' savoli.\n"
                "   0.5 = standart, lekin optimalini grafik ko'rsatadi.\n"
                "   Threshold past = ko'proq fraud topiladi, lekin ko'proq xato signal.\n"
                "   Threshold yuqori = kamroq xato signal, lekin fraud o'tkazib yuboriladi.\n\n"
                "◉  CONFUSION MATRIX FOIZI BILAN (pastki chap)\n"
                "   Oddiy raqamlar o'rniga foizda ko'rsatilgan.\n"
                "   99%+ TN va 80%+ TP = yaxshi model.\n\n"
                "◉  METRIKALAR RADAR GRAFIGI (pastki o'ng)\n"
                "   5 ta metrika bir vaqtda ko'rsatiladi. Shaklning kengligi\n"
                "   modelning qanchalik universal ekanini ko'rsatadi.\n\n"
                "Bundan nimani bilamiz:\n"
                "   → Model fraud va normalni qanchalik ishonchli ajrata olishi\n"
                "   → Optimal threshold qayerda ekanligi\n"
                "   → Modelni real ishlatishda qanday sozlash kerakligi"
            )
        },
        "10_final_summary.png": {
            "title": "10 — YAKUNIY XULOSA",
            "desc": (
                "Bu grafik butun tahlilning xulosasini bitta jadvalda ko'rsatadi.\n\n"
                "◉  MODEL REYTING JADVALI\n"
                "   Barcha 5 ta model ROC-AUC bo'yicha tartiblangan.\n"
                "   Birinchi o'rindagi model — eng samarali detektor.\n\n"
                "◉  TAQQOSLAMA DIAGRAMMASI\n"
                "   Har bir model uchun barcha metrikalar rangli chiziqlar bilan.\n"
                "   G'olib model barcha metrikalar bo'yicha tepada turadi.\n\n"
                "◉  FRAUD ANIQLASH SAMARADORLIGI\n"
                "   'Agar bu tizim bankda ishlasa nechta fraudni ushlaydi?'\n"
                "   100 ta frauddan nechtasi to'xtatiladi — amaliy ko'rsatkich.\n\n"
                "◉  XULOSA MATNI\n"
                "   Tahlil natijalari oddiy til bilan yozilgan:\n"
                "   - Qaysi model qo'llanildi\n"
                "   - Nima uchun bu model yaxshiroq\n"
                "   - Amaliy tavsiyalar\n\n"
                "Bundan nimani bilamiz:\n"
                "   → Tahlilning to'liq xulosasi bir grafik ichida\n"
                "   → Ustozga taqdimot uchun tayyor material\n"
                "   → Qaysi model real bankda ishlatilsa optimalligi"
            )
        },
    }

    def __init__(self, parent):
        self.parent = parent
        self.images = []       # PIL Image obyektlari
        self.filenames = []    # fayl nomlari
        self.tk_images = []    # Tkinter PhotoImage
        self.current = 0       # hozirgi rasm indeksi

        self.win = tk.Toplevel(parent)
        self.win.title("📊 Natijalar Galereyasi")
        self.win.configure(bg=BG_DARK)
        self.win.geometry("1200x820")
        self.win.resizable(True, True)

        self._load_images()
        if not self.images:
            tk.Label(self.win, text="Hali rasmlar yo'q.\nAvval tahlilni boshlang.",
                     font=("Helvetica", 14), bg=BG_DARK, fg=TEXT_MUTED).pack(expand=True)
            return

        self._build_ui()
        self._show(0)

    def _load_images(self):
        """OUTPUT_DIR dan PNG rasmlarni yuklaydi"""
        order = [f"{i:02d}_" for i in range(1, 20)]
        all_pngs = sorted(OUTPUT_DIR.glob("*.png"),
                          key=lambda p: p.name)
        for path in all_pngs:
            try:
                img = Image.open(path)
                self.images.append(img)
                self.filenames.append(path.name)
            except Exception:
                pass

    def _build_ui(self):
        # ── SARLAVHA ───────────────────────────
        top = tk.Frame(self.win, bg="#1c2128", height=55)
        top.pack(fill="x")
        top.pack_propagate(False)

        self.title_var = tk.StringVar()
        tk.Label(top, textvariable=self.title_var,
                 font=("Helvetica", 13, "bold"),
                 bg="#1c2128", fg=TEXT_WHITE).pack(side="left", padx=18, pady=12)

        self.counter_var = tk.StringVar()
        tk.Label(top, textvariable=self.counter_var,
                 font=("Helvetica", 10),
                 bg="#1c2128", fg=TEXT_MUTED).pack(side="right", padx=18)

        # ── ASOSIY KONTENT ─────────────────────
        mid = tk.Frame(self.win, bg=BG_DARK)
        mid.pack(fill="both", expand=True, padx=12, pady=8)

        # Rasm paneli (chap)
        img_frame = tk.Frame(mid, bg=BG_CARD,
                             highlightbackground=BG_BORDER,
                             highlightthickness=1)
        img_frame.pack(side="left", fill="both", expand=True)

        self.img_label = tk.Label(img_frame, bg=BG_CARD, cursor="hand2")
        self.img_label.pack(fill="both", expand=True, padx=4, pady=4)
        self.img_label.bind("<Button-1>", lambda e: self._open_fullscreen())

        hint = tk.Label(img_frame, text="🔍 Kattalashtirish uchun bosing",
                        font=("Helvetica", 8), bg=BG_CARD, fg=TEXT_MUTED)
        hint.pack(pady=(0, 4))

        # Tavsif paneli (o'ng)
        desc_frame = tk.Frame(mid, bg=BG_CARD, width=360,
                              highlightbackground=BG_BORDER,
                              highlightthickness=1)
        desc_frame.pack(side="right", fill="y", padx=(10, 0))
        desc_frame.pack_propagate(False)

        tk.Label(desc_frame, text="📖  TAFSIR",
                 font=("Helvetica", 10, "bold"),
                 bg=BG_CARD, fg=ACCENT_BLUE).pack(anchor="w", padx=14, pady=(12, 6))

        txt_container = tk.Frame(desc_frame, bg=BG_CARD)
        txt_container.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        self.desc_text = tk.Text(
            txt_container,
            font=("Courier", 9),
            bg=BG_DARK, fg=TEXT_MAIN,
            wrap="word", relief="flat",
            state="disabled", padx=8, pady=8
        )
        sb = tk.Scrollbar(txt_container, command=self.desc_text.yview,
                          bg=BG_CARD, troughcolor=BG_DARK)
        self.desc_text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.desc_text.pack(fill="both", expand=True)

        self.desc_text.tag_config("header", foreground=ACCENT_BLUE,
                                  font=("Courier", 9, "bold"))
        self.desc_text.tag_config("body",   foreground=TEXT_MAIN)
        self.desc_text.tag_config("green",  foreground=ACCENT_GREEN)
        self.desc_text.tag_config("yellow", foreground=ACCENT_YELL)

        # ── NAVIGATSIYA ────────────────────────
        nav = tk.Frame(self.win, bg="#1c2128", height=60)
        nav.pack(fill="x", side="bottom")
        nav.pack_propagate(False)

        btn_cfg = dict(font=("Helvetica", 12, "bold"),
                       relief="flat", cursor="hand2", pady=6, padx=20)

        self.prev_btn = tk.Button(nav, text="◀  OLDINGI",
                                  bg=BG_BORDER, fg=TEXT_MAIN,
                                  activebackground=ACCENT_BLUE,
                                  command=self._prev, **btn_cfg)
        self.prev_btn.pack(side="left", padx=20, pady=10)

        # thumbnail strip
        thumb_frame = tk.Frame(nav, bg="#1c2128")
        thumb_frame.pack(side="left", expand=True, fill="x")
        self.thumb_btns = []
        for i in range(len(self.images)):
            b = tk.Button(thumb_frame, text=str(i+1),
                          font=("Helvetica", 8),
                          width=3, relief="flat",
                          bg=BG_BORDER, fg=TEXT_MUTED,
                          cursor="hand2",
                          command=lambda idx=i: self._show(idx))
            b.pack(side="left", padx=2, pady=12)
            self.thumb_btns.append(b)

        self.next_btn = tk.Button(nav, text="KEYINGI  ▶",
                                  bg=ACCENT_BLUE, fg=TEXT_WHITE,
                                  activebackground="#79b8ff",
                                  command=self._next, **btn_cfg)
        self.next_btn.pack(side="right", padx=20, pady=10)

    def _show(self, idx):
        """Berilgan indeksdagi rasmni ko'rsatadi"""
        if not self.images:
            return
        idx = max(0, min(idx, len(self.images)-1))
        self.current = idx

        # Rasm o'lchami
        img = self.images[idx]
        w = self.img_label.winfo_width() or 780
        h = self.img_label.winfo_height() or 550
        if w < 50: w = 780
        if h < 50: h = 550
        ratio = min(w/img.width, h/img.height)
        nw, nh = int(img.width*ratio), int(img.height*ratio)
        resized = img.resize((max(nw,1), max(nh,1)), Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(resized)
        self.tk_images = [tk_img]
        self.img_label.configure(image=tk_img)

        # Sarlavha
        fname = self.filenames[idx]
        info = self.DESCRIPTIONS.get(fname, {})
        title = info.get("title", fname)
        self.title_var.set(f"📊  {title}")
        self.counter_var.set(f"{idx+1} / {len(self.images)}")

        # Tavsif
        desc = info.get("desc", "Bu rasm haqida tavsif mavjud emas.")
        self.desc_text.configure(state="normal")
        self.desc_text.delete("1.0", "end")
        for line in desc.split("\n"):
            if line.strip().startswith("◉"):
                self.desc_text.insert("end", line + "\n", "header")
            elif "✅" in line or "yaxshi" in line.lower():
                self.desc_text.insert("end", line + "\n", "green")
            elif "⚠️" in line or "❌" in line or "xavfli" in line.lower():
                self.desc_text.insert("end", line + "\n", "yellow")
            else:
                self.desc_text.insert("end", line + "\n", "body")
        self.desc_text.configure(state="disabled")
        self.desc_text.see("1.0")

        # Thumbnail tugmalar rangini yangilash
        for i, b in enumerate(self.thumb_btns):
            if i == idx:
                b.configure(bg=ACCENT_BLUE, fg=TEXT_WHITE)
            else:
                b.configure(bg=BG_BORDER, fg=TEXT_MUTED)

        # Navigatsiya tugmalari
        self.prev_btn.configure(state="normal" if idx > 0 else "disabled")
        self.next_btn.configure(state="normal" if idx < len(self.images)-1 else "disabled")

        self.win.update_idletasks()

    def _prev(self):
        self._show(self.current - 1)

    def _next(self):
        self._show(self.current + 1)

    def _open_fullscreen(self):
        """Rasmni to'liq ekranda ochadi"""
        if not self.images:
            return
        fs = tk.Toplevel(self.win)
        fs.title("To'liq ko'rinish")
        fs.configure(bg="black")
        fs.geometry("1400x900")

        img = self.images[self.current]
        ratio = min(1380/img.width, 860/img.height)
        nw, nh = int(img.width*ratio), int(img.height*ratio)
        resized = img.resize((nw, nh), Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(resized)

        lbl = tk.Label(fs, image=tk_img, bg="black")
        lbl.image = tk_img
        lbl.pack(expand=True)

        tk.Button(fs, text="✕  Yopish", font=("Helvetica", 10),
                  bg=ACCENT_RED, fg=TEXT_WHITE, relief="flat",
                  command=fs.destroy, cursor="hand2",
                  pady=6, padx=20).pack(pady=8)


# ══════════════════════════════════════════════════════
#  ASOSIY DASTUR
# ══════════════════════════════════════════════════════
class FraudDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Fraud Detection Pro — 5 Model | Variant 4")
        self.root.geometry("1150x780")
        self.root.configure(bg=BG_DARK)
        self.root.resizable(True, True)

        self.csv_path       = None
        self.df             = None
        self.is_running     = False
        self.all_metrics    = {}
        self.trained_models = {}   # saqlangan modellar
        self.scaler_time    = None
        self.scaler_amount  = None
        self.winner_name    = None
        self.feature_cols   = None

        self._build_ui()

    # ─────────────────────── UI ──────────────────────
    def _build_ui(self):
        # Sarlavha
        hdr = tk.Frame(self.root, bg="#1c2128", height=65)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(hdr, text="🔍  Kredit Karta Firibgarligi Aniqlash  —  5 Model",
                 font=("Helvetica", 15, "bold"),
                 bg="#1c2128", fg=TEXT_WHITE).pack(side="left", padx=20, pady=15)
        tk.Label(hdr, text="Variant 4  |  Pro Edition",
                 font=("Helvetica", 9),
                 bg="#1c2128", fg=TEXT_MUTED).pack(side="right", padx=20)

        # Asosiy
        main = tk.Frame(self.root, bg=BG_DARK)
        main.pack(fill="both", expand=True, padx=12, pady=8)

        left = tk.Frame(main, bg=BG_DARK, width=300)
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)

        right = tk.Frame(main, bg=BG_DARK)
        right.pack(side="left", fill="both", expand=True)

        self._build_left(left)
        self._build_right(right)

        # Status bar
        sb = tk.Frame(self.root, bg="#1c2128", height=28)
        sb.pack(fill="x", side="bottom")
        sb.pack_propagate(False)
        self.status_var = tk.StringVar(value="⏳  Fayl tanlanmagan")
        tk.Label(sb, textvariable=self.status_var,
                 font=("Helvetica", 9),
                 bg="#1c2128", fg=TEXT_MUTED).pack(side="left", padx=12, pady=4)

    def _card(self, parent, title):
        f = tk.Frame(parent, bg=BG_CARD,
                     highlightbackground=BG_BORDER,
                     highlightthickness=1)
        f.pack(fill="x", pady=(0, 8))
        tk.Label(f, text=title, font=("Helvetica", 9, "bold"),
                 bg=BG_CARD, fg=ACCENT_BLUE).pack(anchor="w", padx=12, pady=(8, 4))
        inner = tk.Frame(f, bg=BG_CARD)
        inner.pack(fill="x", padx=12, pady=(0, 10))
        return inner

    def _build_left(self, parent):
        # Fayl tanlash
        c1 = self._card(parent, "📂  FAYL")
        self.file_label = tk.Label(c1, text="Hech qanday fayl tanlanmagan",
                                   font=("Helvetica", 9),
                                   bg=BG_CARD, fg=TEXT_MUTED,
                                   wraplength=240, justify="left")
        self.file_label.pack(anchor="w", pady=(0, 6))
        tk.Button(c1, text="📁  creditcard.csv Tanlash",
                  font=("Helvetica", 10, "bold"),
                  bg=ACCENT_BLUE, fg=TEXT_WHITE, relief="flat",
                  cursor="hand2", command=self._select_file,
                  pady=7).pack(fill="x")

        # Modellar
        c2 = self._card(parent, "🤖  MODELLAR")
        self.model_vars = {}
        models = [
            ("Logistic Regression", True,  ACCENT_BLUE),
            ("Decision Tree",       True,  "#f0883e"),
            ("Random Forest",       True,  ACCENT_GREEN),
            ("XGBoost",             True,  ACCENT_RED),
            ("LightGBM",            True,  ACCENT_PURP),
        ]
        for name, default, color in models:
            var = tk.BooleanVar(value=default)
            self.model_vars[name] = var
            row = tk.Frame(c2, bg=BG_CARD)
            row.pack(fill="x", pady=1)
            tk.Label(row, text="●", fg=color, bg=BG_CARD,
                     font=("Helvetica", 10)).pack(side="left")
            tk.Checkbutton(row, text=name, variable=var,
                           bg=BG_CARD, fg=TEXT_MAIN,
                           selectcolor=BG_DARK, activebackground=BG_CARD,
                           font=("Helvetica", 9)).pack(side="left")

        # Sozlamalar
        c3 = self._card(parent, "⚙️  SOZLAMALAR")
        tk.Label(c3, text="Test ulushi (%):", font=("Helvetica", 9),
                 bg=BG_CARD, fg=TEXT_MUTED).pack(anchor="w")
        self.test_size_var = tk.IntVar(value=20)
        tk.Scale(c3, from_=10, to=40, orient="horizontal",
                 variable=self.test_size_var,
                 bg=BG_CARD, fg=TEXT_MAIN, troughcolor=BG_DARK,
                 highlightthickness=0, font=("Helvetica", 9)).pack(fill="x")
        self.smote_var = tk.BooleanVar(value=True)
        tk.Checkbutton(c3, text="SMOTE (imbalance hal qilish)",
                       variable=self.smote_var,
                       bg=BG_CARD, fg=TEXT_MAIN,
                       selectcolor=BG_DARK, activebackground=BG_CARD,
                       font=("Helvetica", 9)).pack(anchor="w", pady=(4, 0))

        # Tugmalar
        c4 = self._card(parent, "🚀  BOSHQARISH")
        self.start_btn = tk.Button(c4, text="▶  TAHLILNI BOSHLASH",
                                   font=("Helvetica", 11, "bold"),
                                   bg=ACCENT_GREEN, fg=TEXT_WHITE,
                                   relief="flat", cursor="hand2",
                                   command=self._start, pady=10,
                                   state="disabled")
        self.start_btn.pack(fill="x", pady=(0, 6))

        self.gallery_btn = tk.Button(c4, text="🖼  GALEREYANI OCHISH",
                                     font=("Helvetica", 10, "bold"),
                                     bg=ACCENT_PURP, fg=TEXT_WHITE,
                                     relief="flat", cursor="hand2",
                                     command=self._open_gallery,
                                     pady=8)
        self.gallery_btn.pack(fill="x", pady=(0, 6))

        self.test_btn = tk.Button(c4, text="🧪  REAL TEST — Tranzaksiya Tekshir",
                                  font=("Helvetica", 10, "bold"),
                                  bg=ACCENT_YELL, fg=BG_DARK,
                                  relief="flat", cursor="hand2",
                                  command=self._open_real_test,
                                  pady=9, state="disabled")
        self.test_btn.pack(fill="x", pady=(0, 6))

        tk.Button(c4, text="📂  Papkani Ochish",
                  font=("Helvetica", 9),
                  bg=BG_BORDER, fg=TEXT_MAIN,
                  relief="flat", cursor="hand2",
                  command=self._open_folder,
                  pady=5).pack(fill="x")

        # Papka yo'li
        c5 = self._card(parent, "📁  SAQLASH JOYI")
        tk.Label(c5, text="Desktop/Test/",
                 font=("Helvetica", 9, "bold"),
                 bg=BG_CARD, fg=ACCENT_BLUE).pack(anchor="w")
        tk.Label(c5, text="10 ta grafik + natijalar fayli",
                 font=("Helvetica", 8),
                 bg=BG_CARD, fg=TEXT_MUTED).pack(anchor="w")

    def _build_right(self, parent):
        # Progress
        pf = tk.Frame(parent, bg=BG_CARD,
                      highlightbackground=BG_BORDER,
                      highlightthickness=1)
        pf.pack(fill="x", pady=(0, 8))

        tk.Label(pf, text="📊  JARAYON HOLATI",
                 font=("Helvetica", 10, "bold"),
                 bg=BG_CARD, fg=ACCENT_BLUE).pack(anchor="w", padx=12, pady=(10, 4))

        self.progress_var = tk.DoubleVar(value=0)
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('P.Horizontal.TProgressbar',
                        troughcolor=BG_DARK,
                        background=ACCENT_BLUE, thickness=14)
        ttk.Progressbar(pf, variable=self.progress_var,
                        maximum=100, mode='determinate',
                        style='P.Horizontal.TProgressbar').pack(
                            fill="x", padx=12, pady=(0, 4))

        self.prog_lbl = tk.Label(pf, text="Boshlash uchun fayl tanlang",
                                 font=("Helvetica", 9),
                                 bg=BG_CARD, fg=TEXT_MUTED)
        self.prog_lbl.pack(anchor="w", padx=12, pady=(0, 6))

        # Qadamlar
        steps_f = tk.Frame(pf, bg=BG_CARD)
        steps_f.pack(fill="x", padx=12, pady=(0, 10))
        self.steps_info = [
            ("1", "CSV o'qish"),
            ("2", "EDA tahlil"),
            ("3", "Preprocessing"),
            ("4", "SMOTE"),
            ("5", "LR"),
            ("6", "DT"),
            ("7", "RF"),
            ("8", "XGB"),
            ("9", "LGBM"),
            ("10", "Natijalar"),
        ]
        self.step_widgets = {}
        for num, name in self.steps_info:
            sf = tk.Frame(steps_f, bg=BG_CARD)
            sf.pack(side="left", expand=True, padx=1)
            c = tk.Label(sf, text=num, font=("Helvetica", 8, "bold"),
                         bg=BG_BORDER, fg=TEXT_MUTED, width=2)
            c.pack()
            l = tk.Label(sf, text=name, font=("Helvetica", 7),
                         bg=BG_CARD, fg=TEXT_MUTED,
                         wraplength=55, justify="center")
            l.pack()
            self.step_widgets[num] = (c, l)

        # Log
        lf = tk.Frame(parent, bg=BG_CARD,
                      highlightbackground=BG_BORDER,
                      highlightthickness=1)
        lf.pack(fill="both", expand=True)

        lh = tk.Frame(lf, bg=BG_CARD)
        lh.pack(fill="x", padx=12, pady=(10, 4))
        tk.Label(lh, text="📋  JARAYON LOGI",
                 font=("Helvetica", 10, "bold"),
                 bg=BG_CARD, fg=ACCENT_BLUE).pack(side="left")
        tk.Button(lh, text="🗑 Tozala",
                  font=("Helvetica", 8),
                  bg=BG_BORDER, fg=TEXT_MUTED,
                  relief="flat", cursor="hand2",
                  command=self._clear_log, pady=2).pack(side="right")

        lc = tk.Frame(lf, bg=BG_DARK)
        lc.pack(fill="both", expand=True, padx=12, pady=(0, 10))

        self.log_text = tk.Text(lc, font=("Courier", 9),
                                bg=BG_DARK, fg=TEXT_MAIN,
                                relief="flat", wrap="word",
                                state="disabled",
                                selectbackground=BG_BORDER)
        sc = tk.Scrollbar(lc, command=self.log_text.yview,
                          bg=BG_CARD, troughcolor=BG_DARK)
        self.log_text.configure(yscrollcommand=sc.set)
        sc.pack(side="right", fill="y")
        self.log_text.pack(fill="both", expand=True)

        for tag, fg in [("info",    TEXT_MAIN),
                        ("success", ACCENT_GREEN),
                        ("warning", ACCENT_YELL),
                        ("error",   ACCENT_RED),
                        ("header",  ACCENT_BLUE),
                        ("data",    "#a5d6ff"),
                        ("metric",  "#7ee787")]:
            kw = {"foreground": fg}
            if tag == "header":
                kw["font"] = ("Courier", 9, "bold")
            self.log_text.tag_config(tag, **kw)

    # ─────────────────── YORDAMCHI ───────────────────
    def log(self, msg, tag="info"):
        self.log_text.configure(state="normal")
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert("end", f"[{ts}] ", "info")
        self.log_text.insert("end", msg + "\n", tag)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")
        self.root.update_idletasks()

    def sep(self):
        self.log("─" * 62, "header")

    def _clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def pause(self, s=1.0):
        time.sleep(s)

    def _set_step(self, num, state):
        if num not in self.step_widgets:
            return
        c, l = self.step_widgets[num]
        colors = {"pending": (BG_BORDER, TEXT_MUTED, TEXT_MUTED),
                  "active":  (ACCENT_YELL, BG_DARK, ACCENT_YELL),
                  "done":    (ACCENT_GREEN, TEXT_WHITE, ACCENT_GREEN)}
        bg, fg, lc = colors.get(state, colors["pending"])
        c.config(bg=bg, fg=fg)
        l.config(fg=lc)

    def _set_progress(self, pct, msg=""):
        self.progress_var.set(pct)
        if msg:
            self.prog_lbl.config(text=msg)
        self.root.update_idletasks()

    def _select_file(self):
        path = filedialog.askopenfilename(
            title="creditcard.csv tanlang",
            filetypes=[("CSV", "*.csv"), ("Barchasi", "*.*")])
        if path:
            self.csv_path = path
            fname = os.path.basename(path)
            mb = os.path.getsize(path)/1024/1024
            self.file_label.config(
                text=f"✅ {fname}\n({mb:.1f} MB)", fg=ACCENT_GREEN)
            self.start_btn.config(state="normal")
            self.status_var.set(f"✅  Fayl: {fname}")
            self.log(f"Fayl tanlandi: {fname} ({mb:.1f} MB)", "success")

    def _open_gallery(self):
        GalleryWindow(self.root)

    def _open_folder(self):
        import subprocess
        try:
            if sys.platform == "win32":
                os.startfile(str(OUTPUT_DIR))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(OUTPUT_DIR)])
            else:
                subprocess.Popen(["xdg-open", str(OUTPUT_DIR)])
        except Exception:
            messagebox.showinfo("Papka", str(OUTPUT_DIR))

    def _start(self):
        active = [n for n, v in self.model_vars.items() if v.get()]
        if not active:
            messagebox.showwarning("Xatolik", "Kamida 1 ta model tanlang!")
            return
        self.is_running = True
        self.start_btn.config(state="disabled")
        self.status_var.set("⏳  Tahlil ishlayapti...")
        for num in [w for w in self.step_widgets]:
            self._set_step(num, "pending")
        threading.Thread(target=self._pipeline, daemon=True).start()

    def _finish(self, ok=True):
        self.is_running = False
        self.start_btn.config(state="normal")
        if ok:
            # G'olib modelni saqlash
            if self.all_metrics:
                self.winner_name = max(self.all_metrics,
                                       key=lambda n: self.all_metrics[n]['roc_auc'])
            self.status_var.set("✅  Tahlil tugadi!")
            self._set_progress(100, "✅  Hammasi tayyor! Galereyani oching →")
            # Real Test tugmasini yoqish
            self.test_btn.config(state="normal")
            messagebox.showinfo("Tayyor! 🎉",
                "Tahlil muvaffaqiyatli tugadi!\n\n"
                "🖼  '🖼 GALEREYANI OCHISH' — grafiklarni ko'rish\n"
                "🧪  '🧪 REAL TEST' — tranzaksiya simulatsiyasi!")
        else:
            self.status_var.set("❌  Xatolik")

    # ══════════════════════════════════════════════════
    #  PIPELINE
    # ══════════════════════════════════════════════════
    def _pipeline(self):
        t0 = time.time()
        try:
            # ── QADAM 1: CSV O'QISH ───────────────────
            self._set_step("1", "active")
            self._set_progress(2, "⏳  CSV o'qilmoqda...")
            self.sep()
            self.log("QADAM 1 / 10 ── CSV FAYLNI O'QISH", "header")
            self.sep()
            self.pause(0.7)

            size_mb = os.path.getsize(self.csv_path)/1024/1024
            self.log(f"📂  Fayl: {os.path.basename(self.csv_path)}", "data")
            self.pause(0.4)
            self.log(f"   Hajmi : {size_mb:.1f} MB", "data")
            self.pause(0.4)
            self.log("   → pandas.read_csv() ishga tushirildi...", "warning")
            self.pause(0.5)

            df = pd.read_csv(self.csv_path)
            self.df = df
            self.pause(0.5)

            self.log(f"✅  Fayl yuklandi!", "success")
            self.pause(0.4)
            self.log(f"   Qatorlar (tranzaksiyalar) : {df.shape[0]:,} ta", "data")
            self.pause(0.4)
            self.log(f"   Ustunlar (belgilar)        : {df.shape[1]} ta", "data")
            self.pause(0.4)
            self.log(f"   Xotira                     : {df.memory_usage(deep=True).sum()/1024/1024:.1f} MB", "data")
            self.pause(0.5)
            self.log(f"   Ustunlar: Time, V1...V28, Amount, Class", "data")
            self.pause(0.5)
            self.log(f"\n   Birinchi 3 qator:", "header")
            for i in range(3):
                r = df.iloc[i]
                tag = "warning" if r['Class'] == 1 else "data"
                self.log(f"   [{i}] Time={r['Time']:.0f}s  Amount=${r['Amount']:.2f}"
                         f"  → {'🚨 FRAUD' if r['Class']==1 else '✅ Normal'}", tag)
                self.pause(0.4)

            self._set_step("1", "done")
            self.pause(0.8)

            # ── QADAM 2: EDA ──────────────────────────
            self._set_step("2", "active")
            self._set_progress(10, "⏳  EDA tahlil...")
            self.sep()
            self.log("QADAM 2 / 10 ── MA'LUMOT TAHLILI (EDA)", "header")
            self.sep()
            self.pause(0.7)

            # Missing values
            self.log("🔍  Missing values (bo'sh qiymatlar):", "header")
            self.pause(0.5)
            missing = df.isnull().sum().sum()
            self.pause(0.5)
            if missing == 0:
                self.log(f"   ✅ Hech qanday bo'sh qiymat yo'q! (0 / {df.shape[0]*df.shape[1]:,})", "success")
            else:
                self.log(f"   ⚠️  {missing} ta bo'sh qiymat topildi", "warning")
            self.pause(0.5)

            # Duplikatlar
            dups = df.duplicated().sum()
            self.log(f"\n🔍  Duplikat qatorlar: {dups} ta", "success" if dups==0 else "warning")
            self.pause(0.5)

            # Klass
            cc = df['Class'].value_counts()
            n_normal, n_fraud = cc[0], cc[1]
            pct = n_fraud/len(df)*100
            self.log(f"\n📊  Klass taqsimoti:", "header")
            self.pause(0.4)
            self.log(f"   Normal (0) : {n_normal:,}  ({100-pct:.4f}%)", "data")
            self.pause(0.4)
            self.log(f"   Fraud  (1) : {n_fraud:,}  ({pct:.4f}%)", "warning")
            self.pause(0.4)
            bar = int(40*pct/100)
            self.log(f"   [{'█'*max(1,bar)}{'░'*(40-max(1,bar))}] fraud ulushi", "warning")
            self.pause(0.5)
            self.log(f"   ⚠️  Juda IMBALANCED — Fraud: {pct:.2f}%  Normal: {100-pct:.2f}%", "warning")
            self.pause(0.5)

            # Amount
            fraud_amt  = df[df['Class']==1]['Amount']
            normal_amt = df[df['Class']==0]['Amount']
            self.log(f"\n💰  Amount statistikasi:", "header")
            self.pause(0.4)
            self.log(f"   Normal  o'rtacha : ${normal_amt.mean():.2f}   mediana: ${normal_amt.median():.2f}", "data")
            self.pause(0.4)
            self.log(f"   Fraud   o'rtacha : ${fraud_amt.mean():.2f}   mediana: ${fraud_amt.median():.2f}", "data")
            self.pause(0.4)
            self.log(f"   Normal  maksimum : ${normal_amt.max():.2f}", "data")
            self.pause(0.4)
            self.log(f"   Fraud   maksimum : ${fraud_amt.max():.2f}", "data")
            self.pause(0.6)

            self.log(f"\n🎨  EDA grafiklar yaratilmoqda...", "warning")
            self.pause(0.4)
            self._plot_01_dataset_overview(df, n_normal, n_fraud, pct)
            self.log(f"   ✅  01_dataset_overview.png  saqlandi", "success")
            self.pause(0.4)
            self._plot_02_missing_distribution(df)
            self.log(f"   ✅  02_missing_and_distribution.png  saqlandi", "success")
            self.pause(0.4)
            self._plot_03_correlation(df)
            self.log(f"   ✅  03_correlation_heatmap.png  saqlandi", "success")
            self.pause(0.6)

            self._set_step("2", "done")
            self.pause(0.8)

            # ── QADAM 3: PREPROCESSING ────────────────
            self._set_step("3", "active")
            self._set_progress(22, "⏳  Preprocessing...")
            self.sep()
            self.log("QADAM 3 / 10 ── PREPROCESSING", "header")
            self.sep()
            self.pause(0.7)

            self.log("✂️   X va y ajratilmoqda...", "warning")
            self.pause(0.5)
            X = df.drop('Class', axis=1).copy()
            y = df['Class']
            self.log(f"   X : {X.shape[0]:,} × {X.shape[1]}  (belgilar)", "data")
            self.pause(0.4)
            self.log(f"   y : {y.shape[0]:,}  (0=normal, 1=fraud)", "data")
            self.pause(0.5)

            self.log("\n⚖️   StandardScaler — Amount va Time miqyoslanmoqda:", "warning")
            self.pause(0.5)
            # Har ustun uchun alohida scaler — keyinchalik simulatsiyada ishlatiladi
            self.scaler_time   = StandardScaler()
            self.scaler_amount = StandardScaler()
            self.feature_cols  = X.columns.tolist()
            for col, sc in [('Time', self.scaler_time), ('Amount', self.scaler_amount)]:
                before_min = X[col].min()
                before_max = X[col].max()
                X[col] = sc.fit_transform(X[[col]])
                self.log(f"   {col:7s}: [{before_min:.1f} → {before_max:.1f}]  "
                         f"→  [{X[col].min():.3f} → {X[col].max():.3f}]  ✅", "data")
                self.pause(0.5)

            rs = 42
            test_pct = self.test_size_var.get() / 100
            self.log(f"\n✂️   Train/Test bo'lish ({100-self.test_size_var.get()}%/{self.test_size_var.get()}%):", "warning")
            self.pause(0.5)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_pct, random_state=rs, stratify=y)
            self.pause(0.5)
            self.log(f"   Train : {X_train.shape[0]:,} namuna  "
                     f"(fraud: {y_train.sum():,})", "data")
            self.pause(0.4)
            self.log(f"   Test  : {X_test.shape[0]:,} namuna  "
                     f"(fraud: {y_test.sum():,})", "data")
            self.pause(0.6)

            self._set_step("3", "done")
            self.pause(0.8)

            # ── QADAM 4: SMOTE ────────────────────────
            self._set_step("4", "active")
            self._set_progress(32, "⏳  SMOTE...")
            self.sep()
            self.log("QADAM 4 / 10 ── SMOTE", "header")
            self.sep()
            self.pause(0.7)

            fraud_before = y_train.sum()
            normal_before = (y_train==0).sum()

            if self.smote_var.get():
                self.log(f"   OLDIN  — Normal: {normal_before:,}  Fraud: {fraud_before:,}", "warning")
                self.pause(0.5)
                bar_n = 30
                bar_f = max(1, int(30*fraud_before/normal_before))
                self.log(f"   Normal: {'█'*bar_n}", "data")
                self.pause(0.3)
                self.log(f"   Fraud : {'█'*bar_f}  ← juda kam!", "warning")
                self.pause(0.7)
                self.log("   → SMOTE sun'iy fraud namunalar yaratmoqda...", "warning")
                self.pause(0.5)
                smote = SMOTE(random_state=rs)
                X_tr, y_tr = smote.fit_resample(X_train, y_train)
                self.pause(0.5)
                added = y_tr.sum() - fraud_before
                self.log(f"   KEYIN  — Normal: {(y_tr==0).sum():,}  Fraud: {y_tr.sum():,}", "success")
                self.pause(0.4)
                self.log(f"   Normal: {'█'*30}", "data")
                self.pause(0.3)
                self.log(f"   Fraud : {'█'*30}  ← teng! ✅", "success")
                self.pause(0.4)
                self.log(f"   ✅  {added:,} ta yangi fraud namuna qo'shildi", "success")
                self.pause(0.5)
                self._plot_04_smote(X_train, y_train, X_tr, y_tr)
                self.log(f"   ✅  04_smote_comparison.png  saqlandi", "success")
            else:
                X_tr, y_tr = X_train, y_train
                self.log("⚠️  SMOTE o'chirilgan", "warning")

            self._set_step("4", "done")
            self.pause(0.8)

            # ── QADAMLAR 5-9: MODELLAR ────────────────
            active_models = {n: v.get() for n, v in self.model_vars.items()}
            step_map = {
                "Logistic Regression": "5",
                "Decision Tree":       "6",
                "Random Forest":       "7",
                "XGBoost":             "8",
                "LightGBM":            "9",
            }
            pct_map = {
                "Logistic Regression": (38, 50),
                "Decision Tree":       (50, 58),
                "Random Forest":       (58, 68),
                "XGBoost":             (68, 78),
                "LightGBM":            (78, 86),
            }

            all_preds = {}
            all_probas = {}
            total_fraud_test = y_test.sum()

            for model_name, enabled in active_models.items():
                snum = step_map[model_name]
                p_start, p_end = pct_map[model_name]

                if not enabled:
                    self._set_step(snum, "pending")
                    continue

                self._set_step(snum, "active")
                self._set_progress(p_start, f"⏳  {model_name} o'rgatilmoqda...")
                self.sep()
                self.log(f"QADAM {snum} / 10 ── {model_name.upper()}", "header")
                self.sep()
                self.pause(0.7)

                # Har model uchun tavsif
                descs = {
                    "Logistic Regression": [
                        "Klassik statistik model (1950-yildan beri).",
                        "Chiziqli chegara chizadi va ehtimollik beradi.",
                        "Tezkor, tushunarli — baseline sifatida ishlatiladi.",
                    ],
                    "Decision Tree": [
                        "If-else qoidalar daraxti — eng tushunarli model.",
                        "'Amount > $100 va V1 < 0 → FRAUD' kabi qarorlar.",
                        "Tez, lekin overfitting xavfi bor.",
                    ],
                    "Random Forest": [
                        "100 ta Decision Tree birgalikda ovoz beradi.",
                        "Ko'pchilik ovozi — yakuniy qaror.",
                        "Kuchli va barqaror, fraud detection uchun mashhur.",
                    ],
                    "XGBoost": [
                        "Gradient Boosting — har qadam oldingisini tuzatadi.",
                        "Kaggle musobaqalarida #1 ko'p ishlatiladigan model.",
                        "Murakkab naqshlarni topadi, yuqori aniqlik.",
                    ],
                    "LightGBM": [
                        "XGBoost dan 10x tezroq ishlaydi.",
                        "Katta datasetlar uchun optimallashtirilgan.",
                        "Microsoft tomonidan yaratilgan, juda samarali.",
                    ],
                }
                for line in descs.get(model_name, []):
                    self.log(f"   {line}", "data")
                    self.pause(0.4)

                self.log(f"\n🏋️   Model o'rgatilmoqda...", "warning")
                self.pause(0.5)

                model = self._get_model(model_name, rs)
                model.fit(X_tr, y_tr)
                self.pause(0.5)
                self.log(f"   ✅  O'rgatish tugadi!", "success")
                self.pause(0.4)

                self.log(f"\n🔮  Test to'plamida bashorat ({X_test.shape[0]:,} namuna)...", "warning")
                self.pause(0.5)
                pred  = model.predict(X_test)
                proba = model.predict_proba(X_test)[:, 1]
                self.pause(0.4)

                all_preds[model_name]  = pred
                all_probas[model_name] = proba

                # Metrikalar
                m = {
                    'roc_auc':   roc_auc_score(y_test, proba),
                    'f1':        f1_score(y_test, pred),
                    'precision': precision_score(y_test, pred),
                    'recall':    recall_score(y_test, pred),
                    'accuracy':  accuracy_score(y_test, pred),
                    'model_obj': model,
                }
                self.all_metrics[model_name] = m
                self.trained_models[model_name] = model  # keyinchalik simulatsiyada ishlatiladi
                cm = confusion_matrix(y_test, pred)
                caught = cm[1, 1]
                missed = cm[1, 0]

                self.log(f"\n📈  NATIJALAR:", "header")
                self.pause(0.4)
                self.log(f"   ROC-AUC   : {m['roc_auc']:.4f}  (1.0=mukammal, 0.5=tasodifiy)", "metric")
                self.pause(0.3)
                self.log(f"   F1-Score  : {m['f1']:.4f}  (Precision↔Recall balansi)", "metric")
                self.pause(0.3)
                self.log(f"   Precision : {m['precision']:.4f}  (fraud dedi — rostmi?)", "metric")
                self.pause(0.3)
                self.log(f"   Recall    : {m['recall']:.4f}  (nechta fraudni topdi?)", "metric")
                self.pause(0.3)
                self.log(f"   Accuracy  : {m['accuracy']:.4f}  (umumiy to'g'rilik)", "metric")
                self.pause(0.5)
                self.log(f"\n   Confusion Matrix:", "data")
                self.pause(0.3)
                self.log(f"   TN={cm[0,0]:,}  FP={cm[0,1]:,}", "data")
                self.pause(0.3)
                self.log(f"   FN={cm[1,0]:,}   TP={cm[1,1]:,}", "data")
                self.pause(0.4)
                self.log(f"\n   ✅  Topilgan fraud : {caught}/{total_fraud_test} ({caught/total_fraud_test*100:.1f}%)", "success")
                if missed > 0:
                    self.pause(0.3)
                    self.log(f"   ⚠️  O'tkazilgan     : {missed} ta", "warning")
                self.pause(0.6)

                self._set_progress(p_end, f"✅  {model_name} tugadi")
                self._set_step(snum, "done")
                self.pause(0.8)

            # ── QADAM 10: NATIJALAR ───────────────────
            self._set_step("10", "active")
            self._set_progress(87, "⏳  Grafiklar yaratilmoqda...")
            self.sep()
            self.log("QADAM 10 / 10 ── NATIJALAR VA GRAFIKLAR", "header")
            self.sep()
            self.pause(0.7)

            # G'olib topish
            winner = max(self.all_metrics,
                         key=lambda n: self.all_metrics[n]['roc_auc'])
            self.log(f"\n🏆  MODELLAR REYTINGI (ROC-AUC bo'yicha):", "header")
            self.pause(0.5)
            ranked = sorted(self.all_metrics.items(),
                            key=lambda x: x[1]['roc_auc'], reverse=True)
            medals = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"]
            for i, (nm, m) in enumerate(ranked):
                self.log(f"   {medals[i]}  {nm:<22}  AUC: {m['roc_auc']:.4f}", "metric")
                self.pause(0.4)
            self.pause(0.5)
            self.log(f"\n   🏆  G'OLIB: {winner}  (ROC-AUC: {self.all_metrics[winner]['roc_auc']:.4f})", "success")
            self.pause(0.8)

            # Grafiklar
            graphs = [
                ("05_all_models_comparison.png", self._plot_05_comparison),
                ("06_roc_curves.png",            self._plot_06_roc),
                ("07_confusion_matrices.png",    self._plot_07_cm),
                ("08_feature_importance.png",    self._plot_08_importance),
                ("09_winner_model_deep.png",     self._plot_09_winner_deep),
                ("10_final_summary.png",         self._plot_10_summary),
            ]
            for fname, fn in graphs:
                self.log(f"   → {fname}  yaratilmoqda...", "data")
                self.pause(0.4)
                fn(y_test, all_preds, all_probas, winner)
                self.log(f"   ✅  {fname}  saqlandi", "success")
                self.pause(0.3)

            self._save_txt(y_test, winner)
            self.pause(0.5)

            self._set_step("10", "done")

            elapsed = time.time() - t0
            self.sep()
            self.log(f"🎉  TAHLIL MUVAFFAQIYATLI TUGADI!", "success")
            self.pause(0.4)
            self.log(f"   Vaqt       : {elapsed:.0f} soniya", "data")
            self.pause(0.3)
            self.log(f"   Modellar   : {len(self.all_metrics)} ta", "data")
            self.pause(0.3)
            self.log(f"   Grafiklar  : 10 ta  (Desktop/Test/)", "data")
            self.pause(0.3)
            self.log(f"   G'olib     : {winner}  🏆", "success")
            self.sep()

            self.root.after(0, self._finish, True)

        except Exception as e:
            import traceback
            self.log(f"❌  XATOLIK: {e}", "error")
            self.log(traceback.format_exc(), "error")
            self.root.after(0, self._finish, False)

    # ══════════════════════════════════════════════════
    #  MODEL FACTORY
    # ══════════════════════════════════════════════════
    def _get_model(self, name, rs):
        if name == "Logistic Regression":
            return LogisticRegression(random_state=rs, max_iter=1000,
                                      class_weight='balanced', C=0.01)
        if name == "Decision Tree":
            return DecisionTreeClassifier(random_state=rs, max_depth=10,
                                          class_weight='balanced', min_samples_leaf=5)
        if name == "Random Forest":
            return RandomForestClassifier(random_state=rs, n_estimators=100,
                                          class_weight='balanced', n_jobs=-1,
                                          max_depth=12)
        if name == "XGBoost":
            ratio = int((self.df['Class']==0).sum() / (self.df['Class']==1).sum())
            return xgb.XGBClassifier(random_state=rs, n_estimators=200,
                                     max_depth=6, learning_rate=0.1,
                                     scale_pos_weight=ratio,
                                     eval_metric='auc',
                                     verbosity=0, use_label_encoder=False)
        if name == "LightGBM":
            ratio = int((self.df['Class']==0).sum() / (self.df['Class']==1).sum())
            return lgb.LGBMClassifier(random_state=rs, n_estimators=200,
                                      max_depth=8, learning_rate=0.05,
                                      is_unbalance=True, verbosity=-1,
                                      n_jobs=-1)

    # ══════════════════════════════════════════════════
    #  GRAFIKLAR
    # ══════════════════════════════════════════════════
    def _save_fig(self, fname):
        plt.savefig(OUTPUT_DIR / fname, dpi=150,
                    bbox_inches='tight', facecolor=BG_DARK)
        plt.close('all')

    def _plot_01_dataset_overview(self, df, n_normal, n_fraud, pct):
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle("Dataset Umumiy Ko'rinishi — Credit Card Fraud Detection",
                     fontsize=14, fontweight='bold', y=1.01)

        # Donut
        ax = axes[0, 0]
        wedges, texts, at = ax.pie(
            [n_normal, n_fraud],
            labels=['Normal', 'Fraud'],
            colors=[ACCENT_BLUE, ACCENT_RED],
            autopct='%1.3f%%',
            startangle=90,
            wedgeprops=dict(width=0.55),
            textprops={'color': TEXT_MAIN, 'fontsize': 11}
        )
        at[0].set_color(TEXT_WHITE); at[1].set_color(TEXT_WHITE)
        ax.set_title(f"Klass Taqsimoti\n(Jami: {len(df):,} tranzaksiya)",
                     fontweight='bold')
        ax.text(0, 0, f"{pct:.3f}%\nFraud", ha='center', va='center',
                fontsize=12, color=ACCENT_RED, fontweight='bold')

        # Scatter
        ax = axes[0, 1]
        sample_n = df[df['Class']==0].sample(min(5000, n_normal), random_state=42)
        ax.scatter(sample_n['Time'], sample_n['Amount'],
                   alpha=0.03, s=1, color=ACCENT_BLUE, label='Normal')
        ax.scatter(df[df['Class']==1]['Time'], df[df['Class']==1]['Amount'],
                   alpha=0.4, s=8, color=ACCENT_RED, label=f'Fraud ({n_fraud})')
        ax.set_title("Vaqt vs To'lov Miqdori", fontweight='bold')
        ax.set_xlabel("Vaqt (soniya)"); ax.set_ylabel("Amount ($)")
        ax.legend(markerscale=5)

        # Histogram
        ax = axes[1, 0]
        ax.hist(df[df['Class']==0]['Amount'].clip(0, 1000),
                bins=50, alpha=0.7, color=ACCENT_BLUE,
                label='Normal', density=True)
        ax.hist(df[df['Class']==1]['Amount'].clip(0, 1000),
                bins=50, alpha=0.8, color=ACCENT_RED,
                label='Fraud', density=True)
        ax.set_title("Amount Taqsimoti (0–$1000)", fontweight='bold')
        ax.set_xlabel("Amount ($)"); ax.set_ylabel("Zichlik")
        ax.legend()

        # Boxplot
        ax = axes[1, 1]
        data_bp = [df[df['Class']==0]['Amount'].clip(0, 500),
                   df[df['Class']==1]['Amount'].clip(0, 500)]
        bp = ax.boxplot(data_bp, labels=['Normal', 'Fraud'],
                        patch_artist=True,
                        medianprops=dict(color=TEXT_WHITE, linewidth=2))
        bp['boxes'][0].set_facecolor(ACCENT_BLUE + '88')
        bp['boxes'][1].set_facecolor(ACCENT_RED + '88')
        ax.set_title("Amount Boxplot (0–$500)", fontweight='bold')
        ax.set_ylabel("Amount ($)")

        plt.tight_layout()
        self._save_fig("01_dataset_overview.png")

    def _plot_02_missing_distribution(self, df):
        fig = plt.figure(figsize=(18, 8))
        gs  = gridspec.GridSpec(2, 4, figure=fig, hspace=0.4, wspace=0.35)
        fig.suptitle("Missing Values va Asosiy O'zgaruvchilar Taqsimoti",
                     fontsize=13, fontweight='bold')

        # Missing values
        ax0 = fig.add_subplot(gs[:, 0])
        missing = df.isnull().sum()
        if missing.sum() == 0:
            ax0.barh(range(5), [0]*5, color=ACCENT_GREEN)
            ax0.set_yticks(range(5))
            ax0.set_yticklabels(['V1','V2','V3','Amount','Class'])
            ax0.set_title("Missing Values\n✅ Hech qanday yo'q!", fontweight='bold')
            ax0.text(0.5, 2.5, "0 ta\nBO'SH\nQIYMAT",
                     ha='center', va='center', fontsize=14,
                     color=ACCENT_GREEN, fontweight='bold',
                     transform=ax0.transAxes)
        else:
            top_miss = missing[missing>0].head(10)
            ax0.barh(range(len(top_miss)), top_miss.values, color=ACCENT_RED)
            ax0.set_yticks(range(len(top_miss)))
            ax0.set_yticklabels(top_miss.index)
            ax0.set_title("Missing Values", fontweight='bold')

        # V1-V6 taqsimoti
        for i, col in enumerate(['V1','V2','V3','V4','V5','V6']):
            r, c = i//4, i%4 + (1 if i%4 < 3 else 1)
            if i < 3:
                ax = fig.add_subplot(gs[0, i+1])
            else:
                ax = fig.add_subplot(gs[1, i-3+1])

            ax.hist(df[df['Class']==0][col], bins=60, alpha=0.6,
                    color=ACCENT_BLUE, density=True, label='Normal')
            ax.hist(df[df['Class']==1][col], bins=60, alpha=0.8,
                    color=ACCENT_RED, density=True, label='Fraud')
            ax.set_title(f"{col} taqsimoti", fontweight='bold', fontsize=10)
            ax.set_xlabel(col); ax.set_ylabel("Zichlik")
            if i == 0:
                ax.legend(fontsize=8)

        self._save_fig("02_missing_and_distribution.png")

    def _plot_03_correlation(self, df):
        fig, ax = plt.subplots(figsize=(20, 16))
        cols = ['V1','V2','V3','V4','V5','V6','V7','V8','V9','V10',
                'V11','V12','V13','V14','Amount','Time','Class']
        corr = df[cols].corr()
        mask = np.zeros_like(corr, dtype=bool)
        mask[np.triu_indices_from(mask, k=1)] = True
        sns.heatmap(corr, ax=ax, cmap='RdBu_r', center=0,
                    annot=True, fmt='.2f', annot_kws={'size': 7},
                    linewidths=0.3, linecolor='#21262d',
                    xticklabels=True, yticklabels=True)
        ax.set_title("Korrelyatsiya Xaritasi — V1-V14, Amount, Time, Class",
                     fontsize=13, fontweight='bold', pad=15)
        plt.tight_layout()
        self._save_fig("03_correlation_heatmap.png")

    def _plot_04_smote(self, X_before, y_before, X_after, y_after):
        from sklearn.decomposition import PCA
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle("SMOTE — Imbalanced Dataset Muammosi va Yechimi",
                     fontsize=13, fontweight='bold')

        # Bar oldin/keyin
        ax = axes[0]
        cats = ['Normal', 'Fraud']
        before_vals = [(y_before==0).sum(), (y_before==1).sum()]
        after_vals  = [(y_after==0).sum(),  (y_after==1).sum()]
        x = np.arange(2)
        w = 0.3
        ax.bar(x-w/2, before_vals, w, color=[ACCENT_BLUE, ACCENT_RED],
               alpha=0.7, label='SMOTE Oldin')
        ax.bar(x+w/2, after_vals, w, color=[ACCENT_BLUE+'aa', ACCENT_GREEN],
               alpha=0.9, label='SMOTE Keyin')
        ax.set_xticks(x); ax.set_xticklabels(cats)
        ax.set_title("SMOTE Oldin/Keyin (sonlar)", fontweight='bold')
        ax.set_ylabel("Namunalar soni")
        ax.legend()
        for i, (bv, av) in enumerate(zip(before_vals, after_vals)):
            ax.text(i-w/2, bv+200, f'{bv:,}', ha='center', fontsize=8,
                    color=TEXT_MUTED)
            ax.text(i+w/2, av+200, f'{av:,}', ha='center', fontsize=8,
                    color=ACCENT_GREEN)

        # Foizda
        ax = axes[1]
        total_b = sum(before_vals)
        total_a = sum(after_vals)
        ax.pie([before_vals[0]/total_b, before_vals[1]/total_b],
               labels=['Normal', 'Fraud'], colors=[ACCENT_BLUE, ACCENT_RED],
               autopct='%1.2f%%', startangle=90,
               wedgeprops=dict(width=0.5),
               textprops={'color': TEXT_MAIN})
        ax.set_title("SMOTE Oldin\n(Imbalanced)", fontweight='bold')

        ax2 = axes[2]
        # PCA 2D visualization
        pca = PCA(n_components=2, random_state=42)
        sample_idx_n = np.where(y_before==0)[0][:500]
        sample_idx_f_real = np.where(y_before==1)[0]
        sample_idx_f_new  = np.where(y_after==1)[0][len(sample_idx_f_real):][:300]

        X_vis = np.vstack([
            X_before.values[sample_idx_n],
            X_before.values[sample_idx_f_real],
            X_after.values[sample_idx_f_new]
        ])
        y_vis = (
            ['normal']*len(sample_idx_n) +
            ['fraud_real']*len(sample_idx_f_real) +
            ['fraud_smote']*len(sample_idx_f_new)
        )
        X_2d = pca.fit_transform(X_vis)

        for label, color, marker, size, alpha, zorder in [
            ('normal',      ACCENT_BLUE,  'o', 4, 0.15, 1),
            ('fraud_real',  ACCENT_RED,   '*', 60, 0.9, 3),
            ('fraud_smote', ACCENT_GREEN, '^', 20, 0.6, 2),
        ]:
            idx = [i for i, l in enumerate(y_vis) if l == label]
            ax2.scatter(X_2d[idx, 0], X_2d[idx, 1],
                        c=color, marker=marker, s=size, alpha=alpha, zorder=zorder,
                        label={'normal': 'Normal', 'fraud_real': 'Haqiqiy Fraud',
                               'fraud_smote': 'SMOTE Fraud'}[label])
        ax2.set_title("2D PCA: Haqiqiy vs SMOTE Fraud", fontweight='bold')
        ax2.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
        ax2.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
        ax2.legend(fontsize=9)

        plt.tight_layout()
        self._save_fig("04_smote_comparison.png")

    def _plot_05_comparison(self, y_test, preds, probas, winner):
        names = list(self.all_metrics.keys())
        metrics_keys = ['roc_auc', 'f1', 'precision', 'recall', 'accuracy']
        metric_labels = ['ROC-AUC', 'F1-Score', 'Precision', 'Recall', 'Accuracy']
        colors = [MODEL_COLORS.get(n, ACCENT_BLUE) for n in names]

        fig, axes = plt.subplots(1, 2, figsize=(18, 7))
        fig.suptitle("Barcha Modellar Taqqoslamasi",
                     fontsize=14, fontweight='bold')

        # Grouped bar
        ax = axes[0]
        x = np.arange(len(metric_labels))
        w = 0.8 / len(names)
        for i, (name, color) in enumerate(zip(names, colors)):
            vals = [self.all_metrics[name][k] for k in metrics_keys]
            offset = (i - len(names)/2 + 0.5) * w
            bars = ax.bar(x + offset, vals, w, label=name,
                          color=color, alpha=0.85)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.005,
                        f'{val:.3f}', ha='center', va='bottom',
                        fontsize=6, color=TEXT_MUTED, rotation=90)

        ax.set_xticks(x); ax.set_xticklabels(metric_labels, fontsize=10)
        ax.set_ylim(0, 1.12)
        ax.set_title("Barcha Metrikalar bo'yicha Taqqoslash", fontweight='bold')
        ax.set_ylabel("Qiymat (0–1)")
        ax.legend(fontsize=9, loc='lower right')
        ax.axhline(y=0.9, color='white', alpha=0.2, linestyle='--', lw=1)
        ax.text(len(metric_labels)-0.3, 0.91, '0.9', color=TEXT_MUTED, fontsize=8)

        # ROC-AUC ranking (horizontal bar)
        ax = axes[1]
        ranked = sorted(self.all_metrics.items(),
                        key=lambda x: x[1]['roc_auc'])
        rnames = [n for n, _ in ranked]
        rvals  = [m['roc_auc'] for _, m in ranked]
        rcolors= [MODEL_COLORS.get(n, ACCENT_BLUE) for n in rnames]

        bars = ax.barh(range(len(rnames)), rvals, color=rcolors, alpha=0.85,
                       edgecolor=BG_BORDER, height=0.6)
        ax.set_yticks(range(len(rnames)))
        ax.set_yticklabels(rnames, fontsize=11)
        ax.set_xlim(0.5, 1.05)
        ax.set_title("ROC-AUC Reytingi (yuqorisi — g'olib)",
                     fontweight='bold')
        ax.set_xlabel("ROC-AUC Score")
        ax.axvline(x=0.9, color=ACCENT_YELL, alpha=0.5, linestyle='--', lw=1)
        ax.text(0.905, -0.5, 'Yaxshi chegarasi\n(0.9)', color=ACCENT_YELL, fontsize=8)

        for bar, val, name in zip(bars, rvals, rnames):
            medal = "🏆 " if name == winner else ""
            ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                    f'{medal}{val:.4f}', va='center', fontsize=10,
                    color=ACCENT_GREEN if name == winner else TEXT_MAIN,
                    fontweight='bold' if name == winner else 'normal')

        plt.tight_layout()
        self._save_fig("05_all_models_comparison.png")

    def _plot_06_roc(self, y_test, preds, probas, winner):
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        fig.suptitle("ROC va Precision-Recall Egri Chiziqlari",
                     fontsize=13, fontweight='bold')

        # ROC
        ax = axes[0]
        ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.4, label='Tasodifiy (AUC=0.5)')
        for name, proba in probas.items():
            auc = self.all_metrics[name]['roc_auc']
            fpr, tpr, _ = roc_curve(y_test, proba)
            lw = 3 if name == winner else 1.5
            alpha = 1.0 if name == winner else 0.7
            ax.plot(fpr, tpr, color=MODEL_COLORS.get(name, ACCENT_BLUE),
                    lw=lw, alpha=alpha,
                    label=f"{'★ ' if name==winner else ''}{name} ({auc:.4f})")
        ax.fill_between([0, 1], [0, 1], alpha=0.05, color='white')
        ax.set_title("ROC Egri Chizig'i\n(Yuqori chap = Yaxshiroq)",
                     fontweight='bold')
        ax.set_xlabel("False Positive Rate (Noto'g'ri signal ulushi)")
        ax.set_ylabel("True Positive Rate (Fraud topish ulushi)")
        ax.legend(fontsize=9, loc='lower right')
        ax.grid(True, alpha=0.3)

        # Precision-Recall
        ax = axes[1]
        for name, proba in probas.items():
            prec, rec, _ = precision_recall_curve(y_test, proba)
            lw = 3 if name == winner else 1.5
            alpha = 1.0 if name == winner else 0.7
            ax.plot(rec, prec, color=MODEL_COLORS.get(name, ACCENT_BLUE),
                    lw=lw, alpha=alpha,
                    label=f"{'★ ' if name==winner else ''}{name}")
        ax.set_title("Precision-Recall Egri Chizig'i\n(Yuqori o'ng = Yaxshiroq)",
                     fontweight='bold')
        ax.set_xlabel("Recall (Topilgan fraudlar ulushi)")
        ax.set_ylabel("Precision (To'g'ri fraud bashoratlari)")
        ax.legend(fontsize=9, loc='upper right')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        self._save_fig("06_roc_curves.png")

    def _plot_07_cm(self, y_test, preds, probas, winner):
        n = len(preds)
        cols = min(n, 3)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols,
                                 figsize=(6*cols, 5*rows))
        if n == 1:
            axes = [[axes]]
        elif rows == 1:
            axes = [axes]
        fig.suptitle("Confusion Matrices — Barcha Modellar",
                     fontsize=13, fontweight='bold')

        ax_flat = [axes[r][c] for r in range(rows) for c in range(cols)]
        for i, (name, pred) in enumerate(preds.items()):
            ax = ax_flat[i]
            cm = confusion_matrix(y_test, pred)
            auc = self.all_metrics[name]['roc_auc']
            caught = cm[1, 1]
            total  = cm[1, 0] + cm[1, 1]
            star   = "⭐ G'OLIB" if name == winner else ""

            sns.heatmap(cm, annot=True, fmt=',d', ax=ax,
                        cmap='Blues',
                        xticklabels=['Normal', 'Fraud'],
                        yticklabels=['Normal', 'Fraud'],
                        annot_kws={"size": 13, "weight": "bold"},
                        linewidths=0.5, linecolor=BG_BORDER)
            ax.set_title(f"{star}\n{name}\nAUC:{auc:.4f}  "
                         f"Topilgan:{caught}/{total} ({caught/total*100:.0f}%)",
                         fontweight='bold', fontsize=10)
            ax.set_xlabel("Bashorat"); ax.set_ylabel("Haqiqiy")

        for j in range(i+1, len(ax_flat)):
            ax_flat[j].set_visible(False)

        plt.tight_layout()
        self._save_fig("07_confusion_matrices.png")

    def _plot_08_importance(self, y_test, preds, probas, winner):
        tree_models = {n: self.all_metrics[n]['model_obj']
                       for n in ['Random Forest', 'XGBoost', 'LightGBM']
                       if n in self.all_metrics}
        if not tree_models:
            return

        n = len(tree_models)
        fig, axes = plt.subplots(1, n, figsize=(8*n, 8))
        if n == 1:
            axes = [axes]
        fig.suptitle("Feature Importance — Eng Muhim Belgilar",
                     fontsize=13, fontweight='bold')

        feature_names = self.df.drop('Class', axis=1).columns.tolist()

        for ax, (name, model) in zip(axes, tree_models.items()):
            imp = model.feature_importances_
            idx = np.argsort(imp)[::-1][:20]
            colors_bar = [ACCENT_RED if i < 5 else ACCENT_BLUE
                          for i in range(20)]
            ax.barh(range(20), imp[idx][::-1],
                    color=colors_bar[::-1],
                    edgecolor=BG_BORDER)
            ax.set_yticks(range(20))
            ax.set_yticklabels(
                [feature_names[i] for i in idx[::-1]], fontsize=9)
            ax.set_title(f"{name}\n(Top 20 belgi)",
                         fontweight='bold', fontsize=11)
            ax.set_xlabel("Ahamiyatlilik darajasi")
            ax.grid(axis='x', alpha=0.3)

            red_p  = mpatches.Patch(color=ACCENT_RED,  label='Top 5')
            blue_p = mpatches.Patch(color=ACCENT_BLUE, label='Qolganlar')
            ax.legend(handles=[red_p, blue_p], fontsize=9)

        plt.tight_layout()
        self._save_fig("08_feature_importance.png")

    def _plot_09_winner_deep(self, y_test, preds, probas, winner):
        if winner not in probas:
            return
        proba = probas[winner]
        pred  = preds[winner]
        m     = self.all_metrics[winner]

        fig = plt.figure(figsize=(18, 12))
        fig.suptitle(f"G'OLIB MODEL — {winner} — Chuqur Tahlil",
                     fontsize=14, fontweight='bold')
        gs = gridspec.GridSpec(2, 3, figure=fig,
                               hspace=0.4, wspace=0.35)

        # 1) Ehtimollik taqsimoti
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.hist(proba[y_test==0], bins=60, alpha=0.7,
                 color=ACCENT_BLUE, density=True, label='Normal')
        ax1.hist(proba[y_test==1], bins=60, alpha=0.8,
                 color=ACCENT_RED, density=True, label='Fraud')
        ax1.axvline(x=0.5, color='white', linestyle='--', lw=1.5,
                    label='Threshold=0.5')
        ax1.set_title("Fraud Ehtimolligi Taqsimoti\n(Ikki rang ajralgan = Yaxshi)",
                      fontweight='bold')
        ax1.set_xlabel("P(Fraud)"); ax1.set_ylabel("Zichlik")
        ax1.legend(fontsize=9)

        # 2) Threshold tahlili
        ax2 = fig.add_subplot(gs[0, 1])
        thresholds = np.linspace(0.01, 0.99, 100)
        f1s, precs, recs = [], [], []
        for t in thresholds:
            p = (proba >= t).astype(int)
            if p.sum() == 0:
                f1s.append(0); precs.append(0); recs.append(0)
            else:
                f1s.append(f1_score(y_test, p, zero_division=0))
                precs.append(precision_score(y_test, p, zero_division=0))
                recs.append(recall_score(y_test, p, zero_division=0))
        best_t = thresholds[np.argmax(f1s)]
        ax2.plot(thresholds, f1s,   color=ACCENT_GREEN, lw=2, label='F1-Score')
        ax2.plot(thresholds, precs,  color=ACCENT_BLUE,  lw=2, label='Precision')
        ax2.plot(thresholds, recs,   color=ACCENT_RED,   lw=2, label='Recall')
        ax2.axvline(x=best_t, color=ACCENT_YELL, linestyle='--', lw=2,
                    label=f'Optimal Threshold={best_t:.2f}')
        ax2.set_title("Threshold Tahlili\n(Sariq chiziq = Optimal punkt)",
                      fontweight='bold')
        ax2.set_xlabel("Threshold"); ax2.set_ylabel("Metrika qiymati")
        ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)

        # 3) CM foizda
        ax3 = fig.add_subplot(gs[0, 2])
        cm = confusion_matrix(y_test, pred)
        cm_pct = cm.astype(float)
        cm_pct[0] /= cm[0].sum()
        cm_pct[1] /= cm[1].sum()
        sns.heatmap(cm_pct, annot=True, fmt='.1%', ax=ax3,
                    cmap='Blues',
                    xticklabels=['Normal', 'Fraud'],
                    yticklabels=['Normal', 'Fraud'],
                    annot_kws={"size": 14, "weight": "bold"})
        ax3.set_title("Confusion Matrix (foizda)\nHar qator = 100%",
                      fontweight='bold')
        ax3.set_xlabel("Bashorat"); ax3.set_ylabel("Haqiqiy")

        # 4) ROC
        ax4 = fig.add_subplot(gs[1, 0])
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax4.plot(fpr, tpr, color=MODEL_COLORS.get(winner, ACCENT_GREEN),
                 lw=2.5, label=f"AUC = {m['roc_auc']:.4f}")
        ax4.plot([0,1],[0,1], 'k--', lw=1, alpha=0.4)
        ax4.fill_between(fpr, tpr, alpha=0.15,
                         color=MODEL_COLORS.get(winner, ACCENT_GREEN))
        ax4.set_title("ROC Egri Chizig'i", fontweight='bold')
        ax4.set_xlabel("FPR"); ax4.set_ylabel("TPR (Recall)")
        ax4.legend(fontsize=10); ax4.grid(True, alpha=0.3)

        # 5) Radar
        ax5 = fig.add_subplot(gs[1, 1], polar=True)
        categories = ['ROC-AUC', 'F1', 'Precision', 'Recall', 'Accuracy']
        vals = [m['roc_auc'], m['f1'], m['precision'], m['recall'], m['accuracy']]
        N = len(categories)
        angles = [n/float(N)*2*np.pi for n in range(N)]
        angles += angles[:1]
        vals_plot = vals + vals[:1]
        ax5.plot(angles, vals_plot, 'o-', lw=2,
                 color=MODEL_COLORS.get(winner, ACCENT_GREEN))
        ax5.fill(angles, vals_plot, alpha=0.25,
                 color=MODEL_COLORS.get(winner, ACCENT_GREEN))
        ax5.set_xticks(angles[:-1])
        ax5.set_xticklabels(categories, fontsize=9)
        ax5.set_ylim(0, 1)
        ax5.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax5.set_yticklabels(['0.25','0.5','0.75','1.0'], fontsize=7)
        ax5.set_title("Metrikalar Radar Grafigi", fontweight='bold', pad=15)

        # 6) Metrikalar jadvali
        ax6 = fig.add_subplot(gs[1, 2])
        ax6.axis('off')
        table_data = [
            ['Metrika', 'Qiymat', 'Baho'],
            ['ROC-AUC',   f"{m['roc_auc']:.4f}",   '🟢 A\'lo' if m['roc_auc'] > 0.95 else '🟡 Yaxshi'],
            ['F1-Score',  f"{m['f1']:.4f}",         '🟢 A\'lo' if m['f1'] > 0.8 else '🟡 Yaxshi'],
            ['Precision', f"{m['precision']:.4f}",  '🟢 A\'lo' if m['precision'] > 0.9 else '🟡 Yaxshi'],
            ['Recall',    f"{m['recall']:.4f}",     '🟢 A\'lo' if m['recall'] > 0.8 else '🟡 Yaxshi'],
            ['Accuracy',  f"{m['accuracy']:.4f}",   '🟢 A\'lo' if m['accuracy'] > 0.99 else '🟡 Yaxshi'],
        ]
        tbl = ax6.table(cellText=table_data[1:],
                        colLabels=table_data[0],
                        loc='center', cellLoc='center')
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(11)
        tbl.scale(1.3, 2.2)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_facecolor(BG_CARD if r > 0 else BG_BORDER)
            cell.set_edgecolor(BG_BORDER)
            cell.set_text_props(color=TEXT_MAIN)
        ax6.set_title(f"{winner}\nMetrikalar Jadvali",
                      fontweight='bold', fontsize=11)

        self._save_fig("09_winner_model_deep.png")

    def _plot_10_summary(self, y_test, preds, probas, winner):
        fig = plt.figure(figsize=(18, 10))
        fig.suptitle("YAKUNIY XULOSA — Fraud Detection Tahlili",
                     fontsize=15, fontweight='bold')
        gs = gridspec.GridSpec(2, 3, figure=fig,
                               hspace=0.45, wspace=0.35)

        # 1) Reyting
        ax1 = fig.add_subplot(gs[0, 0])
        ranked = sorted(self.all_metrics.items(),
                        key=lambda x: x[1]['roc_auc'], reverse=True)
        rnames = [f"{'🏆 ' if n==winner else ''}{n}" for n, _ in ranked]
        rvals  = [m['roc_auc'] for _, m in ranked]
        rcolors= [ACCENT_GREEN if n==winner
                  else MODEL_COLORS.get(n, ACCENT_BLUE)
                  for n, _ in ranked]
        bars = ax1.barh(range(len(rnames)), rvals, color=rcolors,
                        alpha=0.85, edgecolor=BG_BORDER)
        ax1.set_yticks(range(len(rnames)))
        ax1.set_yticklabels(rnames, fontsize=10)
        ax1.set_xlim(0.5, 1.05)
        ax1.set_title("Model Reytingi (ROC-AUC)", fontweight='bold')
        ax1.set_xlabel("ROC-AUC")
        for bar, val in zip(bars, rvals):
            ax1.text(bar.get_width()+0.002,
                     bar.get_y()+bar.get_height()/2,
                     f'{val:.4f}', va='center', fontsize=9)

        # 2) F1 taqqoslash
        ax2 = fig.add_subplot(gs[0, 1])
        mnames = list(self.all_metrics.keys())
        mk_keys = ['roc_auc', 'f1', 'precision', 'recall']
        mk_lbls = ['ROC-AUC', 'F1', 'Precision', 'Recall']
        x = np.arange(len(mk_lbls))
        w = 0.8 / len(mnames)
        for i, name in enumerate(mnames):
            vals = [self.all_metrics[name][k] for k in mk_keys]
            offset = (i - len(mnames)/2 + 0.5) * w
            ax2.bar(x+offset, vals, w,
                    color=MODEL_COLORS.get(name, ACCENT_BLUE),
                    alpha=0.85, label=name)
        ax2.set_xticks(x)
        ax2.set_xticklabels(mk_lbls)
        ax2.set_ylim(0, 1.1)
        ax2.set_title("Asosiy Metrikalar Taqqoslamasi", fontweight='bold')
        ax2.legend(fontsize=7, ncol=2)

        # 3) Fraud topish samaradorligi
        ax3 = fig.add_subplot(gs[0, 2])
        total_f = y_test.sum()
        caught_dict = {}
        for name, pred in preds.items():
            cm = confusion_matrix(y_test, pred)
            caught_dict[name] = cm[1, 1]
        c_names = list(caught_dict.keys())
        c_vals  = [caught_dict[n] for n in c_names]
        c_colors= [ACCENT_GREEN if n==winner
                   else MODEL_COLORS.get(n, ACCENT_BLUE)
                   for n in c_names]
        bars3 = ax3.bar(range(len(c_names)), c_vals, color=c_colors,
                        alpha=0.85, edgecolor=BG_BORDER)
        ax3.axhline(y=total_f, color=TEXT_MUTED, linestyle='--',
                    lw=1.5, label=f'Jami fraud: {total_f}')
        ax3.set_xticks(range(len(c_names)))
        ax3.set_xticklabels([n.replace(' ', '\n') for n in c_names],
                             fontsize=9)
        ax3.set_title(f"Aniqlangan Fraud ({total_f} dan nechtasi?)",
                      fontweight='bold')
        ax3.set_ylabel("Topilgan fraud soni")
        ax3.legend(fontsize=9)
        for bar, val in zip(bars3, c_vals):
            ax3.text(bar.get_x()+bar.get_width()/2,
                     bar.get_height()+0.5,
                     f'{val}\n({val/total_f*100:.0f}%)',
                     ha='center', fontsize=9, fontweight='bold')

        # 4) Xulosa matni
        ax4 = fig.add_subplot(gs[1, :])
        ax4.axis('off')
        w_m = self.all_metrics[winner]
        summary = (
            f"TAHLIL XULOSASI\n\n"
            f"Dataset: {len(self.df):,} ta tranzaksiya  |  "
            f"Fraud: {self.df['Class'].sum():,} ta ({self.df['Class'].mean()*100:.3f}%)\n\n"
            f"Qo'llanilgan modellar: {', '.join(self.all_metrics.keys())}\n"
            f"Imbalance yechimi: SMOTE (muvaffaqiyatli)\n\n"
            f"G'OLIB MODEL: {winner}\n"
            f"  ROC-AUC = {w_m['roc_auc']:.4f}  |  "
            f"F1 = {w_m['f1']:.4f}  |  "
            f"Precision = {w_m['precision']:.4f}  |  "
            f"Recall = {w_m['recall']:.4f}\n\n"
            f"AMALIY XULOSA: Agar bank {winner} modelini ishlatsa, "
            f"100 ta frauddan ~{w_m['recall']*100:.0f} tasini avtomatik aniqlaydi.\n"
            f"Har {1/w_m['precision']:.0f} ta 'fraud' ogohlantirmasidan {1:.0f} tasi haqiqiy fraud bo'ladi."
        )
        ax4.text(0.05, 0.95, summary,
                 transform=ax4.transAxes,
                 fontsize=11, verticalalignment='top',
                 color=TEXT_MAIN,
                 bbox=dict(boxstyle='round,pad=0.8',
                           facecolor=BG_CARD,
                           edgecolor=ACCENT_BLUE,
                           alpha=0.9))

        self._save_fig("10_final_summary.png")

    def _save_txt(self, y_test, winner):
        path = OUTPUT_DIR / "natijalar_xulosa.txt"
        with open(path, 'w', encoding='utf-8') as f:
            f.write("=" * 65 + "\n")
            f.write("  FRAUD DETECTION TAHLILI NATIJALARI — VARIANT 4\n")
            f.write(f"  Sana: {datetime.now():%Y-%m-%d %H:%M:%S}\n")
            f.write("=" * 65 + "\n\n")
            f.write(f"Dataset: {len(self.df):,} tranzaksiya  |  "
                    f"Fraud: {self.df['Class'].sum():,} ta\n\n")
            f.write("MODEL REYTINGI (ROC-AUC):\n")
            f.write("-" * 40 + "\n")
            ranked = sorted(self.all_metrics.items(),
                            key=lambda x: x[1]['roc_auc'], reverse=True)
            for i, (n, m) in enumerate(ranked, 1):
                f.write(f"  {i}. {n:<22} AUC: {m['roc_auc']:.4f}  "
                        f"F1: {m['f1']:.4f}  "
                        f"Recall: {m['recall']:.4f}\n")
            f.write(f"\nG'OLIB: {winner}\n")
            f.write("=" * 65 + "\n")



    def _open_real_test(self):
        """Tranzaksiya simulatsiya oynasini ochadi"""
        if not self.trained_models:
            messagebox.showwarning("Xatolik", "Avval modellarni o'rgatib oling!")
            return
        RealTestWindow(self.root, self)

# ══════════════════════════════════════════════════════
#  REAL TEST OYNASI
# ══════════════════════════════════════════════════════
class RealTestWindow:
    """
    Foydalanuvchi tranzaksiya ma'lumotlarini kiritadi.
    Barcha o'rgatilgan modellar birgalikda ovoz beradi.
    Natija: FRAUD yoki NORMAL — batafsil tushuntirish bilan.
    """
    def __init__(self, parent, app):
        self.app = app   # FraudDetectionApp reference

        self.win = tk.Toplevel(parent)
        self.win.title("🧪  Real Test — Tranzaksiya Simulatsiyasi")
        self.win.configure(bg=BG_DARK)
        self.win.geometry("1000x700")
        self.win.resizable(True, True)

        self._build_ui()
        self._fill_random_normal()   # boshlanganda normal namuna bilan to'ldiradi

    def _build_ui(self):
        # ── SARLAVHA ──────────────────────────────────
        hdr = tk.Frame(self.win, bg="#1c2128", height=55)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(hdr,
                 text="🧪  Tranzaksiya Simulatsiyasi — 5 Model Birgalikda Tekshiradi",
                 font=("Helvetica", 13, "bold"),
                 bg="#1c2128", fg=TEXT_WHITE).pack(side="left", padx=18, pady=12)

        # ── ASOSIY ────────────────────────────────────
        main = tk.Frame(self.win, bg=BG_DARK)
        main.pack(fill="both", expand=True, padx=12, pady=8)

        left = tk.Frame(main, bg=BG_DARK, width=380)
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)

        right = tk.Frame(main, bg=BG_DARK)
        right.pack(side="left", fill="both", expand=True)

        self._build_input(left)
        self._build_result(right)

    def _build_input(self, parent):
        """Chap panel: ma'lumot kiritish"""

        # Tezkor to'ldirish
        qf = tk.Frame(parent, bg=BG_CARD,
                      highlightbackground=BG_BORDER, highlightthickness=1)
        qf.pack(fill="x", pady=(0, 8))
        tk.Label(qf, text="⚡  TEZKOR TO'LDIRISH",
                 font=("Helvetica", 9, "bold"),
                 bg=BG_CARD, fg=ACCENT_BLUE).pack(anchor="w", padx=12, pady=(8,4))
        bf = tk.Frame(qf, bg=BG_CARD)
        bf.pack(fill="x", padx=12, pady=(0,10))

        tk.Button(bf, text="✅  Normal Namuna",
                  font=("Helvetica", 9, "bold"),
                  bg=ACCENT_BLUE, fg=TEXT_WHITE,
                  relief="flat", cursor="hand2",
                  command=self._fill_random_normal,
                  pady=5).pack(side="left", fill="x", expand=True, padx=(0,4))

        tk.Button(bf, text="🚨  Fraud Namuna",
                  font=("Helvetica", 9, "bold"),
                  bg=ACCENT_RED, fg=TEXT_WHITE,
                  relief="flat", cursor="hand2",
                  command=self._fill_random_fraud,
                  pady=5).pack(side="left", fill="x", expand=True)

        # Asosiy maydonlar
        ff = tk.Frame(parent, bg=BG_CARD,
                      highlightbackground=BG_BORDER, highlightthickness=1)
        ff.pack(fill="both", expand=True, pady=(0, 8))
        tk.Label(ff, text="📝  TRANZAKSIYA MA'LUMOTLARI",
                 font=("Helvetica", 9, "bold"),
                 bg=BG_CARD, fg=ACCENT_BLUE).pack(anchor="w", padx=12, pady=(8,4))

        canvas = tk.Canvas(ff, bg=BG_CARD, highlightthickness=0)
        scrollbar = tk.Scrollbar(ff, orient="vertical",
                                 command=canvas.yview,
                                 bg=BG_CARD, troughcolor=BG_DARK)
        self.fields_frame = tk.Frame(canvas, bg=BG_CARD)
        self.fields_frame.bind("<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.fields_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True, padx=8, pady=(0,8))

        # Input maydonlari
        self.entries = {}
        fields = [
            ("Time",   "Vaqt (soniya)",         "0",    "#8b949e"),
            ("Amount", "To'lov miqdori ($)",     "50.0", "#8b949e"),
        ] + [(f"V{i}", f"V{i} (PCA belgi)",    "0.0",  "#8b949e") for i in range(1, 29)]

        for fname, label, default, color in fields:
            row = tk.Frame(self.fields_frame, bg=BG_CARD)
            row.pack(fill="x", pady=2, padx=4)

            tk.Label(row, text=f"{fname}:",
                     font=("Courier", 9, "bold"),
                     bg=BG_CARD, fg=ACCENT_BLUE,
                     width=8, anchor="w").pack(side="left")
            tk.Label(row, text=label,
                     font=("Helvetica", 8),
                     bg=BG_CARD, fg=TEXT_MUTED,
                     width=20, anchor="w").pack(side="left")

            entry = tk.Entry(row,
                             font=("Courier", 9),
                             bg=BG_DARK, fg=TEXT_MAIN,
                             insertbackground=TEXT_WHITE,
                             relief="flat",
                             highlightbackground=BG_BORDER,
                             highlightthickness=1,
                             width=14)
            entry.insert(0, default)
            entry.pack(side="right", padx=(0, 4))
            self.entries[fname] = entry

        # Tekshirish tugmasi
        tk.Button(parent,
                  text="🔍  TEKSHIRISH — 5 MODEL OVOZ BERSIN!",
                  font=("Helvetica", 11, "bold"),
                  bg=ACCENT_GREEN, fg=TEXT_WHITE,
                  relief="flat", cursor="hand2",
                  command=self._predict,
                  pady=12).pack(fill="x")

    def _build_result(self, parent):
        """O'ng panel: natija ko'rsatish"""

        # Asosiy natija banner
        self.banner_frame = tk.Frame(parent, bg=BG_CARD,
                                     highlightbackground=BG_BORDER,
                                     highlightthickness=2,
                                     height=120)
        self.banner_frame.pack(fill="x", pady=(0, 8))
        self.banner_frame.pack_propagate(False)

        self.verdict_label = tk.Label(
            self.banner_frame,
            text="⬆️  Ma'lumot kiriting va TEKSHIRISH tugmasini bosing",
            font=("Helvetica", 13, "bold"),
            bg=BG_CARD, fg=TEXT_MUTED,
            wraplength=560, justify="center"
        )
        self.verdict_label.pack(expand=True)

        # Modellar ovoz paneli
        vf = tk.Frame(parent, bg=BG_CARD,
                      highlightbackground=BG_BORDER, highlightthickness=1)
        vf.pack(fill="x", pady=(0, 8))
        tk.Label(vf, text="🗳️  MODELLAR OVOZI",
                 font=("Helvetica", 9, "bold"),
                 bg=BG_CARD, fg=ACCENT_BLUE).pack(anchor="w", padx=12, pady=(8,4))

        self.votes_frame = tk.Frame(vf, bg=BG_CARD)
        self.votes_frame.pack(fill="x", padx=12, pady=(0, 10))

        self.vote_labels = {}
        for name, color in MODEL_COLORS.items():
            if name not in self.app.trained_models:
                continue
            row = tk.Frame(self.votes_frame, bg=BG_CARD)
            row.pack(fill="x", pady=3)

            tk.Label(row, text="●", fg=color,
                     bg=BG_CARD, font=("Helvetica", 11)).pack(side="left")
            tk.Label(row, text=f"{name}:",
                     font=("Helvetica", 9, "bold"),
                     bg=BG_CARD, fg=TEXT_MAIN,
                     width=20, anchor="w").pack(side="left")

            verdict_lbl = tk.Label(row, text="—",
                                   font=("Helvetica", 9, "bold"),
                                   bg=BG_CARD, fg=TEXT_MUTED,
                                   width=10)
            verdict_lbl.pack(side="left")

            prob_lbl = tk.Label(row, text="",
                                font=("Courier", 9),
                                bg=BG_CARD, fg=TEXT_MUTED)
            prob_lbl.pack(side="left", padx=(8, 0))

            # Progress bar ehtimollik uchun
            prob_bar = ttk.Progressbar(row, maximum=100,
                                       mode='determinate',
                                       length=150)
            prob_bar.pack(side="right", padx=(0, 8))

            self.vote_labels[name] = (verdict_lbl, prob_lbl, prob_bar)

        # Batafsil tushuntirish
        ef = tk.Frame(parent, bg=BG_CARD,
                      highlightbackground=BG_BORDER, highlightthickness=1)
        ef.pack(fill="both", expand=True)
        tk.Label(ef, text="💡  TUSHUNTIRISH",
                 font=("Helvetica", 9, "bold"),
                 bg=BG_CARD, fg=ACCENT_BLUE).pack(anchor="w", padx=12, pady=(8,4))

        ec = tk.Frame(ef, bg=BG_DARK)
        ec.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        self.explain_text = tk.Text(ec,
                                    font=("Courier", 9),
                                    bg=BG_DARK, fg=TEXT_MAIN,
                                    relief="flat", wrap="word",
                                    state="disabled",
                                    padx=8, pady=8)
        esb = tk.Scrollbar(ec, command=self.explain_text.yview,
                           bg=BG_CARD, troughcolor=BG_DARK)
        self.explain_text.configure(yscrollcommand=esb.set)
        esb.pack(side="right", fill="y")
        self.explain_text.pack(fill="both", expand=True)

        for tag, fg, font in [
            ("header",  ACCENT_BLUE,  ("Courier", 9, "bold")),
            ("success", ACCENT_GREEN, ("Courier", 9, "bold")),
            ("danger",  ACCENT_RED,   ("Courier", 9, "bold")),
            ("data",    "#a5d6ff",    ("Courier", 9)),
            ("normal",  TEXT_MAIN,    ("Courier", 9)),
            ("muted",   TEXT_MUTED,   ("Courier", 9)),
        ]:
            self.explain_text.tag_config(tag, foreground=fg, font=font)

    # ─────────────────── NAMUNA TO'LDIRISH ───────────────
    def _fill_random_normal(self):
        """Datasetdan tasodifiy normal tranzaksiya oladi"""
        df = self.app.df
        normal = df[df['Class'] == 0].sample(1, random_state=int(time.time()) % 1000)
        self._fill_from_row(normal.iloc[0])

    def _fill_random_fraud(self):
        """Datasetdan tasodifiy fraud tranzaksiya oladi"""
        df = self.app.df
        fraud = df[df['Class'] == 1].sample(1, random_state=int(time.time()) % 500)
        self._fill_from_row(fraud.iloc[0])

    def _fill_from_row(self, row):
        """DataFrame qatoridan entry maydonlarini to'ldiradi"""
        for fname, entry in self.entries.items():
            entry.delete(0, "end")
            val = row.get(fname, 0.0)
            entry.insert(0, f"{val:.6f}" if fname not in ['Time'] else f"{val:.0f}")

    # ─────────────────── BASHORAT ────────────────────────
    def _predict(self):
        """Barcha modellar bilan bashorat qiladi va natijani ko'rsatadi"""
        # Ma'lumotlarni o'qish
        try:
            values = {}
            for fname, entry in self.entries.items():
                val = entry.get().strip()
                values[fname] = float(val)
        except ValueError as e:
            messagebox.showerror("Xatolik", f"Noto'g'ri qiymat: {e}")
            return

        # DataFrame yaratish — feature_cols tartibida
        row_data = {col: [values.get(col, 0.0)]
                    for col in self.app.feature_cols}
        X_input = pd.DataFrame(row_data)

        # Scaler qo'llash
        if self.app.scaler_time:
            X_input['Time']   = self.app.scaler_time.transform(X_input[['Time']])
        if self.app.scaler_amount:
            X_input['Amount'] = self.app.scaler_amount.transform(X_input[['Amount']])

        # Har model ovoz beradi
        votes_fraud  = 0
        votes_normal = 0
        results = {}

        for name, model in self.app.trained_models.items():
            pred  = model.predict(X_input)[0]
            proba = model.predict_proba(X_input)[0][1]
            results[name] = {'pred': pred, 'proba': proba}
            if pred == 1:
                votes_fraud += 1
            else:
                votes_normal += 1

        # Yakuniy qaror: ko'pchilik ovozi
        is_fraud    = votes_fraud > votes_normal
        total_votes = len(results)

        # Winner model bashorati
        winner = self.app.winner_name
        winner_proba = results.get(winner, {}).get('proba', 0.5) if winner else 0.5

        # UI yangilash
        self._update_banner(is_fraud, votes_fraud, votes_normal,
                            total_votes, winner_proba)
        self._update_votes(results)
        self._update_explanation(is_fraud, votes_fraud, votes_normal,
                                 results, values, winner, winner_proba)

    def _update_banner(self, is_fraud, vf, vn, total, winner_proba):
        """Yuqori banner natijasini ko'rsatadi"""
        if is_fraud:
            bg    = "#3d0000"
            border= ACCENT_RED
            text  = f"🚨  FIRIBGARLIK ANIQLANDI!\n{vf}/{total} model FRAUD dedi  |  Ehtimollik: {winner_proba*100:.1f}%"
            fg    = ACCENT_RED
        else:
            bg    = "#003d1a"
            border= ACCENT_GREEN
            text  = f"✅  NORMAL TRANZAKSIYA\n{vn}/{total} model NORMAL dedi  |  Fraud ehtimoli: {winner_proba*100:.1f}%"
            fg    = ACCENT_GREEN

        self.banner_frame.configure(bg=bg,
                                    highlightbackground=border)
        self.verdict_label.configure(text=text, fg=fg, bg=bg)

    def _update_votes(self, results):
        """Har model uchun ovoz va ehtimollikni ko'rsatadi"""
        style = ttk.Style()
        style.configure("Fraud.Horizontal.TProgressbar",
                         troughcolor=BG_DARK,
                         background=ACCENT_RED, thickness=8)
        style.configure("Normal.Horizontal.TProgressbar",
                         troughcolor=BG_DARK,
                         background=ACCENT_GREEN, thickness=8)

        for name, res in results.items():
            if name not in self.vote_labels:
                continue
            verdict_lbl, prob_lbl, prob_bar = self.vote_labels[name]
            pred  = res['pred']
            proba = res['proba']

            if pred == 1:
                verdict_lbl.config(text="🚨 FRAUD",  fg=ACCENT_RED)
                prob_bar.configure(style="Fraud.Horizontal.TProgressbar")
            else:
                verdict_lbl.config(text="✅ NORMAL", fg=ACCENT_GREEN)
                prob_bar.configure(style="Normal.Horizontal.TProgressbar")

            prob_lbl.config(text=f"P={proba:.3f}",
                            fg=ACCENT_RED if proba > 0.5 else ACCENT_GREEN)
            prob_bar['value'] = proba * 100

    def _update_explanation(self, is_fraud, vf, vn, results,
                            values, winner, winner_proba):
        """Batafsil tushuntirish yozadi"""
        self.explain_text.configure(state="normal")
        self.explain_text.delete("1.0", "end")

        def w(text, tag="normal"):
            self.explain_text.insert("end", text + "\n", tag)

        ts = datetime.now().strftime("%H:%M:%S")
        w(f"[{ts}] TEKSHIRUV NATIJALARI", "header")
        w("─" * 55, "muted")

        # Kiritilgan ma'lumotlar
        w("\n📥  KIRITILGAN MA'LUMOTLAR:", "header")
        w(f"   Time   : {values.get('Time', 0):.0f} soniya  "
          f"(~{values.get('Time', 0)/3600:.1f} soat o'tgan)", "data")
        w(f"   Amount : ${values.get('Amount', 0):.2f}", "data")
        v_vals = [f"V{i}={values.get(f'V{i}',0):.3f}" for i in range(1, 6)]
        w(f"   {', '.join(v_vals)} ...", "data")

        # Modellar ovozi
        w("\n🗳️  MODELLAR OVOZI:", "header")
        for name, res in results.items():
            pred  = res['pred']
            proba = res['proba']
            auc   = self.app.all_metrics.get(name, {}).get('roc_auc', 0)
            star  = "★ " if name == winner else "  "
            tag   = "danger" if pred == 1 else "success"
            label = "FRAUD 🚨" if pred == 1 else "NORMAL ✅"
            w(f"   {star}{name:<22} → {label}  "
              f"(P={proba:.4f}, AUC={auc:.4f})", tag)

        # Yakuniy qaror tushuntirish
        w("\n📊  YAKUNIY QAROR:", "header")
        w(f"   Ko'pchilik ovozi: {vf} FRAUD  vs  {vn} NORMAL", "data")

        if is_fraud:
            w("\n🚨  BU TRANZAKSIYA FRAUD!", "danger")
            w(f"   {winner} modeli (eng aniq, AUC="
              f"{self.app.all_metrics.get(winner,{}).get('roc_auc',0):.4f})", "data")
            w(f"   fraud ehtimolligini {winner_proba*100:.1f}% deb hisobladi.", "data")
            w("\n💡  BU NIMANI ANGLATADI?", "header")
            w(f"   Agar bu haqiqiy bank tranzaksiyasi bo'lsa,", "normal")
            w(f"   tizim uni TO'XTATIB, mijozga ogohlantirish", "normal")
            w(f"   yuborishi va qo'shimcha tasdiqlash so'rashi kerak.", "normal")
            if values.get('Amount', 0) > 500:
                w(f"\n   ⚠️  Katta miqdor (${values['Amount']:.2f}) — qo'shimcha xavf!", "danger")
        else:
            w("\n✅  BU NORMAL TRANZAKSIYA", "success")
            w(f"   {winner} modeli (eng aniq, AUC="
              f"{self.app.all_metrics.get(winner,{}).get('roc_auc',0):.4f})", "data")
            w(f"   fraud ehtimolligini faqat {winner_proba*100:.1f}% deb hisobladi.", "data")
            w("\n💡  BU NIMANI ANGLATADI?", "header")
            w(f"   Bu tranzaksiya o'tkazilishi mumkin.", "normal")
            w(f"   Bank tizimi uni xavfsiz deb belgilaydi.", "normal")
            if winner_proba > 0.3:
                w(f"\n   ⚠️  Ehtimollik {winner_proba*100:.1f}% — biroz shubhali,", "muted")
                w(f"      lekin chegara (50%) dan past.", "muted")

        w("\n" + "─" * 55, "muted")
        w("Yangi tekshirish uchun ma'lumotlarni o'zgartiring", "muted")

        self.explain_text.configure(state="disabled")
        self.explain_text.see("1.0")


# ══════════════════════════════════════════════════════
#  ISHGA TUSHIRISH
# ══════════════════════════════════════════════════════
if __name__ == "__main__":
    try:
        from PIL import Image, ImageTk
    except ImportError:
        import subprocess, sys
        subprocess.check_call([sys.executable, "-m", "pip",
                               "install", "Pillow",
                               "--break-system-packages", "-q"])
        from PIL import Image, ImageTk

    root = tk.Tk()
    app  = FraudDetectionApp(root)
    root.mainloop()
