"""Saqlangan grafiklarni ko'rsatuvchi galereya oynasi."""
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageTk

from ..config import (
    BG_DARK, BG_CARD, BG_BORDER, ACCENT_BLUE, ACCENT_GREEN, ACCENT_RED,
    ACCENT_YELL, TEXT_MAIN, TEXT_MUTED, TEXT_WHITE,
)
from ..plots import PLOT_FILES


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

    def __init__(self, parent, out_dir):
        self.parent = parent
        self.out_dir = Path(out_dir)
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
        """Natijalar papkasidan shu dastur yaratgan PNG rasmlarni yuklaydi"""
        for name in PLOT_FILES:
            path = self.out_dir / name
            if not path.exists():
                continue
            try:
                with Image.open(path) as im:
                    self.images.append(im.copy())   # faylni ochiq qoldirmaslik
                self.filenames.append(name)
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
        resized = img.resize((max(nw,1), max(nh,1)), Image.Resampling.LANCZOS)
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
        resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
        tk_img = ImageTk.PhotoImage(resized)

        lbl = tk.Label(fs, image=tk_img, bg="black")
        lbl.image = tk_img
        lbl.pack(expand=True)

        tk.Button(fs, text="✕  Yopish", font=("Helvetica", 10),
                  bg=ACCENT_RED, fg=TEXT_WHITE, relief="flat",
                  command=fs.destroy, cursor="hand2",
                  pady=6, padx=20).pack(pady=8)

