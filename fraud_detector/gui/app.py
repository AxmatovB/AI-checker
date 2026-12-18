"""Asosiy oyna: fayl tanlash, modellarni o'rgatish va natijalarni ko'rsatish."""
import os
import queue
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from tkinter import ttk, filedialog, messagebox

from sklearn.metrics import confusion_matrix

from .. import plots
from ..config import (
    BG_DARK, BG_CARD, BG_BORDER, ACCENT_BLUE, ACCENT_GREEN, ACCENT_RED,
    ACCENT_YELL, ACCENT_PURP, TEXT_MAIN, TEXT_MUTED, TEXT_WHITE,
    RANDOM_STATE, get_output_dir,
)
from ..core import (
    load_csv, split_and_scale, apply_smote, get_model, evaluate, pick_winner,
)
from ..plots import PLOT_FILES
from .gallery import GalleryWindow
from .real_test import RealTestWindow


class FraudDetectionApp:
    def __init__(self, root, out_dir=None, csv_path=None):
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
        self.scalers        = {}   # {'Time': StandardScaler, 'Amount': StandardScaler}
        self.winner_name    = None
        self.feature_cols   = None
        self.test_index     = None # test to'plamidagi qatorlar (Real Test uchun)
        self.smote_used     = False
        self.out_dir        = get_output_dir(out_dir)

        # Tkinter faqat asosiy oqimdan (main thread) yangilanishi kerak.
        # Fon oqimidagi tahlil UI o'zgarishlarini shu navbatga qo'yadi.
        self._ui_queue = queue.Queue()

        self._build_ui()
        self.root.after(50, self._drain_ui_queue)
        if csv_path:
            self._use_csv(str(csv_path))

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
        tk.Label(c5, text=str(self.out_dir), wraplength=300, justify="left",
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
    def _in_main_thread(self):
        return threading.current_thread() is threading.main_thread()

    def _drain_ui_queue(self):
        """Navbatdagi UI o'zgarishlarini asosiy oqimda bajaradi."""
        try:
            while True:
                fn, args = self._ui_queue.get_nowait()
                fn(*args)
        except queue.Empty:
            pass
        self.root.after(50, self._drain_ui_queue)

    def _ui(self, fn, *args):
        if self._in_main_thread():
            fn(*args)
        else:
            self._ui_queue.put((fn, args))

    def log(self, msg, tag="info"):
        self._ui(self._log, msg, tag)

    def _log(self, msg, tag="info"):
        self.log_text.configure(state="normal")
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert("end", f"[{ts}] ", "info")
        self.log_text.insert("end", msg + "\n", tag)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def sep(self):
        self.log("─" * 62, "header")

    def _clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def pause(self, s=1.0):
        time.sleep(s)

    def _set_step(self, num, state):
        self._ui(self._set_step_ui, num, state)

    def _set_step_ui(self, num, state):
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
        self._ui(self._set_progress_ui, pct, msg)

    def _set_progress_ui(self, pct, msg=""):
        self.progress_var.set(pct)
        if msg:
            self.prog_lbl.config(text=msg)

    def _select_file(self):
        path = filedialog.askopenfilename(
            title="creditcard.csv tanlang",
            filetypes=[("CSV", "*.csv"), ("Barchasi", "*.*")])
        if path:
            self._use_csv(path)

    def _use_csv(self, path):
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
        GalleryWindow(self.root, self.out_dir)

    def _open_folder(self):
        import subprocess
        try:
            if sys.platform == "win32":
                os.startfile(str(self.out_dir))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(self.out_dir)])
            else:
                subprocess.Popen(["xdg-open", str(self.out_dir)])
        except Exception:
            messagebox.showinfo("Papka", str(self.out_dir))

    def _start(self):
        active = [n for n, v in self.model_vars.items() if v.get()]
        if not active:
            messagebox.showwarning("Xatolik", "Kamida 1 ta model tanlang!")
            return
        self.is_running = True
        # Oldingi tahlil natijalarini tozalash (aks holda eski modellar qolib ketadi)
        self.all_metrics = {}
        self.trained_models = {}
        self.winner_name = None
        self.test_btn.config(state="disabled")
        for name in PLOT_FILES:
            (self.out_dir / name).unlink(missing_ok=True)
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

            df = load_csv(self.csv_path)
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
            plots.plot_01_dataset_overview(self, df, n_normal, n_fraud, pct)
            self.log(f"   ✅  01_dataset_overview.png  saqlandi", "success")
            self.pause(0.4)
            plots.plot_02_missing_distribution(self, df)
            self.log(f"   ✅  02_missing_and_distribution.png  saqlandi", "success")
            self.pause(0.4)
            plots.plot_03_correlation(self, df)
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

            rs = RANDOM_STATE
            test_pct = self.test_size_var.get() / 100
            self.feature_cols = X.columns.tolist()
            self.log(f"\n✂️   Train/Test bo'lish ({100-self.test_size_var.get()}%/{self.test_size_var.get()}%, stratified):", "warning")
            self.pause(0.5)
            X_train, X_test, y_train, y_test, self.scalers = split_and_scale(
                df, test_size=test_pct, random_state=rs)
            self.test_index = X_test.index
            self.log(f"   Train : {X_train.shape[0]:,} namuna  "
                     f"(fraud: {y_train.sum():,})", "data")
            self.pause(0.4)
            self.log(f"   Test  : {X_test.shape[0]:,} namuna  "
                     f"(fraud: {y_test.sum():,})", "data")
            self.pause(0.6)

            self.log("\n⚖️   StandardScaler — Time va Amount (faqat train'ga fit):", "warning")
            self.pause(0.5)
            for col in ('Time', 'Amount'):
                sc = self.scalers[col]
                self.log(f"   {col:7s}: o'rtacha={sc.mean_[0]:.2f}  std={sc.scale_[0]:.2f}  "
                         f"→  train: [{X_train[col].min():.3f} → {X_train[col].max():.3f}]  ✅", "data")
                self.pause(0.5)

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
                X_tr, y_tr = apply_smote(X_train, y_train, random_state=rs)
                self.smote_used = True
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
                plots.plot_04_smote(self, X_train, y_train, X_tr, y_tr)
                self.log(f"   ✅  04_smote_comparison.png  saqlandi", "success")
            else:
                X_tr, y_tr = X_train, y_train
                self.smote_used = False
                self.log("⚠️  SMOTE o'chirilgan — modellar class weight bilan o'rgatiladi", "warning")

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

                model = get_model(model_name, y_tr, random_state=rs)
                model.fit(X_tr, y_tr)
                self.pause(0.5)
                self.log(f"   ✅  O'rgatish tugadi!", "success")
                self.pause(0.4)

                self.log(f"\n🔮  Test to'plamida bashorat ({X_test.shape[0]:,} namuna)...", "warning")
                self.pause(0.5)
                pred, proba, m = evaluate(model, X_test, y_test)
                self.pause(0.4)

                all_preds[model_name]  = pred
                all_probas[model_name] = proba

                # Metrikalar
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
            winner = pick_winner(self.all_metrics)
            self.log(f"\n🏆  MODELLAR REYTINGI (ROC-AUC bo'yicha):", "header")
            self.pause(0.5)
            ranked = sorted(self.all_metrics.items(),
                            key=lambda x: x[1]['roc_auc'], reverse=True)
            medals = ["🥇", "🥈", "🥉", "4.", "5."]
            for i, (nm, m) in enumerate(ranked):
                self.log(f"   {medals[i]}  {nm:<22}  AUC: {m['roc_auc']:.4f}", "metric")
                self.pause(0.4)
            self.pause(0.5)
            self.log(f"\n   🏆  G'OLIB: {winner}  (ROC-AUC: {self.all_metrics[winner]['roc_auc']:.4f})", "success")
            self.pause(0.8)

            # Grafiklar
            graphs = [
                ("05_all_models_comparison.png", plots.plot_05_comparison),
                ("06_roc_curves.png",            plots.plot_06_roc),
                ("07_confusion_matrices.png",    plots.plot_07_cm),
                ("08_feature_importance.png",    plots.plot_08_importance),
                ("09_winner_model_deep.png",     plots.plot_09_winner_deep),
                ("10_final_summary.png",         plots.plot_10_summary),
            ]
            for fname, fn in graphs:
                self.log(f"   → {fname}  yaratilmoqda...", "data")
                self.pause(0.4)
                fn(self, y_test, all_preds, all_probas, winner)
                if (self.out_dir / fname).exists():
                    self.log(f"   ✅  {fname}  saqlandi", "success")
                else:
                    self.log(f"   –  {fname}  o'tkazib yuborildi (tanlangan modellar uchun mos emas)", "info")
                self.pause(0.3)

            plots.save_summary_txt(self, y_test, winner)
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
            n_png = sum((self.out_dir / f).exists() for f in PLOT_FILES)
            self.log(f"   Grafiklar  : {n_png} ta  ({self.out_dir})", "data")
            self.pause(0.3)
            self.log(f"   G'olib     : {winner}  🏆", "success")
            self.sep()

            self.root.after(0, self._finish, True)

        except Exception as e:
            import traceback
            self.log(f"❌  XATOLIK: {e}", "error")
            self.log(traceback.format_exc(), "error")
            self.root.after(0, self._finish, False)



    def _open_real_test(self):
        """Tranzaksiya simulatsiya oynasini ochadi"""
        if not self.trained_models:
            messagebox.showwarning("Xatolik", "Avval modellarni o'rgatib oling!")
            return
        RealTestWindow(self.root, self)
