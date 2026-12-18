"""Real Test oynasi: bitta tranzaksiyani barcha o'rgatilgan modellar tekshiradi."""
import tkinter as tk
from datetime import datetime
from tkinter import ttk, messagebox

import pandas as pd

from ..config import (
    BG_DARK, BG_CARD, BG_BORDER, ACCENT_BLUE, ACCENT_GREEN, ACCENT_RED,
    TEXT_MAIN, TEXT_MUTED, TEXT_WHITE, MODEL_COLORS,
)
from ..core import scale_input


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
    def _test_rows(self):
        """Faqat TEST to'plamidagi qatorlar — modellar ularni o'rgatishda ko'rmagan"""
        df = self.app.df
        if self.app.test_index is not None:
            return df.loc[self.app.test_index]
        return df

    def _fill_random_normal(self):
        """Test to'plamidan tasodifiy normal tranzaksiya oladi"""
        df = self._test_rows()
        self._fill_from_row(df[df['Class'] == 0].sample(1).iloc[0])

    def _fill_random_fraud(self):
        """Test to'plamidan tasodifiy fraud tranzaksiya oladi"""
        df = self._test_rows()
        self._fill_from_row(df[df['Class'] == 1].sample(1).iloc[0])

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

        # Scaler qo'llash (o'rgatishdagi bilan bir xil)
        X_input = scale_input(X_input, self.app.scalers)

        # Har model ovoz beradi
        votes_fraud  = 0
        votes_normal = 0
        results = {}

        for name, model in self.app.trained_models.items():
            pred  = int(model.predict(X_input)[0])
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
