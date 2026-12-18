"""Tahlil grafiklari (01–10) va matnli xulosa.

Har bir funksiya `res` obyektini oladi. Unda quyidagi atributlar bo'lishi kerak:
  res.df          — to'liq DataFrame
  res.all_metrics — {model_nomi: metrikalar lug'ati}
  res.out_dir     — natijalar papkasi
  res.smote_used  — SMOTE ishlatilganmi (bool)
"""
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import (
    confusion_matrix, roc_curve, precision_recall_curve,
    f1_score, precision_score, recall_score,
)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns

from .config import (
    BG_DARK, BG_CARD, BG_BORDER, ACCENT_BLUE, ACCENT_GREEN, ACCENT_RED,
    ACCENT_YELL, TEXT_MAIN, TEXT_MUTED, TEXT_WHITE, MODEL_COLORS,
)

# Galereya va CLI shu ro'yxatdan foydalanadi
PLOT_FILES = [
    "01_dataset_overview.png",
    "02_missing_and_distribution.png",
    "03_correlation_heatmap.png",
    "04_smote_comparison.png",
    "05_all_models_comparison.png",
    "06_roc_curves.png",
    "07_confusion_matrices.png",
    "08_feature_importance.png",
    "09_winner_model_deep.png",
    "10_final_summary.png",
]


def _save_fig(res, fname):
    plt.savefig(Path(res.out_dir) / fname, dpi=150,
                bbox_inches='tight', facecolor=BG_DARK)
    plt.close('all')

def plot_01_dataset_overview(res, df, n_normal, n_fraud, pct):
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
    bp = ax.boxplot(data_bp, tick_labels=['Normal', 'Fraud'],
                    patch_artist=True,
                    medianprops=dict(color=TEXT_WHITE, linewidth=2))
    bp['boxes'][0].set_facecolor(ACCENT_BLUE + '88')
    bp['boxes'][1].set_facecolor(ACCENT_RED + '88')
    ax.set_title("Amount Boxplot (0–$500)", fontweight='bold')
    ax.set_ylabel("Amount ($)")

    plt.tight_layout()
    _save_fig(res, "01_dataset_overview.png")

def plot_02_missing_distribution(res, df):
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
        ax0.set_title("Missing Values\n✓ Hech qanday yo'q!", fontweight='bold')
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

    _save_fig(res, "02_missing_and_distribution.png")

def plot_03_correlation(res, df):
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
    _save_fig(res, "03_correlation_heatmap.png")

def plot_04_smote(res, X_before, y_before, X_after, y_after):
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
    _save_fig(res, "04_smote_comparison.png")

def plot_05_comparison(res, y_test, preds, probas, winner):
    names = list(res.all_metrics.keys())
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
        vals = [res.all_metrics[name][k] for k in metrics_keys]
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
    ranked = sorted(res.all_metrics.items(),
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
        medal = "★ " if name == winner else ""
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                f'{medal}{val:.4f}', va='center', fontsize=10,
                color=ACCENT_GREEN if name == winner else TEXT_MAIN,
                fontweight='bold' if name == winner else 'normal')

    plt.tight_layout()
    _save_fig(res, "05_all_models_comparison.png")

def plot_06_roc(res, y_test, preds, probas, winner):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("ROC va Precision-Recall Egri Chiziqlari",
                 fontsize=13, fontweight='bold')

    # ROC
    ax = axes[0]
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.4, label='Tasodifiy (AUC=0.5)')
    for name, proba in probas.items():
        auc = res.all_metrics[name]['roc_auc']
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
    _save_fig(res, "06_roc_curves.png")

def plot_07_cm(res, y_test, preds, probas, winner):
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
        auc = res.all_metrics[name]['roc_auc']
        caught = cm[1, 1]
        total  = cm[1, 0] + cm[1, 1]
        star   = "★ G'OLIB" if name == winner else ""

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
    _save_fig(res, "07_confusion_matrices.png")

def plot_08_importance(res, y_test, preds, probas, winner):
    tree_models = {n: res.all_metrics[n]['model_obj']
                   for n in ['Random Forest', 'XGBoost', 'LightGBM']
                   if n in res.all_metrics}
    if not tree_models:
        return

    n = len(tree_models)
    fig, axes = plt.subplots(1, n, figsize=(8*n, 8))
    if n == 1:
        axes = [axes]
    fig.suptitle("Feature Importance — Eng Muhim Belgilar",
                 fontsize=13, fontweight='bold')

    feature_names = res.df.drop('Class', axis=1).columns.tolist()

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
    _save_fig(res, "08_feature_importance.png")

def plot_09_winner_deep(res, y_test, preds, probas, winner):
    if winner not in probas:
        return
    proba = probas[winner]
    pred  = preds[winner]
    m     = res.all_metrics[winner]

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
        ['ROC-AUC',   f"{m['roc_auc']:.4f}",   "A'lo" if m['roc_auc'] > 0.95 else "Yaxshi"],
        ['F1-Score',  f"{m['f1']:.4f}",         "A'lo" if m['f1'] > 0.8 else "Yaxshi"],
        ['Precision', f"{m['precision']:.4f}",  "A'lo" if m['precision'] > 0.9 else "Yaxshi"],
        ['Recall',    f"{m['recall']:.4f}",     "A'lo" if m['recall'] > 0.8 else "Yaxshi"],
        ['Accuracy',  f"{m['accuracy']:.4f}",   "A'lo" if m['accuracy'] > 0.99 else "Yaxshi"],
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

    _save_fig(res, "09_winner_model_deep.png")

def plot_10_summary(res, y_test, preds, probas, winner):
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle("YAKUNIY XULOSA — Fraud Detection Tahlili",
                 fontsize=15, fontweight='bold')
    gs = gridspec.GridSpec(2, 3, figure=fig,
                           hspace=0.45, wspace=0.35)

    # 1) Reyting
    ax1 = fig.add_subplot(gs[0, 0])
    ranked = sorted(res.all_metrics.items(),
                    key=lambda x: x[1]['roc_auc'], reverse=True)
    rnames = [f"{'★ ' if n==winner else ''}{n}" for n, _ in ranked]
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
    mnames = list(res.all_metrics.keys())
    mk_keys = ['roc_auc', 'f1', 'precision', 'recall']
    mk_lbls = ['ROC-AUC', 'F1', 'Precision', 'Recall']
    x = np.arange(len(mk_lbls))
    w = 0.8 / len(mnames)
    for i, name in enumerate(mnames):
        vals = [res.all_metrics[name][k] for k in mk_keys]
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
    ax3.set_ylim(0, total_f * 1.3)
    ax3.legend(fontsize=9, loc='upper right')
    for bar, val in zip(bars3, c_vals):
        ax3.text(bar.get_x()+bar.get_width()/2,
                 bar.get_height()+0.5,
                 f'{val}\n({val/total_f*100:.0f}%)',
                 ha='center', fontsize=9, fontweight='bold')

    # 4) Xulosa matni
    ax4 = fig.add_subplot(gs[1, :])
    ax4.axis('off')
    w_m = res.all_metrics[winner]
    imb_txt = ("SMOTE (faqat train to'plamiga)" if getattr(res, 'smote_used', False)
               else "SMOTE ishlatilmadi (class weight)")
    summary = (
        f"TAHLIL XULOSASI\n\n"
        f"Dataset: {len(res.df):,} ta tranzaksiya  |  "
        f"Fraud: {res.df['Class'].sum():,} ta ({res.df['Class'].mean()*100:.3f}%)\n\n"
        f"Qo'llanilgan modellar: {', '.join(res.all_metrics.keys())}\n"
        f"Imbalance yechimi: {imb_txt}\n\n"
        f"G'OLIB MODEL: {winner}\n"
        f"  ROC-AUC = {w_m['roc_auc']:.4f}  |  "
        f"F1 = {w_m['f1']:.4f}  |  "
        f"Precision = {w_m['precision']:.4f}  |  "
        f"Recall = {w_m['recall']:.4f}\n\n"
        f"AMALIY XULOSA (test to'plamida, threshold=0.5): {winner} modeli "
        f"100 ta frauddan ~{w_m['recall']*100:.0f} tasini aniqladi.\n"
        f"'Fraud' degan har 100 ta ogohlantirishdan ~{w_m['precision']*100:.0f} tasi haqiqiy fraud bo'ldi."
    )
    ax4.text(0.05, 0.95, summary,
             transform=ax4.transAxes,
             fontsize=11, verticalalignment='top',
             color=TEXT_MAIN,
             bbox=dict(boxstyle='round,pad=0.8',
                       facecolor=BG_CARD,
                       edgecolor=ACCENT_BLUE,
                       alpha=0.9))

    _save_fig(res, "10_final_summary.png")

def save_summary_txt(res, y_test, winner):
    """Barcha natijalarni natijalar_xulosa.txt fayliga yozadi."""
    path = Path(res.out_dir) / "natijalar_xulosa.txt"
    n_test = len(y_test)
    n_test_fraud = int(np.asarray(y_test).sum())
    with open(path, 'w', encoding='utf-8') as f:
        f.write("=" * 78 + "\n")
        f.write("  FRAUD DETECTION TAHLILI NATIJALARI\n")
        f.write(f"  Sana: {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write("=" * 78 + "\n\n")
        f.write(f"Dataset   : {len(res.df):,} tranzaksiya  |  "
                f"Fraud: {int(res.df['Class'].sum()):,} ta\n")
        f.write(f"Test      : {n_test:,} tranzaksiya  |  Fraud: {n_test_fraud:,} ta\n")
        smote_txt = "ha (faqat train)" if getattr(res, 'smote_used', False) else "yo'q"
        f.write(f"SMOTE     : {smote_txt}\n")
        f.write("Threshold : 0.5\n\n")
        f.write("MODEL REYTINGI (ROC-AUC bo'yicha):\n")
        f.write("-" * 78 + "\n")
        f.write(f"  {'#':<3}{'Model':<22}{'ROC-AUC':>9}{'PR-AUC':>9}{'F1':>8}"
                f"{'Precision':>11}{'Recall':>8}{'Accuracy':>10}\n")
        ranked = sorted(res.all_metrics.items(),
                        key=lambda x: x[1]['roc_auc'], reverse=True)
        for i, (n, m) in enumerate(ranked, 1):
            f.write(f"  {i:<3}{n:<22}{m['roc_auc']:>9.4f}{m.get('pr_auc', float('nan')):>9.4f}"
                    f"{m['f1']:>8.4f}{m['precision']:>11.4f}{m['recall']:>8.4f}"
                    f"{m['accuracy']:>10.4f}\n")
        f.write(f"\nG'OLIB: {winner}\n")
        f.write("=" * 78 + "\n")
    return path
