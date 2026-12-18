"""Grafik oynasiz (headless) tahlil: hamma qadamlarni terminalda bajaradi.

Misol:
    python fraud_detection.py --headless --csv data/creditcard.csv
"""
import json
import time
from types import SimpleNamespace

from . import plots
from .config import MODEL_NAMES, RANDOM_STATE, get_output_dir
from .core import (
    load_csv, split_and_scale, apply_smote, get_model, evaluate, pick_winner,
)


def run_analysis(csv_path, out_dir=None, models=None, use_smote=True,
                 test_size=0.2, random_state=RANDOM_STATE, make_plots=True,
                 echo=print):
    """To'liq tahlil: o'qish → bo'lish → SMOTE → o'rgatish → baholash → grafiklar.

    Natija: SimpleNamespace(df, all_metrics, winner, out_dir, ...).
    """
    t0 = time.time()
    models = models or MODEL_NAMES
    out_dir = get_output_dir(out_dir)

    df = load_csv(csv_path)
    n_fraud = int(df["Class"].sum())
    n_normal = len(df) - n_fraud
    pct = n_fraud / len(df) * 100
    echo(f"Dataset: {len(df):,} qator, fraud: {n_fraud:,} ({pct:.3f}%)")

    res = SimpleNamespace(df=df, all_metrics={}, out_dir=out_dir,
                          smote_used=use_smote, trained_models={})

    if make_plots:
        plots.plot_01_dataset_overview(res, df, n_normal, n_fraud, pct)
        plots.plot_02_missing_distribution(res, df)
        plots.plot_03_correlation(res, df)

    X_train, X_test, y_train, y_test, scalers = split_and_scale(
        df, test_size=test_size, random_state=random_state)
    res.scalers = scalers
    echo(f"Train: {len(X_train):,} (fraud {int(y_train.sum())}), "
         f"Test: {len(X_test):,} (fraud {int(y_test.sum())})")

    if use_smote:
        X_fit, y_fit = apply_smote(X_train, y_train, random_state=random_state)
        echo(f"SMOTE: train {len(X_train):,} → {len(X_fit):,} qator")
        if make_plots:
            plots.plot_04_smote(res, X_train, y_train, X_fit, y_fit)
    else:
        X_fit, y_fit = X_train, y_train

    preds, probas = {}, {}
    for name in models:
        t = time.time()
        model = get_model(name, y_fit, random_state=random_state)
        model.fit(X_fit, y_fit)
        pred, proba, m = evaluate(model, X_test, y_test)
        m["train_seconds"] = round(time.time() - t, 1)
        preds[name], probas[name] = pred, proba
        res.all_metrics[name] = m
        res.trained_models[name] = model
        echo(f"{name:<20} ROC-AUC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}  "
             f"F1={m['f1']:.4f}  P={m['precision']:.4f}  R={m['recall']:.4f}  "
             f"({m['train_seconds']} s)")

    winner = pick_winner(res.all_metrics)
    res.winner = winner
    echo(f"G'olib (ROC-AUC): {winner}")

    if make_plots:
        for fn in (plots.plot_05_comparison, plots.plot_06_roc, plots.plot_07_cm,
                   plots.plot_08_importance, plots.plot_09_winner_deep,
                   plots.plot_10_summary):
            fn(res, y_test, preds, probas, winner)
    plots.save_summary_txt(res, y_test, winner)

    summary = {
        "rows": len(df), "fraud": n_fraud,
        "test_rows": int(len(y_test)), "test_fraud": int(y_test.sum()),
        "test_size": test_size, "smote": use_smote,
        "random_state": random_state, "threshold": 0.5, "winner": winner,
        "models": {n: {k: (round(float(v), 4) if k != "train_seconds" else v)
                       for k, v in m.items() if k != "model_obj"}
                   for n, m in res.all_metrics.items()},
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    echo(f"Natijalar: {out_dir}  ({time.time() - t0:.0f} s)")
    return res
