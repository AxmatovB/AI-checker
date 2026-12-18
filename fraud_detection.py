"""
Kredit karta firibgarligini aniqlash — ishga tushirish fayli.

    python fraud_detection.py                     # grafik oyna (GUI)
    python fraud_detection.py --csv data/creditcard.csv
    python fraud_detection.py --headless          # oynasiz, terminalda
"""
import argparse
import sys

from fraud_detector.config import DEFAULT_CSV, MODEL_NAMES


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Kredit karta firibgarligini aniqlash (5 ta ML model)")
    p.add_argument("--csv", help="creditcard.csv yo'li "
                   f"(standart: {DEFAULT_CSV})")
    p.add_argument("--out", help="natijalar papkasi (standart: results/)")
    p.add_argument("--headless", action="store_true",
                   help="oynasiz rejim: tahlilni terminalda bajaradi")
    p.add_argument("--models", nargs="+", choices=MODEL_NAMES,
                   metavar="MODEL", help="faqat shu modellar (headless)")
    p.add_argument("--no-smote", action="store_true",
                   help="SMOTE ishlatmaslik (headless)")
    p.add_argument("--test-size", type=float, default=0.2,
                   help="test ulushi, masalan 0.2 (headless)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    csv = args.csv or (str(DEFAULT_CSV) if DEFAULT_CSV.exists() else None)

    if args.headless:
        if not csv:
            sys.exit("creditcard.csv topilmadi. --csv bilan yo'lini bering "
                     "yoki faylni data/ papkasiga qo'ying.")
        from fraud_detector.cli import run_analysis
        run_analysis(csv, out_dir=args.out, models=args.models,
                     use_smote=not args.no_smote, test_size=args.test_size)
        return

    try:
        import tkinter as tk
    except ImportError:
        sys.exit("tkinter topilmadi. Linux: sudo apt-get install python3-tk, "
                 "macOS: brew install python-tk. Yoki --headless rejimidan foydalaning.")
    from fraud_detector.gui.app import FraudDetectionApp

    root = tk.Tk()
    FraudDetectionApp(root, out_dir=args.out, csv_path=csv)
    root.mainloop()


if __name__ == "__main__":
    main()
