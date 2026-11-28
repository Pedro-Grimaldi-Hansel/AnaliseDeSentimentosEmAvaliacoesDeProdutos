"""Ponto de entrada. Execute python run.py --help."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def generate_slides(required=False):
    """Usa o exportador local opcional; uma copia do Git funciona sem ele."""
    import json
    import subprocess

    root = Path(__file__).resolve().parent
    local_files = [root / "scripts/runtime_paths.json", root / "scripts/build_slides.mjs",
                   root / "scripts/export_slide_pdf.py"]
    if not all(path.is_file() for path in local_files):
        message = ("Exportador de slides local indisponivel. "
                   "A apresentacao pronta esta em docs/apresentacao.pptx e pode ser editada diretamente.")
        if required:
            raise SystemExit(message)
        print(message, flush=True)
        return
    runtime = json.loads(local_files[0].read_text("utf-8"))
    subprocess.run([runtime["node"], str(local_files[1])], check=True, cwd=root)


def main():
    parser = argparse.ArgumentParser(description="Analise de sentimentos B2W: SVM, MLP e Qwen local")
    parser.add_argument("stage", choices=["prepare", "train", "llm", "analyze", "report", "slides", "all", "predict", "audit"])
    parser.add_argument("--text", help="Texto para a demonstracao com SVM e MLP")
    args = parser.parse_args()
    if args.stage in ("prepare", "all"):
        from sentimentos.data import prepare
        prepare()
    if args.stage in ("train", "all"):
        from sentimentos.train import train_all
        train_all()
    if args.stage in ("llm", "all"):
        from sentimentos.llm import run_llm
        run_llm()
    if args.stage in ("analyze", "all"):
        from sentimentos.analysis import analyze
        analyze()
    if args.stage in ("report", "all"):
        from sentimentos.reporting import generate_report
        generate_report()
    if args.stage in ("slides", "all"):
        generate_slides(required=args.stage == "slides")
    if args.stage in ("audit", "all"):
        from sentimentos.audit import audit
        audit()
    if args.stage == "predict":
        import joblib
        from sentimentos.common import ROOT, config
        from sentimentos.data import clean_text
        if not args.text:
            parser.error("predict exige --text")
        text = clean_text(args.text)[:config()["max_text_chars"]]
        if not text:
            parser.error("Texto vazio depois da limpeza")
        for name in ("svm", "mlp"):
            model = joblib.load(ROOT / f"models/classifiers/{name}.joblib")
            label = int(model.predict([text])[0])
            print(f"{name.upper()}: {'POSITIVO' if label else 'NEGATIVO'}")


if __name__ == "__main__":
    main()
