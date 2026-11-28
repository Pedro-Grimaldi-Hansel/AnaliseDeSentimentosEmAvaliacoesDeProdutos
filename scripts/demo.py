"""Demonstracao interativa no terminal; usa os modelos treinados."""
import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sentimentos.common import ROOT, config
from sentimentos.data import clean_text

models = {name: joblib.load(ROOT / f"models/classifiers/{name}.joblib") for name in ("svm", "mlp")}
print("Demonstracao de sentimentos. Enter vazio para sair.")
while True:
    text = input("\nAvaliacao: ").strip()
    if not text:
        break
    processed = clean_text(text)[:config()["max_text_chars"]]
    for name, model in models.items():
        label = int(model.predict([processed])[0])
        print(f"  {name.upper()}: {'POSITIVO' if label else 'NEGATIVO'}")
