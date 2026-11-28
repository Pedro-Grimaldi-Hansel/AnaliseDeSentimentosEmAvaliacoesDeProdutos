"""Confere evidencias do enunciado e a consistencia dos resultados salvos."""
from __future__ import annotations

import json
import platform
import sys
from zipfile import ZipFile
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
import pandas as pd
from pypdf import PdfReader

from .common import ROOT, config, file_digest, read_json, write_json
from .data import load_splits
from .metrics import evaluate


def audit():
    settings = config()
    splits = load_splits()
    train, validation, test = (splits[k] for k in ("train", "validation", "test"))
    findings = []
    def check(condition, requirement, evidence):
        findings.append({"requirement": requirement, "passed": bool(condition), "evidence": evidence})
    check(all(set(a.text_hash).isdisjoint(b.text_hash) for a, b in ((train, test), (train, validation), (validation, test))),
          "Dados separados sem textos identicos", "data/processed/{train,validation,test}.csv")
    names = ["svm", "mlp"] + [f"llm_{n:02d}shot" for n in settings["llm_shots"]]
    for name in names:
        frame = pd.read_csv(ROOT / f"results/predictions/{name}.csv")
        check(frame.sample_id.tolist() == test.sample_id.tolist() and np.array_equal(frame.label, test.label),
              f"Mesmo teste para {name}", f"results/predictions/{name}.csv")
        result = read_json(ROOT / f"results/metrics/{name}.json")
        recalculated = evaluate(frame.label, frame.prediction, frame.score_positive, 20, settings["seed"])
        check(all(np.isclose(result[key], recalculated[key]) for key in ("accuracy", "precision_positive", "recall_positive", "f1_macro", "auc_roc")),
              f"Metricas reais reproduzidas para {name}", f"results/metrics/{name}.json")
        if name.startswith("llm"):
            raw = [json.loads(line) for line in (ROOT / f"results/llm_raw/{name}.jsonl").read_text("utf-8").splitlines()]
            check(len(raw) == len(test) and len({r['sample_id'] for r in raw}) == len(test),
                  f"Inferencias completas para {name}", f"results/llm_raw/{name}.jsonl")
            check(all(r["response"]["content"].strip() in ("0", "1") and not r["response"].get("truncated", False) for r in raw),
                  f"Respostas validas sem truncar contexto para {name}", f"results/llm_raw/{name}.jsonl")
            check([r["sample_id"] for r in raw] == test.sample_id.tolist()
                  and np.allclose([r["score_positive"] for r in raw], frame.score_positive)
                  and np.array_equal([r["prediction"] for r in raw], frame.prediction),
                  f"Respostas brutas coincidem com previsoes de {name}", f"results/llm_raw/{name}.jsonl")
    examples = read_json(ROOT / "prompts/few_shot_examples.json")
    check(set(e["sample_id"] for e in examples).issubset(set(train.sample_id)),
          "Few-shot somente com exemplos de treino", "prompts/few_shot_examples.json")
    for filename, requirement in (("results/dataset_examples.json", "Dois a tres exemplos da base"),
        ("results/model_selection.json", "Pelo menos dois modelos e selecao por validacao"),
        ("results/comparison.csv", "Comparacao de metricas tempo e custo"),
        ("results/figures/confusion_matrices.png", "Matrizes de confusao"),
        ("docs/relatorio_tecnico.pdf", "Relatorio tecnico"),
        ("docs/guia_passo_a_passo.md", "Explicacao passo a passo"),
        ("docs/apresentacao.pptx", "Apresentacao editavel"),
        ("docs/roteiro_apresentacao.md", "Roteiro de apresentacao remota")):
        check((ROOT / filename).exists(), requirement, filename)
    manifest = read_json(ROOT / "assets_manifest.json")
    check(file_digest(ROOT / manifest["dataset"]["path"]) == manifest["dataset"]["sha256"],
          "Integridade da base", "assets_manifest.json")
    check(file_digest(ROOT / manifest["llm"]["path"]) == manifest["llm"]["sha256"],
          "Versao e integridade do LLM", "assets_manifest.json")
    if (ROOT / "docs/apresentacao.pptx").exists():
        with ZipFile(ROOT / "docs/apresentacao.pptx") as archive:
            media = [item for item in archive.infolist() if item.filename.startswith("ppt/media/")]
            check(len(media) >= 3 and all(item.file_size > 0 for item in media),
                  "Graficos incorporados no PowerPoint, sem arquivos externos", "docs/apresentacao.pptx")
        check(len(PdfReader(ROOT / "docs/apresentacao.pdf").pages) == 16,
              "PDF com os 16 slides", "docs/apresentacao.pdf")
        receipt = read_json(ROOT / "results/presentation_validation.json")
        check(file_digest(ROOT / "docs/apresentacao.pptx") == receipt["finalSha256"],
              "Apresentacao entregue e a versao validada", "results/presentation_validation.json")
    check(len(PdfReader(ROOT / "docs/relatorio_tecnico.pdf").pages) == 12,
          "Relatorio tecnico completo com 12 paginas", "docs/relatorio_tecnico.pdf")
    packages = {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "joblib", "reportlab", "pillow", "threadpoolctl")}
    write_json(ROOT / "results/environment.json", {"python": sys.version, "platform": platform.platform(),
               "processor": platform.processor(), "packages": packages,
               "run_utc": datetime.now(timezone.utc).isoformat(), "seed": settings["seed"]})
    write_json(ROOT / "results/requirements_audit.json", {"all_passed": all(x["passed"] for x in findings), "checks": findings})
    failures = [x["requirement"] for x in findings if not x["passed"]]
    if failures:
        raise RuntimeError("Auditoria com pendencias: " + ", ".join(failures))
    print(f"Auditoria: {len(findings)} verificacoes aprovadas.", flush=True)
