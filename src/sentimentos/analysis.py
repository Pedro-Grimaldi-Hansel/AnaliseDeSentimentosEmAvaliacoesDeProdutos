from __future__ import annotations

import os
from pathlib import Path
os.environ.setdefault("MPLBACKEND", "Agg")
_cache = Path(__file__).resolve().parents[2] / "tmp/matplotlib"
_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from .common import ROOT, config, read_json, write_json
from .data import load_splits
from .metrics import paired_bootstrap_delta

COLORS = ["#147D92", "#E59D32", "#7A87A8", "#818EAF", "#66779B", "#495E84", "#263E65"]
DISPLAY = {"svm": "SVM", "mlp": "MLP profundo", **{f"llm_{n:02d}shot": f"LLM {n}-shot" for n in (0, 3, 5, 10, 20)}}


def analyze():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160})
    settings = config()
    names = ["svm", "mlp"] + [f"llm_{n:02d}shot" for n in settings["llm_shots"]]
    results = [read_json(ROOT / f"results/metrics/{name}.json") for name in names]
    test = load_splits()["test"]
    predictions = {}
    for name in names:
        frame = pd.read_csv(ROOT / f"results/predictions/{name}.csv")
        if not frame.sample_id.tolist() == test.sample_id.tolist():
            raise ValueError(f"{name}: conjunto de teste diferente")
        if not np.array_equal(frame.label, test.label):
            raise ValueError(f"{name}: rotulos diferentes")
        predictions[name] = frame
    folder = ROOT / "results/figures"
    folder.mkdir(parents=True, exist_ok=True)
    columns = ["model", "n_test", "accuracy", "precision_positive", "recall_positive", "f1_positive",
               "f1_negative", "f1_macro", "f1_weighted", "auc_roc", "seconds_per_100", "api_cost_usd"]
    pd.DataFrame([{key: r[key] for key in columns} for r in results]).to_csv(ROOT / "results/comparison.csv", index=False)
    write_json(ROOT / "results/comparison.json", results)
    best_classic = max(results[:2], key=lambda x: x["f1_macro"])
    comparisons = []
    for r in results[2:]:
        delta = paired_bootstrap_delta(test.label, predictions[r["model"]].prediction,
                predictions[best_classic["model"]].prediction, settings["bootstrap_repetitions"], settings["seed"])
        comparisons.append({"llm": r["model"], "reference": best_classic["model"], **delta})
    write_json(ROOT / "results/paired_comparisons.json", comparisons)
    # As configuracoes sao fixas. Melhor no teste e somente uma descricao, nao nova selecao.
    differences = paired_bootstrap_delta(test.label, predictions["mlp"].prediction,
                                         predictions["svm"].prediction, settings["bootstrap_repetitions"], settings["seed"])
    write_json(ROOT / "results/mlp_vs_svm.json", differences)
    merged = test.copy()
    for name, frame in predictions.items():
        merged[f"prediction_{name}"] = frame.prediction.to_numpy()
        merged[f"score_{name}"] = frame.score_positive.to_numpy()
    merged.to_csv(ROOT / "results/all_predictions.csv", index=False)
    errors = []
    for name, frame in predictions.items():
        wrong = merged[merged.label.ne(frame.prediction)].copy()
        wrong["confidence"] = np.abs(frame.loc[wrong.index, "score_positive"].to_numpy() - (0 if name == "svm" else 0.5))
        for row in wrong.sort_values("confidence", ascending=False).head(3).to_dict("records"):
            errors.append({"model": name, "sample_id": row["sample_id"], "text": row["text"],
                           "label": row["label"], "rating": row["overall_rating"],
                           "prediction": row[f"prediction_{name}"], "score": row[f"score_{name}"]})
    write_json(ROOT / "results/error_examples.json", errors)
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    values = [r["f1_macro"] for r in results]
    ci = np.array([r["f1_macro_ci95"] for r in results])
    ax.bar(range(len(names)), values, color=COLORS,
           yerr=np.maximum(0, np.vstack([np.array(values) - ci[:, 0], ci[:, 1] - np.array(values)])), capsize=4)
    ax.set(xticks=range(len(names)), xticklabels=[DISPLAY[n] for n in names], ylim=(0, 1.06), ylabel="F1 macro")
    ax.set_title("Mesmo teste de 500 avaliações · intervalos bootstrap de 95%")
    for i, v in enumerate(values):
        ax.text(i, v + 0.065, f"{v:.3f}", ha="center", fontsize=10)
    fig.tight_layout(); fig.savefig(folder / "f1_comparison.png", bbox_inches="tight"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.bar(range(len(names)), [r["seconds_per_100"] for r in results], color=COLORS)
    ax.set(xticks=range(len(names)), xticklabels=[DISPLAY[n] for n in names], yscale="log", ylabel="Segundos por 100 textos (escala log)")
    ax.set_title("Inferência no mesmo computador · sem carga inicial do LLM")
    fig.tight_layout(); fig.savefig(folder / "latency.png", bbox_inches="tight"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for name, color, r in zip(names, COLORS, results):
        fpr, tpr, _ = roc_curve(test.label, predictions[name].score_positive)
        ax.plot(fpr, tpr, label=f"{DISPLAY[name]}  AUC={r['auc_roc']:.3f}", color=color, lw=1.6)
    ax.plot([0, 1], [0, 1], color="#B7BDC8", ls="--", lw=1)
    ax.set(xlabel="Taxa de falsos positivos", ylabel="Taxa de verdadeiros positivos", title="Curvas ROC usando scores contínuos")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(folder / "roc_curves.png", bbox_inches="tight"); plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, r in zip(axes.flat, results):
        cm = np.array(r["confusion_matrix"])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=len(test))
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", color="#122740", fontsize=12)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Neg.", "Pos."], yticklabels=["Neg.", "Pos."], title=DISPLAY[r["model"]], xlabel="Predito", ylabel="Real")
    axes.flat[-1].axis("off")
    fig.tight_layout(); fig.savefig(folder / "confusion_matrices.png", bbox_inches="tight"); plt.close(fig)
    history = pd.read_csv(ROOT / "results/mlp_training_history.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for alpha, group in history.groupby("alpha"):
        axes[0].plot(group.epoch, group.train_loss, label=f"Treino α={alpha}")
        axes[0].plot(group.epoch, group.validation_loss, ls="--", label=f"Validação α={alpha}")
        axes[1].plot(group.epoch, group.validation_f1_macro, marker="o", ms=3, label=f"α={alpha}")
    axes[0].set(xlabel="Época", ylabel="Entropia cruzada", title="Perda de treino e validação")
    axes[1].set(xlabel="Época", ylabel="F1 macro", title="Seleção da época pela validação")
    for ax in axes: ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(folder / "mlp_learning.png", bbox_inches="tight"); plt.close(fig)
    stats = read_json(ROOT / "results/data_summary.json")
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    groups = ["Treino", "Validação", "Teste"]
    neg = [stats[k]["class_counts"]["0"] for k in ("train", "validation", "test")]
    pos = [stats[k]["class_counts"]["1"] for k in ("train", "validation", "test")]
    ax.barh(groups, neg, label="Negativo", color="#E59D32")
    ax.barh(groups, pos, left=neg, label="Positivo", color="#147D92")
    ax.set(xlabel="Avaliações", title="Distribuição natural preservada nos conjuntos")
    ax.legend()
    fig.tight_layout(); fig.savefig(folder / "class_distribution.png", bbox_inches="tight"); plt.close(fig)
    print("Analise e graficos gerados em results/", flush=True)
