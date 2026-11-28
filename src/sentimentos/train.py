from __future__ import annotations

import copy
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from .common import ROOT, config, write_json
from .data import load_splits
from .metrics import evaluate


def balanced_indices(y, seed):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(np.asarray(y) == cls) for cls in (0, 1)]
    size = max(map(len, groups))
    idx = np.concatenate([np.concatenate([g, rng.choice(g, size=size - len(g), replace=True)]) for g in groups])
    rng.shuffle(idx)
    return idx


def save_predictions(name, frame, predicted, scores):
    output = frame[["sample_id", "label"]].copy()
    output["prediction"] = np.asarray(predicted, dtype=int)
    output["score_positive"] = np.asarray(scores, dtype=float)
    output.to_csv(ROOT / f"results/predictions/{name}.csv", index=False)


def inference_timing(pipeline, texts):
    # Aquecimento separado. Cada repeticao inclui TF-IDF e inferencia.
    pipeline.predict(texts[:10])
    times = []
    for _ in range(5):
        start = time.perf_counter()
        pipeline.predict(texts)
        times.append(time.perf_counter() - start)
    return float(np.median(times)) * 100 / len(texts)


def train_all():
    from sklearn.pipeline import make_pipeline

    settings = config()
    splits = load_splits()
    train, validation, test = (splits[k] for k in ("train", "validation", "test"))
    for folder in ("models/classifiers", "results/predictions", "results/metrics"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    vectorizer = TfidfVectorizer(max_features=settings["tfidf_max_features"], ngram_range=(1, 2),
                                 min_df=2, sublinear_tf=True, strip_accents=None, dtype=np.float32)
    start = time.perf_counter()
    x_train = vectorizer.fit_transform(train.text)
    vectorizer_seconds = time.perf_counter() - start
    x_validation = vectorizer.transform(validation.text)
    x_test = vectorizer.transform(test.text)
    selection = {"vectorizer_seconds": vectorizer_seconds, "vocabulary_size": len(vectorizer.vocabulary_),
                 "selection_metric": "validation F1 macro", "svm_trials": [], "mlp_trials": []}
    with threadpool_limits(limits=4):
        best_svm, best_f1 = None, -1.0
        start = time.perf_counter()
        for c_value in settings["svm_c_values"]:
            model = LinearSVC(C=c_value, class_weight="balanced", random_state=settings["seed"], max_iter=10000)
            model.fit(x_train, train.label)
            score = float(f1_score(validation.label, model.predict(x_validation), average="macro"))
            selection["svm_trials"].append({"C": c_value, "validation_f1_macro": score})
            if score > best_f1:
                best_svm, best_f1 = model, score
        svm_seconds = time.perf_counter() - start
        best_svm_c = float(best_svm.C)
        print(f"SVM: C={best_svm_c}, F1 macro validacao={best_f1:.4f}", flush=True)
        idx = balanced_indices(train.label.to_numpy(), settings["seed"])
        selection["mlp_balanced_train_size"] = len(idx)
        selection["mlp_balanced_class_counts"] = {str(cls): int(np.sum(train.label.to_numpy()[idx] == cls)) for cls in (0, 1)}
        best_mlp, best_f1 = None, -1.0
        history = []
        start = time.perf_counter()
        for alpha in settings["mlp_alpha_values"]:
            model = MLPClassifier(hidden_layer_sizes=tuple(settings["mlp_hidden_layers"]), activation="relu", solver="adam",
                alpha=alpha, batch_size=128, learning_rate_init=settings["mlp_learning_rate"],
                max_iter=1, early_stopping=False, random_state=settings["seed"], shuffle=True)
            trial_best, patience, checkpoint, best_epoch = -1.0, 0, None, 0
            for epoch in range(1, settings["mlp_max_epochs"] + 1):
                model.partial_fit(x_train[idx], train.label.to_numpy()[idx], classes=np.array([0, 1]))
                probs = model.predict_proba(x_validation)[:, 1]
                score = float(f1_score(validation.label, probs >= 0.5, average="macro"))
                history.append({"alpha": alpha, "epoch": epoch, "train_loss": float(model.loss_),
                                "validation_loss": float(log_loss(validation.label, probs)), "validation_f1_macro": score})
                if score > trial_best + 1e-5:
                    checkpoint, trial_best, patience, best_epoch = copy.deepcopy(model), score, 0, epoch
                else:
                    patience += 1
                if epoch == 1 or epoch % 5 == 0:
                    print(f"MLP alpha={alpha}, epoca={epoch}, F1 validacao={score:.4f}", flush=True)
                if patience >= settings["mlp_patience"]:
                    break
            selection["mlp_trials"].append({"alpha": alpha, "best_epoch": best_epoch,
                "epochs_executed": epoch, "validation_f1_macro": trial_best})
            if trial_best > best_f1:
                best_mlp, best_f1 = checkpoint, trial_best
                selection["selected_mlp_alpha"], selection["selected_mlp_epoch"] = alpha, best_epoch
        mlp_seconds = time.perf_counter() - start
        selection["selected_svm_C"] = best_svm_c
        selection["mlp_parameters"] = int(sum(a.size for a in best_mlp.coefs_) + sum(a.size for a in best_mlp.intercepts_))
        pd.DataFrame(history).to_csv(ROOT / "results/mlp_training_history.csv", index=False)
        # O teste aparece apenas aqui, depois de concluir a selecao.
        for name, model, training_seconds in (("svm", best_svm, svm_seconds), ("mlp", best_mlp, mlp_seconds)):
            predicted = model.predict(x_test)
            scores = model.decision_function(x_test) if name == "svm" else model.predict_proba(x_test)[:, 1]
            pipeline = make_pipeline(vectorizer, model)
            result = evaluate(test.label, predicted, scores, settings["bootstrap_repetitions"], settings["seed"])
            result.update(model=name, training_and_selection_seconds=training_seconds,
                          shared_vectorizer_fit_seconds=vectorizer_seconds,
                          seconds_per_100=inference_timing(pipeline, test.text.tolist()),
                          api_cost_usd=0.0, timing_protocol="mediana de 5 lotes, apos aquecimento; inclui TF-IDF")
            write_json(ROOT / f"results/metrics/{name}.json", result)
            save_predictions(name, test, predicted, scores)
            joblib.dump(pipeline, ROOT / f"models/classifiers/{name}.joblib")
            print(f"{name}: F1 teste={result['f1_macro']:.4f}, AUC={result['auc_roc']:.4f}", flush=True)
    write_json(ROOT / "results/model_selection.json", selection)
