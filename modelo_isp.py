"""
Modelo de IA genérico — detecta automaticamente alvos de regressão e classificação.
Retorna previsões reais sobre toda a base para exibição no dashboard.
"""

import argparse
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.metrics import (
    classification_report, mean_absolute_error, r2_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

MAX_REG_TARGETS = 4
MAX_CLS_TARGETS = 4
MIN_ROWS        = 40
HIST_BINS       = 7


def _is_id_col(name: str) -> bool:
    low = name.lower()
    return low == "id" or low.startswith("id_") or low.endswith("_id")


def detectar_colunas(df: pd.DataFrame):
    binary, numeric = [], []
    for col in df.columns:
        if _is_id_col(col):
            continue
        series = df[col].dropna()
        if series.empty:
            continue
        num = pd.to_numeric(series, errors="coerce")
        if num.notna().sum() / len(series) < 0.8:
            continue
        uniq = set(num.dropna().unique())
        if uniq <= {0, 1, 0.0, 1.0} and len(uniq) == 2:
            binary.append(col)
        elif len(uniq) > 2:
            numeric.append(col)
    return binary, numeric


def preparar_features(df: pd.DataFrame, targets: list, encoders: dict | None = None):
    feat_cols = [c for c in df.columns if c not in targets and not _is_id_col(c)]
    out = pd.DataFrame(index=df.index)
    fit_mode = encoders is None
    if fit_mode:
        encoders = {}
    used_names: list[str] = []

    for col in feat_cols:
        series = df[col]
        num = pd.to_numeric(series, errors="coerce")
        if num.notna().sum() / max(len(series), 1) >= 0.8:
            med = float(num.median()) if fit_mode else encoders.get(col, {}).get("median", 0.0)
            if fit_mode:
                encoders[col] = {"type": "numeric", "median": med}
            out[col] = num.fillna(med)
            used_names.append(col)
        else:
            if fit_mode:
                le = LabelEncoder()
                le.fit(series.astype(str).fillna("__na__"))
                encoders[col] = {"type": "cat", "le": le}
            le = encoders.get(col, {}).get("le")
            if le is None:
                continue
            enc_col = f"__enc__{col}"

            def _tfm(x, _le=le):
                s = str(x) if pd.notna(x) else "__na__"
                return int(_le.transform([s])[0]) if s in _le.classes_ else -1

            out[enc_col] = series.apply(_tfm)
            used_names.append(col)

    return out.fillna(0), used_names, encoders


def _fmt_num(v: float) -> str:
    if abs(v) >= 1_000_000:
        return f"{v/1_000_000:.1f}M"
    if abs(v) >= 1_000:
        return f"{v/1_000:.1f}k"
    if abs(v) < 10:
        return f"{v:.2f}"
    return f"{v:.0f}"


def histograma(vals: np.ndarray, bins: int = HIST_BINS) -> list:
    vals = vals[~np.isnan(vals)]
    if len(vals) < 2:
        return []
    vmin, vmax = float(np.min(vals)), float(np.max(vals))
    if vmin == vmax:
        return [{"faixa": _fmt_num(vmin), "total": int(len(vals))}]
    counts, edges = np.histogram(vals, bins=bins)
    result = []
    for i, count in enumerate(counts):
        if count == 0:
            continue
        result.append({
            "faixa": f"{_fmt_num(edges[i])}–{_fmt_num(edges[i+1])}",
            "total": int(count),
        })
    return result


def treinar(csv_path: str, output_json: bool):
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(json.dumps({"erro": f"Erro ao ler CSV: {e}"}))
        sys.exit(1)

    if len(df) < MIN_ROWS:
        print(json.dumps({"erro": f"CSV precisa de ao menos {MIN_ROWS} linhas para treinar modelos."}))
        sys.exit(1)

    binary_cols, numeric_cols = detectar_colunas(df)
    cls_targets = binary_cols[:MAX_CLS_TARGETS]
    reg_targets = numeric_cols[:MAX_REG_TARGETS]
    all_targets = cls_targets + reg_targets

    if not all_targets:
        print(json.dumps({"erro": "Nenhuma coluna numérica ou binária encontrada para treinar modelos."}))
        sys.exit(1)

    treino, teste = train_test_split(df, test_size=0.2, random_state=42)

    X_tr, feat_names, encoders = preparar_features(treino, all_targets)
    X_te, _, _                 = preparar_features(teste,  all_targets, encoders)
    X_all, _, _                = preparar_features(df,     all_targets, encoders)

    res_reg: dict = {}
    res_cls: dict = {}

    # ── regressão ─────────────────────────────────────────────────────────────
    for col in reg_targets:
        y_tr  = pd.to_numeric(treino[col], errors="coerce").fillna(0).values
        y_te  = pd.to_numeric(teste[col],  errors="coerce").fillna(0).values

        if len(np.unique(y_tr)) < 2:
            continue

        mdl = RandomForestRegressor(
            n_estimators=200, max_depth=10, min_samples_leaf=5,
            max_features="sqrt", n_jobs=-1, random_state=42,
        )
        mdl.fit(X_tr.values, y_tr)

        preds_te  = mdl.predict(X_te.values)
        preds_all = mdl.predict(X_all.values)

        # comparativo real vs previsto (teste, max 60 pontos)
        sample_idx = np.random.default_rng(42).choice(len(y_te), min(60, len(y_te)), replace=False)
        comparativo = [
            {"real": round(float(y_te[i]), 2), "previsto": round(float(preds_te[i]), 2)}
            for i in sorted(sample_idx)
        ]

        res_reg[col] = {
            "MAE":             round(float(mean_absolute_error(y_te, preds_te)), 4),
            "R2":              round(float(r2_score(y_te, preds_te)), 4),
            "media_prevista":  round(float(np.mean(preds_all)), 2),
            "min_previsto":    round(float(np.min(preds_all)), 2),
            "max_previsto":    round(float(np.max(preds_all)), 2),
            "total_registros": int(len(preds_all)),
            "distribuicao":    histograma(preds_all),
            "comparativo":     comparativo,
        }

    # ── classificação ─────────────────────────────────────────────────────────
    for col in cls_targets:
        y_tr  = pd.to_numeric(treino[col], errors="coerce").fillna(0).astype(int).values
        y_te  = pd.to_numeric(teste[col],  errors="coerce").fillna(0).astype(int).values

        if len(np.unique(y_tr)) < 2:
            continue

        sw = compute_sample_weight("balanced", y_tr)
        mdl = HistGradientBoostingClassifier(
            max_iter=300, max_depth=6, learning_rate=0.05,
            min_samples_leaf=10, l2_regularization=0.1, random_state=42,
        )
        mdl.fit(X_tr.values, y_tr, sample_weight=sw)

        y_pred  = mdl.predict(X_te.values)
        y_proba = mdl.predict_proba(X_te.values)[:, 1]
        preds_all = mdl.predict(X_all.values)

        rep = classification_report(y_te, y_pred, output_dict=True, zero_division=0)
        try:
            auc = float(roc_auc_score(y_te, y_proba))
        except Exception:
            auc = 0.5

        positivos = int(np.sum(preds_all == 1))
        negativos = int(np.sum(preds_all == 0))
        total     = positivos + negativos

        res_cls[col] = {
            "AUC_ROC":        round(auc, 4),
            "precision":      round(float(rep["weighted avg"]["precision"]), 4),
            "recall":         round(float(rep["weighted avg"]["recall"]), 4),
            "f1":             round(float(rep["weighted avg"]["f1-score"]), 4),
            "positivos":      positivos,
            "negativos":      negativos,
            "total_registros": total,
            "pct_positivos":  round(positivos / total * 100, 1) if total else 0,
        }

    clean_names = [n.replace("__enc__", "") if n.startswith("__enc__") else n for n in feat_names]

    result = {
        "regressao":       res_reg,
        "classificacao":   res_cls,
        "features_usadas": clean_names,
        "linhas_treino":   len(treino),
        "linhas_teste":    len(teste),
    }

    if output_json:
        print(json.dumps(result))
    else:
        print("=" * 60)
        print(f"Treino: {len(treino)} | Teste: {len(teste)}")
        if res_reg:
            print("\nREGRESSAO:")
            for col, m in res_reg.items():
                print(f"  {col:<22} MAE={m['MAE']:.2f}  R2={m['R2']:.3f}  média_prevista={m['media_prevista']:.2f}")
        if res_cls:
            print("\nCLASSIFICACAO:")
            for col, m in res_cls.items():
                print(f"  {col:<22} AUC={m['AUC_ROC']:.3f}  +:{m['positivos']}({m['pct_positivos']}%)  -:{m['negativos']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",  required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    treinar(args.csv, args.json)


if __name__ == "__main__":
    main()
