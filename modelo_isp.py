"""
Modelos de IA para dados de ISP — contexto completo

Regressao   (Random Forest):          valor_fatura, valor_pago, atraso_dias
Classificacao (HistGradientBoosting): atrasou, cancelou, bloqueado

Colunas obrigatorias no CSV:
  valor_pago, atraso_dias, atrasou, cancelou, bloqueado
"""

import argparse
import json
import os
import sys
import warnings

import joblib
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

DEFAULT_CSV  = "public/dados_isp.csv"
MODEL_DIR    = "modelos_salvos"

REQUIRED_TARGET_COLS = ["valor_pago", "atraso_dias", "atrasou", "cancelou", "bloqueado"]

CATS_TO_ENCODE = [
    "cidade", "estado", "segmento", "tipo_pessoa", "tecnologia",
    "tipo_contrato", "forma_pagamento", "franquia_dados",
    "protocolo_auth", "canal_venda",
]

BASE_FEATURES = [
    # originais
    "empresa_id", "produto_id", "categoria_id",
    "prazo_dias", "mes_sin", "mes_cos", "dia_semana_emissao",
    "cidade_enc", "estado_enc",
    "valor_titulo", "valor_per_dia", "valor_fatura_ratio",
    # cliente
    "segmento_enc", "tipo_pessoa_enc", "tempo_cliente_meses",
    # plano
    "tecnologia_enc", "velocidade_download", "velocidade_upload",
    "ip_fixo", "franquia_dados_enc",
    # contrato
    "tipo_contrato_enc", "meses_contrato", "fidelidade_meses",
    # financeiro
    "forma_pagamento_enc", "score_credito", "inadimplencia_historico", "desconto_aplicado",
    # suporte
    "tickets_mes", "tickets_abertos", "dias_sem_chamado",
    "nps_score", "tempo_resolucao_horas",
    # técnico
    "visitas_mes", "dias_ultima_visita",
    # rede
    "sinal_potencia_dbm", "latencia_ms", "pacotes_perdidos_pct", "uptime_pct",
    # autenticação
    "protocolo_auth_enc", "sessoes_mes", "consumo_download_gb", "uso_plano_pct",
    # comercial
    "canal_venda_enc", "indicou_clientes",
    # equipamentos
    "ano_instalacao", "roteador_proprio", "firmware_atualizado",
    # infraestrutura
    "distancia_pop_km",
]


# ── pré-processamento ─────────────────────────────────────────────────────────

def carregar_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    faltando = [c for c in REQUIRED_TARGET_COLS if c not in df.columns]
    if faltando:
        print(json.dumps({"erro": f"Colunas ausentes: {faltando}"}))
        sys.exit(1)
    return df


def engenharia_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["data_emissao"]    = pd.to_datetime(df["data_emissao"],    errors="coerce")
    df["data_vencimento"] = pd.to_datetime(df["data_vencimento"], errors="coerce")

    prazo_calc = (df["data_vencimento"] - df["data_emissao"]).dt.days
    if "prazo_dias" not in df.columns:
        df["prazo_dias"] = prazo_calc.fillna(30).clip(lower=1)
    else:
        df["prazo_dias"] = df["prazo_dias"].fillna(prazo_calc).fillna(30).clip(lower=1)

    mes = df["data_emissao"].dt.month.fillna(6)
    df["mes_sin"]            = np.sin(2 * np.pi * mes / 12)
    df["mes_cos"]            = np.cos(2 * np.pi * mes / 12)
    df["dia_semana_emissao"] = df["data_emissao"].dt.dayofweek.fillna(0)
    df["valor_per_dia"]      = df["valor_titulo"] / df["prazo_dias"].clip(lower=1)
    df["valor_fatura_ratio"] = (
        df["valor_fatura"] / df["valor_titulo"].replace(0, np.nan)
    ).fillna(1.0).clip(0, 5)

    return df


def codificar_categoricas(df: pd.DataFrame, encoders: dict | None = None):
    df = df.copy()
    if encoders is None:
        encoders = {}
        for col in CATS_TO_ENCODE:
            if col in df.columns:
                le = LabelEncoder()
                df[f"{col}_enc"] = le.fit_transform(df[col].astype(str))
                encoders[col] = le
    else:
        for col, le in encoders.items():
            if col in df.columns:
                df[f"{col}_enc"] = df[col].map(
                    lambda x, le=le: le.transform([x])[0] if x in le.classes_ else -1
                )
    return df, encoders


def preparar(df: pd.DataFrame, encoders=None):
    df = engenharia_features(df)
    df, encoders = codificar_categoricas(df, encoders)
    return df, encoders


def colunas_validas(df: pd.DataFrame, candidatas: list) -> list:
    return [c for c in candidatas if c in df.columns]


# ── regressão ─────────────────────────────────────────────────────────────────

class ModelosLineares:
    FEATURE_CANDIDATAS = {
        "valor_fatura": BASE_FEATURES,
        "valor_pago":   BASE_FEATURES + ["valor_fatura"],
        "atraso_dias":  BASE_FEATURES + ["valor_fatura", "atrasou"],
    }

    def __init__(self):
        self.modelos = {
            t: RandomForestRegressor(
                n_estimators=400, max_depth=16, min_samples_leaf=3,
                max_features="sqrt", n_jobs=-1, random_state=42,
            )
            for t in self.FEATURE_CANDIDATAS
        }
        self.encoders       = None
        self._features_used = {}

    def fit(self, df: pd.DataFrame):
        df, self.encoders = preparar(df)
        for alvo, candidatas in self.FEATURE_CANDIDATAS.items():
            cols = colunas_validas(df, candidatas)
            self._features_used[alvo] = cols
            self.modelos[alvo].fit(df[cols].fillna(0).values, df[alvo].fillna(0).values)
        return self

    def predict(self, df: pd.DataFrame) -> dict:
        df, _ = preparar(df, self.encoders)
        return {
            alvo: self.modelos[alvo].predict(df[cols].fillna(0).values)
            for alvo, cols in self._features_used.items()
        }

    def avaliar(self, df: pd.DataFrame) -> dict:
        preds = self.predict(df)
        return {
            alvo: {
                "MAE": round(float(mean_absolute_error(df[alvo].fillna(0).values, preds[alvo])), 4),
                "R2":  round(float(r2_score(df[alvo].fillna(0).values, preds[alvo])), 4),
            }
            for alvo in self._features_used
        }

    def salvar(self):
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(self, os.path.join(MODEL_DIR, "lineares.pkl"))

    @classmethod
    def carregar(cls):
        return joblib.load(os.path.join(MODEL_DIR, "lineares.pkl"))


# ── classificação ─────────────────────────────────────────────────────────────

class ModelosLogisticos:
    FEATURE_CANDIDATAS = BASE_FEATURES + ["valor_fatura"]
    ALVOS              = ["atrasou", "cancelou", "bloqueado"]

    def __init__(self):
        self.modelos = {
            t: HistGradientBoostingClassifier(
                max_iter=500, max_depth=8, learning_rate=0.05,
                min_samples_leaf=20, l2_regularization=0.1, random_state=42,
            )
            for t in self.ALVOS
        }
        self.encoders       = None
        self._features_used = []

    def fit(self, df: pd.DataFrame):
        df, self.encoders   = preparar(df)
        self._features_used = colunas_validas(df, self.FEATURE_CANDIDATAS)
        X = df[self._features_used].fillna(0).values
        for alvo in self.ALVOS:
            y  = df[alvo].astype(int).values
            sw = compute_sample_weight("balanced", y)
            self.modelos[alvo].fit(X, y, sample_weight=sw)
        return self

    def predict(self, df: pd.DataFrame) -> dict:
        df, _ = preparar(df, self.encoders)
        X = df[self._features_used].fillna(0).values
        return {
            **{f"{a}_classe": self.modelos[a].predict(X)            for a in self.ALVOS},
            **{f"{a}_proba":  self.modelos[a].predict_proba(X)[:,1] for a in self.ALVOS},
        }

    def avaliar(self, df: pd.DataFrame) -> dict:
        preds = self.predict(df)
        resultado = {}
        for alvo in self.ALVOS:
            y_true = df[alvo].astype(int).values
            y_pred = preds[f"{alvo}_classe"]
            rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
            resultado[alvo] = {
                "AUC_ROC":   round(float(roc_auc_score(y_true, preds[f"{alvo}_proba"])), 4),
                "precision": round(float(rep["weighted avg"]["precision"]), 4),
                "recall":    round(float(rep["weighted avg"]["recall"]), 4),
                "f1":        round(float(rep["weighted avg"]["f1-score"]), 4),
            }
        return resultado

    def salvar(self):
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(self, os.path.join(MODEL_DIR, "logisticos.pkl"))

    @classmethod
    def carregar(cls):
        return joblib.load(os.path.join(MODEL_DIR, "logisticos.pkl"))


# ── treinar ───────────────────────────────────────────────────────────────────

def modo_treinar(csv_path: str, output_json: bool):
    df = carregar_csv(csv_path)
    treino, teste = train_test_split(df, test_size=0.2, random_state=42)

    lin = ModelosLineares().fit(treino)
    lin_metrics = lin.avaliar(teste)
    lin.salvar()

    log = ModelosLogisticos().fit(treino)
    log_metrics = log.avaliar(teste)
    log.salvar()

    if output_json:
        print(json.dumps({"lineares": lin_metrics, "logisticos": log_metrics}))
    else:
        print("=" * 55)
        print("REGRESSAO (Random Forest)")
        print("=" * 55)
        for alvo, m in lin_metrics.items():
            print(f"  {alvo:<18}  MAE={m['MAE']:.4f}   R2={m['R2']:.4f}")

        print("\n" + "=" * 55)
        print("CLASSIFICACAO (HistGradientBoosting + balanced)")
        print("=" * 55)
        for alvo, m in log_metrics.items():
            print(f"  {alvo:<12}  AUC={m['AUC_ROC']:.4f}  F1={m['f1']:.4f}  Recall={m['recall']:.4f}")

        print(f"\nModelos salvos em '{MODEL_DIR}/'")


def main():
    parser = argparse.ArgumentParser(description="Modelos de IA para ISP")
    parser.add_argument("--csv",  default=DEFAULT_CSV)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    modo_treinar(args.csv, args.json)


if __name__ == "__main__":
    main()
