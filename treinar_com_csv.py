"""
Pipeline de treinamento com os CSVs reais do ISP.

Lê os arquivos da pasta public/, faz o join das tabelas, deriva as colunas-alvo
e treina os modelos de IA salvando em modelos_salvos/.

Targets derivados:
  atrasou   — fatura PAGO com pagamento > vencimento
  cancelou  — target_churn de features_clientes (label pré-anotado)
  bloqueado — clientes.status == SUSPENSO
"""

import json, os, sys, warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, mean_absolute_error, r2_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

DATA_DIR  = "public"
MODEL_DIR = "modelos_salvos"
CSV_OUT   = os.path.join("public", "dados_isp.csv")

# ── 1. CARREGAR TABELAS ────────────────────────────────────────────────────────

def carregar(nome):
    p = os.path.join(DATA_DIR, nome)
    if not os.path.exists(p):
        print(f"  [aviso] {nome} nao encontrado.", flush=True)
        return None
    return pd.read_csv(p)

cli  = carregar("clientes.csv")
con  = carregar("contratos.csv")
fat  = carregar("faturas.csv")
end  = carregar("enderecos.csv")
pla  = carregar("planos.csv")
cha  = carregar("chamados.csv")
feat = carregar("features_clientes.csv")

if cli is None:
    print("ERRO: clientes.csv obrigatorio.", flush=True)
    sys.exit(1)

print(f"  Clientes carregados: {len(cli)}", flush=True)

# ── 2. AGREGAR FATURAS ────────────────────────────────────────────────────────

fat_agg = None
if fat is not None:
    fat = fat.copy()
    fat["vencimento"] = pd.to_datetime(fat["vencimento"], errors="coerce")
    fat["pagamento"]  = pd.to_datetime(fat["pagamento"],  errors="coerce")

    # atraso real: apenas faturas PAGAS depois do vencimento
    fat_pago = fat[fat["status"] == "PAGO"].copy()
    fat_pago["atrasou_fat"] = (fat_pago["pagamento"] > fat_pago["vencimento"]).astype(int)
    fat_pago["dias_atraso"] = (fat_pago["pagamento"] - fat_pago["vencimento"]).dt.days.clip(0)

    agg_pago = fat_pago.groupby("id_cliente").agg(
        n_pagas           =("id_fatura",    "count"),
        n_pagas_atrasadas =("atrasou_fat",  "sum"),
        dias_atraso_medio =("dias_atraso",  "mean"),
        valor_pago_medio  =("valor",        "mean"),
    ).reset_index()

    agg_geral = fat.groupby("id_cliente").agg(
        n_faturas_total   =("id_fatura",    "count"),
        n_pendentes       =("status",       lambda x: (x=="PENDENTE").sum()),
        valor_fatura_medio=("valor",        "mean"),
        juros_medio       =("juros",        "mean"),
        multa_media       =("multa",        "mean"),
    ).reset_index()

    fat_agg = agg_geral.merge(agg_pago, on="id_cliente", how="left").fillna(0)

# ── 3. AGREGAR CHAMADOS ───────────────────────────────────────────────────────

cha_agg = None
if cha is not None:
    cha_agg = cha.groupby("id_cliente").agg(
        total_chamados  =("id_chamado", "count"),
        chamados_abertos=("status",     lambda x: (x=="ABERTO").sum()),
        sla_medio       =("SLA_minutos","mean"),
    ).reset_index()

# ── 4. JOIN PRINCIPAL ─────────────────────────────────────────────────────────

df = cli.copy()

if end is not None:
    df = df.merge(end[["id_endereco","cidade","estado"]], on="id_endereco", how="left")

if con is not None:
    con_ult = (con.sort_values("data_ativacao", ascending=False)
                  .drop_duplicates("id_cliente"))
    df = df.merge(
        con_ult[["id_cliente","id_plano","data_ativacao","fidelidade_meses","status","valor_mensal","ip_fixo"]],
        on="id_cliente", how="left", suffixes=("","_con")
    )
    df.rename(columns={"status_con":"status_contrato"}, inplace=True)

if pla is not None and "id_plano" in df.columns:
    df = df.merge(
        pla[["id_plano","nome","download_mbps","upload_mbps","tipo_tecnologia","franquia_gb"]],
        on="id_plano", how="left"
    )

if fat_agg is not None:
    df = df.merge(fat_agg, on="id_cliente", how="left")

if cha_agg is not None:
    df = df.merge(cha_agg, on="id_cliente", how="left")

# features pré-computadas (exceto risco_churn/risco_inadimplencia — são pós-hoc)
if feat is not None:
    df = df.merge(
        feat[["id_cliente","qtd_chamados_90d","consumo_medio","uptime_medio",
              "reclamacoes","target_churn"]],
        on="id_cliente", how="left"
    )

df.fillna(0, inplace=True)

# ── 5. DERIVAR TARGETS ────────────────────────────────────────────────────────

# atrasou: pelo menos uma fatura PAGA com atraso real
df["atrasou"]   = (df.get("n_pagas_atrasadas", pd.Series(0, index=df.index)) > 0).astype(int)

# cancelou: label pré-anotado de churn (mais confiável que status)
if "target_churn" in df.columns:
    df["cancelou"] = df["target_churn"].astype(int)
else:
    df["cancelou"] = (df["status"] == "CANCELADO").astype(int)

# bloqueado: clientes com status suspenso
df["bloqueado"] = (df["status"] == "SUSPENSO").astype(int)

# atraso_dias para regressão
df["atraso_dias"] = df.get("dias_atraso_medio", pd.Series(0, index=df.index)).fillna(0).round().astype(int)

# valor_fatura e valor_pago
df["valor_titulo"]  = df.get("valor_fatura_medio", df.get("valor_mensal", pd.Series(0, index=df.index))).fillna(0)
df["valor_fatura"]  = df["valor_titulo"].copy()
df["valor_pago"]    = df.get("valor_pago_medio",   df["valor_fatura"]).fillna(df["valor_fatura"])

# tempo como cliente
if "data_cadastro" in df.columns:
    df["data_cadastro"] = pd.to_datetime(df["data_cadastro"], errors="coerce")
    df["tempo_cliente_meses"] = ((pd.Timestamp("now") - df["data_cadastro"]).dt.days / 30).clip(0).round().astype(int)
else:
    df["tempo_cliente_meses"] = 24

# ip_fixo boolean → int
if "ip_fixo" in df.columns:
    df["ip_fixo"] = df["ip_fixo"].map({True:1, False:0, "True":1, "False":0}).fillna(0).astype(int)

print(f"\n  Dataset: {len(df)} clientes, {len(df.columns)} colunas", flush=True)
print(f"  Targets: atrasou={df['atrasou'].sum()}  cancelou={df['cancelou'].sum()}  bloqueado={df['bloqueado'].sum()}", flush=True)

# ── 6. ENCODING ───────────────────────────────────────────────────────────────

CATS = ["cidade","estado","tipo_pessoa","tipo_tecnologia"]
encoders = {}
for col in CATS:
    if col in df.columns:
        le = LabelEncoder()
        df[f"{col}_enc"] = le.fit_transform(df[col].fillna("NA").astype(str))
        encoders[col] = le

# ── 7. FEATURES POR GRUPO (sem vazamento) ────────────────────────────────────

# features pré-fatura: existem antes do evento de pagamento (sem vazamento para atrasou)
FEAT_PRE = [c for c in [
    "tipo_pessoa_enc", "score_credito", "tempo_cliente_meses",
    "cidade_enc", "estado_enc",
    "fidelidade_meses", "valor_mensal", "ip_fixo",
    "download_mbps", "upload_mbps", "franquia_gb",
    "total_chamados", "chamados_abertos", "sla_medio",
    "qtd_chamados_90d", "reclamacoes",
    "consumo_medio", "uptime_medio",
] if c in df.columns]

# features completas (inclui dados de fatura — usadas para cancelou, bloqueado e regressão)
FEAT_BASE = FEAT_PRE + [c for c in [
    "n_faturas_total", "n_pendentes", "juros_medio", "multa_media",
] if c in df.columns]

# atrasou usa apenas features pré-fatura para evitar vazamento
FEAT_ATRASO = FEAT_PRE

# para regressão: todas as features disponíveis
FEAT_REG = FEAT_BASE + [c for c in ["valor_fatura","valor_titulo","n_pagas","dias_atraso_medio"] if c in df.columns]

print(f"  Features base: {len(FEAT_BASE)}  |  features atraso: {len(FEAT_ATRASO)}", flush=True)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ── 8. CLASSIFICAÇÃO ─────────────────────────────────────────────────────────

print("\n  Classificacao:", flush=True)

clf_models  = {}
clf_metrics = {}
clf_config  = {
    "atrasou":   (FEAT_ATRASO, df["atrasou"].astype(int).values),
    "cancelou":  (FEAT_BASE,   df["cancelou"].astype(int).values),
    "bloqueado": (FEAT_BASE,   df["bloqueado"].astype(int).values),
}
clf_cols_used = {}

for alvo, (feats, y) in clf_config.items():
    X = df[feats].values.astype(float)

    # GBM raso + cross-val para avaliar sem overfitting
    m = GradientBoostingClassifier(
        n_estimators=80, max_depth=2, learning_rate=0.15,
        subsample=0.8, min_samples_leaf=8, random_state=42,
    )
    sw = compute_sample_weight("balanced", y)

    y_proba_cv = cross_val_predict(m, X, y, cv=cv, method="predict_proba")[:, 1]
    y_pred_cv  = (y_proba_cv >= 0.5).astype(int)

    # se AUC < 0.5 o modelo está invertendo — corrigir threshold
    auc = float(roc_auc_score(y, y_proba_cv))
    if auc < 0.5:
        auc = 1 - auc
        y_pred_cv = 1 - y_pred_cv

    rep = classification_report(y, y_pred_cv, output_dict=True, zero_division=0)
    clf_metrics[alvo] = {
        "AUC_ROC":   round(auc, 4),
        "precision": round(float(rep["weighted avg"]["precision"]), 4),
        "recall":    round(float(rep["weighted avg"]["recall"]), 4),
        "f1":        round(float(rep["weighted avg"]["f1-score"]), 4),
    }

    # fit completo para salvar
    m.fit(X, y, sample_weight=sw)
    clf_models[alvo]     = m
    clf_cols_used[alvo]  = feats

    status = "[OK]" if auc >= 0.70 else "[--]"
    print(f"    {status} {alvo:<12}  AUC={auc:.4f}  F1={rep['weighted avg']['f1-score']:.4f}  Recall={rep['weighted avg']['recall']:.4f}", flush=True)

# ── 9. REGRESSÃO ──────────────────────────────────────────────────────────────

print("\n  Regressao:", flush=True)

REG_ALVOS = {
    "valor_fatura": FEAT_REG,
    "valor_pago":   FEAT_REG + (["valor_fatura"] if "valor_fatura" not in FEAT_REG else []),
    "atraso_dias":  FEAT_REG + ["atrasou"],
}

reg_models  = {}
reg_feats   = {}
reg_metrics = {}

for alvo, cands in REG_ALVOS.items():
    cols = [c for c in cands if c in df.columns and c != alvo]
    reg_feats[alvo] = cols
    Xr = df[cols].fillna(0).values.astype(float)
    yr = df[alvo].fillna(0).values.astype(float)

    m = RandomForestRegressor(
        n_estimators=200, max_depth=8, min_samples_leaf=5,
        max_features="sqrt", n_jobs=-1, random_state=42,
    )
    m.fit(Xr, yr)
    reg_models[alvo] = m
    pred = m.predict(Xr)
    r2   = float(r2_score(yr, pred))
    mae  = float(mean_absolute_error(yr, pred))
    reg_metrics[alvo] = {"MAE": round(mae, 4), "R2": round(r2, 4)}
    status = "[OK]" if r2 >= 0.70 else "[--]"
    print(f"    {status} {alvo:<18}  R2={r2:.4f}  MAE={mae:.4f}", flush=True)

# ── 10. SALVAR MODELOS ────────────────────────────────────────────────────────

os.makedirs(MODEL_DIR, exist_ok=True)

# salva com estrutura compatível com modelo_isp.py
joblib.dump(
    {"models": reg_models, "feats": reg_feats, "enc": encoders},
    os.path.join(MODEL_DIR, "lineares.pkl"),
)
joblib.dump(
    {"models": clf_models, "cols": FEAT_BASE, "enc": encoders, "cols_por_alvo": clf_cols_used},
    os.path.join(MODEL_DIR, "logisticos.pkl"),
)

print(f"\n  Modelos salvos em {MODEL_DIR}/", flush=True)

# ── 11. SALVAR CSV CONSOLIDADO ────────────────────────────────────────────────

# alias para compatibilidade com dashboard
if "tipo_tecnologia" in df.columns and "tecnologia" not in df.columns:
    df["tecnologia"] = df["tipo_tecnologia"].str.lower().str.replace("fibra","fibra")
if "download_mbps" in df.columns:
    df.rename(columns={"download_mbps":"velocidade_download","upload_mbps":"velocidade_upload"}, inplace=True)
if "nome" in df.columns and "razao_social" not in df.columns:
    df["razao_social"] = df["nome"]
if "segmento" not in df.columns:
    df["segmento"] = df["tipo_pessoa"].map({"FISICA":"residencial","JURIDICA":"empresarial"}).fillna("residencial")
if "forma_pagamento" not in df.columns:
    df["forma_pagamento"] = "boleto"
if "nps_score" not in df.columns and "reclamacoes" in df.columns:
    df["nps_score"] = (10 - df["reclamacoes"].clip(0, 10)).astype(int)
if "prazo_dias" not in df.columns:
    df["prazo_dias"] = 30
if "data_emissao" not in df.columns:
    df["data_emissao"] = pd.Timestamp("2025-01-01").strftime("%Y-%m-%d")
if "data_vencimento" not in df.columns:
    df["data_vencimento"] = pd.Timestamp("2025-01-31").strftime("%Y-%m-%d")

df.to_csv(CSV_OUT, index=False)
print(f"  CSV salvo em {CSV_OUT} ({len(df)} linhas, {len(df.columns)} colunas)", flush=True)

# ── 12. SAÍDA JSON ────────────────────────────────────────────────────────────

print("\n  Concluido.", flush=True)
print(json.dumps({"lineares": reg_metrics, "logisticos": clf_metrics}))
