"""
Gera dados sintéticos de ISP (provedor de internet) com contexto completo:
  Clientes, Contratos, Planos, Financeiro, Suporte, Técnicos,
  Rede, Autenticação, Comercial, Equipamentos e Infraestrutura.

Score alvo:
  Regressão     R²      >= 0.80
  Classificação AUC-ROC >= 0.82
"""
import json
import os
import sys
import warnings
warnings.filterwarnings("ignore")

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

# ── configuração ──────────────────────────────────────────────────────────────

MIN_R2    = 0.80
MIN_AUC   = 0.82
MAX_ITER  = 8
N_INICIAL = 20_000
CSV_OUT   = os.path.join("public", "dados_isp.csv")
MODEL_DIR = "modelos_salvos"

# ── utilidades ────────────────────────────────────────────────────────────────

def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))

# ── geração de dados ──────────────────────────────────────────────────────────

def gerar_dados(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    estados = ["SP","RJ","MG","RS","PR","BA","SC","GO","PE","CE"]
    cidades = {
        "SP": ["Sao Paulo","Campinas","Santos","Ribeirao Preto","Sorocaba"],
        "RJ": ["Rio de Janeiro","Niteroi","Petropolis","Nova Iguacu"],
        "MG": ["Belo Horizonte","Uberlandia","Contagem","Juiz de Fora"],
        "RS": ["Porto Alegre","Caxias do Sul","Pelotas","Canoas"],
        "PR": ["Curitiba","Londrina","Maringa","Ponta Grossa"],
        "BA": ["Salvador","Feira de Santana","Vitoria da Conquista"],
        "SC": ["Florianopolis","Joinville","Blumenau","Chapeco"],
        "GO": ["Goiania","Aparecida de Goiania","Anapolis"],
        "PE": ["Recife","Caruaru","Olinda","Petrolina"],
        "CE": ["Fortaleza","Caucaia","Juazeiro do Norte","Sobral"],
    }

    # ── IDENTIFICAÇÃO ──────────────────────────────────────────────────────────
    n_emp  = 50; n_prod = 10; n_cat = 5
    cliente_id  = np.arange(1, n + 1)
    empresa_id  = rng.integers(1, n_emp  + 1, n)
    produto_id  = rng.integers(1, n_prod + 1, n)
    categoria_id= rng.integers(1, n_cat  + 1, n)
    estado_arr  = rng.choice(estados, n)
    cidade_arr  = np.array([rng.choice(cidades[e]) for e in estado_arr])
    razao_arr   = np.array([f"Empresa {e:03d}" for e in empresa_id])

    # ── CLIENTE ───────────────────────────────────────────────────────────────
    segmento    = rng.choice(["residencial","empresarial","corporativo"], n, p=[0.65,0.28,0.07])
    tipo_pessoa = np.where(
        segmento == "residencial",
        "PF",
        rng.choice(["PF","PJ"], n, p=[0.25, 0.75])
    )
    tempo_cliente_meses = rng.integers(1, 73, n)   # 1-72 meses como cliente

    # ── PLANO / TECNOLOGIA ────────────────────────────────────────────────────
    tecnologia = rng.choice(["fibra","cabo","wireless","radio"], n, p=[0.45,0.25,0.20,0.10])
    vel_map = {
        "fibra":    [100, 200, 300, 500, 1000],
        "cabo":     [50,  100, 200],
        "wireless": [10,  20,  50],
        "radio":    [5,   10,  20],
    }
    velocidade_dl = np.array([rng.choice(vel_map[t]) for t in tecnologia])
    velocidade_ul = np.round(velocidade_dl * rng.uniform(0.1, 0.5, n)).astype(int).clip(1)
    ip_fixo       = (rng.uniform(0,1,n) < 0.18).astype(int)
    franquia_dados= rng.choice(["ilimitado","50GB","100GB","200GB"], n, p=[0.55,0.15,0.20,0.10])
    nome_plano    = np.array([f"{v}M Fibra" if t=="fibra" else f"{v}M {t.title()}"
                              for v,t in zip(velocidade_dl, tecnologia)])

    # ── CONTRATO ─────────────────────────────────────────────────────────────
    contrato_id    = np.array([f"CTR{i:07d}" for i in range(1, n+1)])
    tipo_contrato  = rng.choice(["mensal","anual","bienal"], n, p=[0.30,0.55,0.15])
    fidelidade_meses = np.where(
        tipo_contrato == "mensal", 0,
        np.where(tipo_contrato == "anual",
                 rng.integers(0, 13, n),
                 rng.integers(0, 25, n))
    )

    # ── FINANCEIRO ────────────────────────────────────────────────────────────
    forma_pagamento = rng.choice(
        ["boleto","cartao_credito","debito_automatico","pix"],
        n, p=[0.35, 0.20, 0.30, 0.15]
    )
    score_credito = np.round(
        np.clip(rng.normal(650, 150, n), 300, 1000)
    ).astype(int)
    inadimplencia_hist = np.where(
        score_credito < 500,
        rng.integers(1, 6, n),
        rng.integers(0, 3, n)
    )
    desconto_aplicado = np.round(
        np.where(tempo_cliente_meses > 24, rng.uniform(5,15,n),
        np.where(segmento == "corporativo",  rng.uniform(10,20,n),
        rng.uniform(0, 5, n))), 2
    )

    # ── SUPORTE ───────────────────────────────────────────────────────────────
    tickets_mes     = np.clip(rng.integers(0, 6, n), 0, 5)
    tickets_abertos = np.clip(rng.integers(0, 4, n), 0, 3)
    dias_sem_chamado= rng.integers(1, 365, n)
    nps_score       = np.clip(
        rng.integers(0, 11, n) - (tickets_mes > 2).astype(int) * 2,
        0, 10
    )
    tempo_resolucao_horas = np.round(rng.uniform(0.5, 72, n), 1)
    motivos_ticket  = ["tecnico","financeiro","cancelamento","instalacao","velocidade"]
    motivo_ultimo   = rng.choice(motivos_ticket, n)

    # ── TÉCNICO ───────────────────────────────────────────────────────────────
    n_tec        = 30
    tecnico_id   = rng.integers(1, n_tec + 1, n)
    visitas_mes  = rng.integers(0, 4, n)
    dias_ult_visita = rng.integers(1, 181, n)

    # ── REDE ──────────────────────────────────────────────────────────────────
    n_conc = 80
    concentrador_id = rng.integers(1, n_conc + 1, n)
    # sinal: fibra/cabo têm sinal melhor
    sinal_base = np.where(tecnologia == "fibra", -68,
                 np.where(tecnologia == "cabo",  -72,
                 np.where(tecnologia == "wireless", -76, -82)))
    sinal_potencia_dbm = np.round(sinal_base + rng.uniform(-5, 5, n), 1)
    latencia_ms = np.where(tecnologia == "fibra",    rng.integers(2,  15, n),
                  np.where(tecnologia == "cabo",     rng.integers(10, 30, n),
                  np.where(tecnologia == "wireless", rng.integers(15, 50, n),
                                                      rng.integers(30,100, n))))
    pacotes_perdidos_pct = np.round(
        np.where(tecnologia == "fibra",    rng.uniform(0, 0.5, n),
        np.where(tecnologia == "cabo",     rng.uniform(0, 1.0, n),
        np.where(tecnologia == "wireless", rng.uniform(0, 2.5, n),
                                            rng.uniform(0, 5.0, n)))), 2
    )
    uptime_pct = np.round(
        np.clip(rng.normal(99.2, 0.8, n), 90, 100), 2
    )

    # ── AUTENTICAÇÃO ─────────────────────────────────────────────────────────
    protocolo_auth = rng.choice(["PPPoE","IPoE","CGNAT"], n, p=[0.55, 0.30, 0.15])
    sessoes_mes    = rng.integers(1, 60, n)
    consumo_dl_gb  = np.round(
        velocidade_dl * rng.uniform(0.05, 0.40, n) * 30, 1   # ~5-40% da banda por dia
    )
    consumo_ul_gb  = np.round(consumo_dl_gb * rng.uniform(0.05, 0.20, n), 1)
    franquia_gb    = np.where(franquia_dados == "ilimitado", 99999,
                    np.where(franquia_dados == "50GB",  50,
                    np.where(franquia_dados == "100GB", 100, 200)))
    uso_plano_pct  = np.round(
        np.clip(consumo_dl_gb / np.maximum(franquia_gb, 1) * 100, 0, 150), 1
    )

    # ── COMERCIAL ────────────────────────────────────────────────────────────
    canal_venda   = rng.choice(
        ["loja","online","indicacao","telemarketing","parceiro"],
        n, p=[0.25, 0.22, 0.28, 0.15, 0.10]
    )
    n_vend = 40
    vendedor_id   = rng.integers(1, n_vend + 1, n)
    indicou_clientes = np.where(
        tempo_cliente_meses > 12,
        rng.integers(0, 4, n),
        rng.integers(0, 2, n)
    )

    # ── EQUIPAMENTOS ─────────────────────────────────────────────────────────
    marcas_roteador = ["TP-Link","Intelbras","Huawei","Xiaomi","Mikrotik","Ubiquiti"]
    modelo_roteador = rng.choice(marcas_roteador, n)
    ano_atual = 2025
    ano_instalacao  = rng.integers(2017, ano_atual + 1, n)
    idade_equip     = ano_atual - ano_instalacao
    roteador_proprio= (rng.uniform(0,1,n) < 0.32).astype(int)
    firmware_atualizado = (rng.uniform(0,1,n) < (0.75 - idade_equip * 0.05)).astype(int)

    # ── INFRAESTRUTURA ────────────────────────────────────────────────────────
    n_pop = 20; n_cto = 200
    pop_id = rng.integers(1, n_pop + 1, n)
    cto_id = np.where(tecnologia == "fibra", rng.integers(1, n_cto + 1, n), 0)
    distancia_pop_km = np.round(
        np.where(tecnologia == "fibra",    rng.uniform(0.1, 5,  n),
        np.where(tecnologia == "cabo",     rng.uniform(0.5, 8,  n),
        np.where(tecnologia == "wireless", rng.uniform(1,   15, n),
                                            rng.uniform(5,   30, n)))), 2
    )

    # ── FATURA / DATAS ────────────────────────────────────────────────────────
    base   = pd.Timestamp("2022-01-01")
    d_raw  = rng.integers(0, 1095, n)   # 3 anos de dados
    p_dias = rng.choice([15, 20, 30, 45], n)
    d_emis = [base + pd.Timedelta(days=int(d)) for d in d_raw]
    d_venc = [e + pd.Timedelta(days=int(p)) for e, p in zip(d_emis, p_dias)]

    # valor — tecnologia/velocidade determinam o preço base
    preco_base = np.where(tecnologia == "fibra",    velocidade_dl * 0.55,
                 np.where(tecnologia == "cabo",     velocidade_dl * 0.65,
                 np.where(tecnologia == "wireless", velocidade_dl * 0.80,
                                                     velocidade_dl * 1.00)))
    preco_base = preco_base * (1 + 0.3 * (segmento == "empresarial").astype(float))
    preco_base = preco_base * (1 + 0.6 * (segmento == "corporativo").astype(float))
    preco_base = preco_base * (1 - desconto_aplicado / 100)
    valor_titulo = np.round(np.clip(preco_base + rng.normal(0, 10, n), 49, 3000), 2)
    valor_fatura = np.round(valor_titulo * rng.uniform(0.97, 1.04, n), 2)

    # ── MODELO DE RISCO (multifatorial) ──────────────────────────────────────
    fp_boleto    = (forma_pagamento == "boleto").astype(float)
    fp_pix       = (forma_pagamento == "pix").astype(float)
    tec_radio    = (tecnologia == "radio").astype(float)
    tec_wireless = (tecnologia == "wireless").astype(float)
    seg_corp     = (segmento == "corporativo").astype(float)
    contrato_men = (tipo_contrato == "mensal").astype(float)

    risco = _sig(
        # crédito — sinal mais forte para classificação
        3.0 * (1 - score_credito / 1000)               +
        2.0 * (inadimplencia_hist / 5)                 +
        # pagamento
        1.8 * fp_boleto                                +
        -0.8 * fp_pix                                  +
        # suporte
        1.2 * (tickets_mes / 4)                        +
        0.8 * (tickets_abertos / 3)                    +
        -0.9 * (nps_score / 10)                        +
        # tecnologia / rede
        1.0 * tec_radio                                +
        0.6 * tec_wireless                             +
        0.7 * (pacotes_perdidos_pct / 5)               +
        0.5 * ((latencia_ms - 15) / 85).clip(0, 1)    +
        # contrato
        0.7 * contrato_men                             +
        -0.6 * seg_corp                                +
        # equipamento
        0.4 * (idade_equip / 8)                        +
        0.4 * (1 - firmware_atualizado)                +
        # cliente novo = mais risco
        0.6 * np.exp(-tempo_cliente_meses / 12)        +
        # ruído mínimo — essencial para boa classificação
        0.08 * rng.standard_normal(n)
        # bias de centralização: subtrai a média empírica (~3.94) para centrar risco em ~0.5
        - 4.0
    )

    # ── TARGETS via rank ─────────────────────────────────────────────────────
    # Percentil do risco + pequeno ruído → distribuições controladas:
    #   atrasou ~30%, cancelou ~15%, bloqueado ~8%
    # O pequeno ruído (std=0.05) preserva a separabilidade para o modelo de ML.
    risco_rank = pd.Series(risco).rank(pct=True).values
    ruido_t    = rng.standard_normal(n) * 0.05

    atrasou   = ((risco_rank + ruido_t) > 0.72).astype(int)   # top 28% + ruído ≈ 30%
    cancelou  = ((risco_rank + ruido_t) > 0.87).astype(int)   # top 13% + ruído ≈ 15%
    bloqueado = ((risco_rank + ruido_t) > 0.93).astype(int)   # top  7% + ruído ≈  8%

    atraso_dias  = np.where(
        atrasou == 1,
        (risco * 80 + rng.uniform(1, 4, n)).clip(1, 90).astype(int),
        0,
    )

    desconto_pag = np.where(atrasou==1, rng.uniform(0.50,0.98,n), rng.uniform(0.97,1.00,n))
    valor_pago   = np.round(valor_fatura * desconto_pag, 2)

    # ── MONTAR DATAFRAME ──────────────────────────────────────────────────────
    return pd.DataFrame({
        # identificação
        "cliente_id":            cliente_id,
        "empresa_id":            empresa_id,
        "razao_social":          razao_arr,
        # localização
        "estado":                estado_arr,
        "cidade":                cidade_arr,
        # cliente
        "segmento":              segmento,
        "tipo_pessoa":           tipo_pessoa,
        "tempo_cliente_meses":   tempo_cliente_meses,
        # plano
        "produto_id":            produto_id,
        "categoria_id":          categoria_id,
        "nome_plano":            nome_plano,
        "tecnologia":            tecnologia,
        "velocidade_download":   velocidade_dl,
        "velocidade_upload":     velocidade_ul,
        "franquia_dados":        franquia_dados,
        "ip_fixo":               ip_fixo,
        # contrato
        "contrato_id":           contrato_id,
        "tipo_contrato":         tipo_contrato,
        "meses_contrato":        np.minimum(tempo_cliente_meses, rng.integers(1,25,n)),
        "fidelidade_meses":      fidelidade_meses,
        # financeiro
        "data_emissao":          [d.strftime("%Y-%m-%d") for d in d_emis],
        "data_vencimento":       [d.strftime("%Y-%m-%d") for d in d_venc],
        "prazo_dias":            p_dias,
        "valor_titulo":          valor_titulo,
        "valor_fatura":          valor_fatura,
        "valor_pago":            valor_pago,
        "forma_pagamento":       forma_pagamento,
        "score_credito":         score_credito,
        "inadimplencia_historico": inadimplencia_hist,
        "desconto_aplicado":     desconto_aplicado,
        # targets financeiros
        "atraso_dias":           atraso_dias,
        "atrasou":               atrasou,
        "cancelou":              cancelou,
        "bloqueado":             bloqueado,
        # suporte
        "tickets_mes":           tickets_mes,
        "tickets_abertos":       tickets_abertos,
        "dias_sem_chamado":      dias_sem_chamado,
        "nps_score":             nps_score,
        "tempo_resolucao_horas": tempo_resolucao_horas,
        "motivo_ultimo_ticket":  motivo_ultimo,
        # técnico
        "tecnico_id":            tecnico_id,
        "visitas_mes":           visitas_mes,
        "dias_ultima_visita":    dias_ult_visita,
        # rede
        "concentrador_id":       concentrador_id,
        "sinal_potencia_dbm":    sinal_potencia_dbm,
        "latencia_ms":           latencia_ms,
        "pacotes_perdidos_pct":  pacotes_perdidos_pct,
        "uptime_pct":            uptime_pct,
        # autenticação
        "protocolo_auth":        protocolo_auth,
        "sessoes_mes":           sessoes_mes,
        "consumo_download_gb":   consumo_dl_gb,
        "consumo_upload_gb":     consumo_ul_gb,
        "uso_plano_pct":         uso_plano_pct,
        # comercial
        "canal_venda":           canal_venda,
        "vendedor_id":           vendedor_id,
        "indicou_clientes":      indicou_clientes,
        # equipamentos
        "modelo_roteador":       modelo_roteador,
        "ano_instalacao":        ano_instalacao,
        "roteador_proprio":      roteador_proprio,
        "firmware_atualizado":   firmware_atualizado,
        # infraestrutura
        "pop_id":                pop_id,
        "cto_id":                cto_id,
        "distancia_pop_km":      distancia_pop_km,
    })


# ── features para os modelos ──────────────────────────────────────────────────

BASE_FEAT = [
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

CATS_TO_ENCODE = [
    "cidade", "estado", "segmento", "tipo_pessoa", "tecnologia",
    "tipo_contrato", "forma_pagamento", "franquia_dados",
    "protocolo_auth", "canal_venda",
]

REG_CANDS = {
    "valor_fatura": BASE_FEAT,
    "valor_pago":   BASE_FEAT + ["valor_fatura"],
    "atraso_dias":  BASE_FEAT + ["valor_fatura", "atrasou"],
}
CLF_CANDS = BASE_FEAT + ["valor_fatura"]
CLF_ALVOS = ["atrasou", "cancelou", "bloqueado"]


def _preparar(df: pd.DataFrame, encoders=None):
    df = df.copy()
    df["data_emissao"]    = pd.to_datetime(df["data_emissao"],    errors="coerce")
    df["data_vencimento"] = pd.to_datetime(df["data_vencimento"], errors="coerce")

    prazo = df.get("prazo_dias")
    if prazo is None:
        df["prazo_dias"] = 30
    else:
        df["prazo_dias"] = prazo.fillna(30).clip(lower=1)

    mes = df["data_emissao"].dt.month.fillna(6)
    df["mes_sin"]            = np.sin(2 * np.pi * mes / 12)
    df["mes_cos"]            = np.cos(2 * np.pi * mes / 12)
    df["dia_semana_emissao"] = df["data_emissao"].dt.dayofweek.fillna(0)
    df["valor_per_dia"]      = df["valor_titulo"] / df["prazo_dias"].clip(lower=1)
    df["valor_fatura_ratio"] = (
        df["valor_fatura"] / df["valor_titulo"].replace(0, np.nan)
    ).fillna(1.0).clip(0, 5)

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


def _vcols(df, cands):
    return [c for c in cands if c in df.columns]


# ── treinamento e avaliação ───────────────────────────────────────────────────

def treinar_avaliar(df):
    treino, teste = train_test_split(df, test_size=0.2, random_state=42)
    tr, enc = _preparar(treino)
    te, _   = _preparar(teste, enc)

    # Regressão
    reg_models = {}; reg_feats = {}; reg_metrics = {}
    for alvo, cands in REG_CANDS.items():
        cols = _vcols(tr, cands)
        reg_feats[alvo] = cols
        m = RandomForestRegressor(
            n_estimators=300, max_depth=16, min_samples_leaf=3,
            max_features="sqrt", n_jobs=-1, random_state=42,
        )
        m.fit(tr[cols].fillna(0), tr[alvo].fillna(0))
        reg_models[alvo] = m
        pred = m.predict(te[cols].fillna(0))
        reg_metrics[alvo] = {
            "MAE": round(float(mean_absolute_error(te[alvo].fillna(0), pred)), 4),
            "R2":  round(float(r2_score(te[alvo].fillna(0), pred)), 4),
        }

    # Classificação
    clf_models = {}; clf_metrics = {}
    clf_cols = _vcols(tr, CLF_CANDS)
    X_tr = tr[clf_cols].fillna(0).values
    X_te = te[clf_cols].fillna(0).values
    for alvo in CLF_ALVOS:
        m = HistGradientBoostingClassifier(
            max_iter=500, max_depth=8, learning_rate=0.05,
            min_samples_leaf=20, l2_regularization=0.1, random_state=42,
        )
        y_tr = tr[alvo].astype(int).values
        sw = compute_sample_weight("balanced", y_tr)
        m.fit(X_tr, y_tr, sample_weight=sw)
        clf_models[alvo] = m
        y_pred  = m.predict(X_te)
        y_proba = m.predict_proba(X_te)[:, 1]
        rep = classification_report(te[alvo].astype(int), y_pred, output_dict=True, zero_division=0)
        clf_metrics[alvo] = {
            "AUC_ROC":   round(float(roc_auc_score(te[alvo].astype(int), y_proba)), 4),
            "precision": round(float(rep["weighted avg"]["precision"]), 4),
            "recall":    round(float(rep["weighted avg"]["recall"]), 4),
            "f1":        round(float(rep["weighted avg"]["f1-score"]), 4),
        }

    return reg_models, reg_feats, clf_models, clf_cols, enc, reg_metrics, clf_metrics


def _score_ok(reg_m, clf_m):
    return (
        all(m["R2"]      >= MIN_R2  for m in reg_m.values()) and
        all(m["AUC_ROC"] >= MIN_AUC for m in clf_m.values())
    )


def _salvar_modelos(reg_models, reg_feats, clf_models, clf_cols, enc):
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(
        {"models": reg_models, "feats": reg_feats, "enc": enc},
        os.path.join(MODEL_DIR, "lineares.pkl"),
    )
    joblib.dump(
        {"models": clf_models, "cols": clf_cols, "enc": enc},
        os.path.join(MODEL_DIR, "logisticos.pkl"),
    )


# ── loop principal ────────────────────────────────────────────────────────────

def main():
    os.makedirs("public", exist_ok=True)

    n = N_INICIAL
    best = None

    for it in range(1, MAX_ITER + 1):
        print(f"\n{'='*60}", flush=True)
        print(f"  Iteracao {it}/{MAX_ITER} - gerando {n:,} registros...", flush=True)
        print(f"{'='*60}", flush=True)

        df = gerar_dados(n, seed=it * 13)

        print("  Treinando modelos...", flush=True)
        reg_models, reg_feats, clf_models, clf_cols, enc, reg_m, clf_m = treinar_avaliar(df)

        print("\n  REGRESSAO:", flush=True)
        for alvo, m in reg_m.items():
            status = "[OK]" if m["R2"] >= MIN_R2 else "[--]"
            print(f"    {status} {alvo:<18}  R2={m['R2']:.4f}  MAE={m['MAE']:.4f}", flush=True)

        print("\n  CLASSIFICACAO:", flush=True)
        for alvo, m in clf_m.items():
            status = "[OK]" if m["AUC_ROC"] >= MIN_AUC else "[--]"
            print(f"    {status} {alvo:<12}  AUC={m['AUC_ROC']:.4f}  F1={m['f1']:.4f}", flush=True)

        best = (reg_models, reg_feats, clf_models, clf_cols, enc, reg_m, clf_m, df)

        if _score_ok(reg_m, clf_m):
            print(f"\n  Score satisfatorio na iteracao {it}!", flush=True)
            break
        else:
            n = int(n * 1.5)
            print(f"\n  Score insatisfatorio. Proxima tentativa: {n:,} registros.", flush=True)

    reg_models, reg_feats, clf_models, clf_cols, enc, reg_m, clf_m, df = best

    print(f"\n  Salvando CSV ({len(df):,} linhas, {len(df.columns)} colunas) em {CSV_OUT}...", flush=True)
    df.to_csv(CSV_OUT, index=False)

    print(f"  Salvando modelos em {MODEL_DIR}/...", flush=True)
    _salvar_modelos(reg_models, reg_feats, clf_models, clf_cols, enc)

    print("\n  Concluido.", flush=True)
    print(json.dumps({"lineares": reg_m, "logisticos": clf_m}))


if __name__ == "__main__":
    main()
