"""
Gera 4 conjuntos de CSVs adicionais para treinamento do modelo ISP.
Cada conjunto representa um ISP diferente com perfil distinto.

Perfis:
  isp_norte       — Manaus/AM: wireless/radio dominante, inadimplência alta
  isp_sul         — Florianópolis/SC: fibra dominante, baixa inadimplência
  isp_nordeste    — Fortaleza/CE: misto, inadimplência média-alta
  isp_metropolitano — São Paulo/SP: fibra e corporativo, baixa inadimplência

Schema gerado igual ao real (public/):
  clientes.csv, contratos.csv, faturas.csv, chamados.csv,
  planos.csv, enderecos.csv, tecnicos.csv, features_clientes.csv
"""

import os
import random
import string
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

BASE_DIR = "public"


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def _rand_cpf(rng):
    d = rng.integers(0, 10, 11)
    return f"{''.join(map(str,d[:3]))}.{''.join(map(str,d[3:6]))}.{''.join(map(str,d[6:9]))}-{''.join(map(str,d[9:]))}"


def _rand_cnpj(rng):
    d = rng.integers(0, 10, 14)
    return f"{''.join(map(str,d[:2]))}.{''.join(map(str,d[2:5]))}.{''.join(map(str,d[5:8]))}/{''.join(map(str,d[8:12]))}-{''.join(map(str,d[12:]))}"


def _rand_phone(rng):
    ddd = rng.choice([11, 21, 31, 41, 51, 61, 71, 81, 85, 92, 98])
    n1 = rng.integers(90000000, 99999999)
    return f"+55 ({ddd:02d}) {n1}"


def _rand_email(nome: str, rng) -> str:
    parts = nome.lower().split()[:2]
    base = ".".join(parts).replace(" ", "")
    n = rng.integers(1, 999)
    domains = ["gmail.com", "hotmail.com", "yahoo.com.br", "outlook.com", "uol.com.br"]
    return f"{base}{n}@{rng.choice(domains)}"


def _rand_pass(rng, length=10):
    chars = string.ascii_letters + string.digits + "!@#$^&*"
    return "".join(rng.choice(list(chars)) for _ in range(length))


def _rand_login(nome: str, rng) -> str:
    parts = nome.lower().split()
    base = parts[0] if len(parts) == 1 else f"{parts[0]}{parts[-1][:3]}"
    return f"{base}{rng.integers(1,99)}"


def _rand_date(rng, start: str, end: str) -> str:
    s = datetime.strptime(start, "%Y-%m-%d")
    e = datetime.strptime(end, "%Y-%m-%d")
    delta = (e - s).days
    return (s + timedelta(days=int(rng.integers(0, max(delta, 1))))).strftime("%Y-%m-%d")


def _rand_datetime(rng, start: str, end: str) -> str:
    d = _rand_date(rng, start, end)
    h = rng.integers(0, 24)
    m = rng.integers(0, 60)
    s = rng.integers(0, 60)
    return f"{d} {h:02d}:{m:02d}:{s:02d}"


# ── perfis de ISP ─────────────────────────────────────────────────────────────

PROFILES = {
    "isp_norte": {
        "n_clientes": 180,
        "cidades": [("Manaus", "AM"), ("Belém", "PA"), ("Porto Velho", "RO"),
                    ("Macapá", "AP"), ("Boa Vista", "RR")],
        "tecnologias": ["RADIO", "WIRELESS", "FIBRA", "CABO"],
        "tec_probs": [0.38, 0.32, 0.20, 0.10],
        "segmento_probs": [0.70, 0.25, 0.05],   # residencial, empresarial, corporativo
        "score_media": 580, "score_std": 160,
        "default_rate": 0.42,   # inadimplência alta
        "churn_rate": 0.22,
        "bloq_rate": 0.12,
        "lat_range": (-3.5, 2.0), "lon_range": (-73.0, -48.0),
        "n_tecnicos": 8, "n_planos": 7,
        "seed": 101,
    },
    "isp_sul": {
        "n_clientes": 250,
        "cidades": [("Florianópolis", "SC"), ("Joinville", "SC"), ("Porto Alegre", "RS"),
                    ("Caxias do Sul", "RS"), ("Blumenau", "SC"), ("Curitiba", "PR")],
        "tecnologias": ["FIBRA", "CABO", "WIRELESS", "RADIO"],
        "tec_probs": [0.65, 0.22, 0.10, 0.03],
        "segmento_probs": [0.55, 0.35, 0.10],
        "score_media": 710, "score_std": 130,
        "default_rate": 0.18,
        "churn_rate": 0.10,
        "bloq_rate": 0.05,
        "lat_range": (-30.0, -25.0), "lon_range": (-54.0, -48.0),
        "n_tecnicos": 14, "n_planos": 9,
        "seed": 202,
    },
    "isp_nordeste": {
        "n_clientes": 220,
        "cidades": [("Fortaleza", "CE"), ("Recife", "PE"), ("Salvador", "BA"),
                    ("Natal", "RN"), ("João Pessoa", "PB"), ("Maceió", "AL")],
        "tecnologias": ["FIBRA", "WIRELESS", "CABO", "RADIO"],
        "tec_probs": [0.40, 0.28, 0.22, 0.10],
        "segmento_probs": [0.68, 0.27, 0.05],
        "score_media": 620, "score_std": 155,
        "default_rate": 0.35,
        "churn_rate": 0.18,
        "bloq_rate": 0.09,
        "lat_range": (-14.0, -2.0), "lon_range": (-44.0, -34.0),
        "n_tecnicos": 10, "n_planos": 8,
        "seed": 303,
    },
    "isp_metropolitano": {
        "n_clientes": 350,
        "cidades": [("São Paulo", "SP"), ("Campinas", "SP"), ("Santos", "SP"),
                    ("Guarulhos", "SP"), ("São Bernardo do Campo", "SP"), ("Osasco", "SP")],
        "tecnologias": ["FIBRA", "CABO", "WIRELESS", "RADIO"],
        "tec_probs": [0.72, 0.18, 0.08, 0.02],
        "segmento_probs": [0.45, 0.38, 0.17],
        "score_media": 690, "score_std": 140,
        "default_rate": 0.20,
        "churn_rate": 0.11,
        "bloq_rate": 0.06,
        "lat_range": (-24.0, -22.5), "lon_range": (-48.0, -46.0),
        "n_tecnicos": 18, "n_planos": 12,
        "seed": 404,
    },
}

NOMES_PF = [
    "Ana Beatriz", "Carlos Eduardo", "Maria Fernanda", "João Pedro", "Larissa",
    "Rafael", "Juliana", "Marcos", "Patrícia", "Lucas", "Fernanda", "Bruno",
    "Camila", "Diego", "Vanessa", "Rodrigo", "Amanda", "Felipe", "Natalia",
    "Gustavo", "Aline", "Anderson", "Cristina", "Daniel", "Eliane", "Fabio",
    "Gabriela", "Henrique", "Isabel", "Jorge", "Katia", "Leonardo", "Marcia",
    "Nelson", "Olivia", "Paulo", "Renata", "Sergio", "Tatiana", "Ubirajara",
    "Vera", "Wagner", "Ximena", "Yara", "Zelia", "Adriana", "Beatriz", "Claudio",
]

SOBRENOMES = [
    "Silva", "Santos", "Oliveira", "Souza", "Rodrigues", "Ferreira", "Alves",
    "Pereira", "Lima", "Gomes", "Costa", "Ribeiro", "Martins", "Carvalho",
    "Almeida", "Lopes", "Sousa", "Fernandes", "Vieira", "Barbosa", "Rocha",
    "Dias", "Nascimento", "Andrade", "Moreira", "Nunes", "Marques", "Machado",
    "Mendes", "Freitas", "Cardoso", "Ramos", "Gonçalves", "Araújo", "Cruz",
]

NOMES_PJ = [
    "Comercial", "Soluções", "Sistemas", "Tecnologia", "Serviços", "Distribuidora",
    "Construtora", "Indústria", "Consultoria", "Assessoria", "Logística", "Importadora",
    "Exportadora", "Holding", "Transportes", "Saúde", "Educação", "Alimentação",
]

RUAS = [
    "Rua das Flores", "Avenida Brasil", "Rua 7 de Setembro", "Rua Santos Dumont",
    "Avenida Paulista", "Rua Amazonas", "Rua Goiás", "Avenida das Américas",
    "Rua Paraná", "Rua Minas Gerais", "Avenida Atlântica", "Rua 15 de Novembro",
    "Rua Tiradentes", "Avenida JK", "Rua Coronel Fausto", "Avenida Getúlio Vargas",
    "Rua Professor Lima", "Rua Senador Dantas", "Avenida Rio Branco", "Rua Boa Viagem",
]

BAIRROS = [
    "Centro", "Jardim América", "Vila Nova", "Parque Industrial", "Alto da Boa Vista",
    "Boa Viagem", "Pinheiros", "Moema", "Copacabana", "Barra da Tijuca",
    "Meireles", "Aldeota", "Boa Viagem", "Casa Forte", "Pituba",
    "Santa Efigênia", "Funcionários", "Lourdes", "Savassi", "Serra",
]

COMPLEMENTOS = ["", "Apto 12", "Apto 34", "Casa", "Sala 5", "Bloco A", "Apto 101", "Conj. 22"]

CATEGORIAS_CHAMADO = ["LENTIDÃO", "SEM SINAL", "INSTALAÇÃO", "FINANCEIRO", "CANCELAMENTO", "MANUTENÇÃO"]
PRIORIDADES = ["ALTA", "MEDIA", "BAIXA"]
STATUS_CHAMADO = ["ABERTO", "FECHADO", "EM_ATENDIMENTO"]
DESCRICOES = [
    "Cliente relata instabilidade na conexão.",
    "Sem acesso à internet desde ontem.",
    "Velocidade abaixo do contratado.",
    "Solicitação de segunda via de fatura.",
    "Pedido de cancelamento do serviço.",
    "Equipamento com defeito aparente.",
    "Configuração de roteador necessária.",
    "Queda frequente de conexão.",
    "Latência elevada em horário de pico.",
    "Serviço indisponível há mais de 24h.",
]

EQUIPES = ["Infra", "Instalação", "NOC", "Suporte"]


# ── gerador principal ─────────────────────────────────────────────────────────

def gerar_isp(nome_isp: str, profile: dict):
    rng = np.random.default_rng(profile["seed"])
    py_rng = random.Random(profile["seed"])

    n = profile["n_clientes"]
    out_dir = os.path.join(BASE_DIR, nome_isp)
    os.makedirs(out_dir, exist_ok=True)

    # ── PLANOS ────────────────────────────────────────────────────────────────
    n_planos = profile["n_planos"]
    planos_rows = []
    tec_options = profile["tecnologias"]
    tec_probs   = profile["tec_probs"]
    for pid in range(1, n_planos + 1):
        tec = rng.choice(tec_options, p=tec_probs)
        if tec == "FIBRA":
            dl = rng.choice([100, 200, 300, 500, 700, 1000])
        elif tec == "CABO":
            dl = rng.choice([50, 100, 200])
        elif tec == "WIRELESS":
            dl = rng.choice([20, 30, 50])
        else:
            dl = rng.choice([5, 10, 20])
        ul = int(dl * rng.uniform(0.25, 0.60))
        preco = round(float(dl * (0.45 if tec == "FIBRA" else 0.60 if tec == "CABO" else 0.85) + rng.uniform(-10, 30)), 2)
        preco = max(39.90, preco)
        franquia = rng.choice([100, 200, 500, 1000, 2000, 5000])
        nome_plano = f"{dl}MB {tec.capitalize()}"
        planos_rows.append({
            "id_plano": pid,
            "nome": nome_plano,
            "download_mbps": dl,
            "upload_mbps": ul,
            "valor": preco,
            "tipo_tecnologia": tec,
            "franquia_gb": int(franquia),
        })
    df_planos = pd.DataFrame(planos_rows)
    df_planos.to_csv(os.path.join(out_dir, "planos.csv"), index=False)

    # ── TÉCNICOS ──────────────────────────────────────────────────────────────
    n_tec = profile["n_tecnicos"]
    tec_rows = []
    for tid in range(1, n_tec + 1):
        nome_t = f"{py_rng.choice(NOMES_PF)} {py_rng.choice(SOBRENOMES)}"
        tec_rows.append({
            "id_tecnico": tid,
            "nome": nome_t,
            "equipe": py_rng.choice(EQUIPES),
            "status": "ATIVO",
            "produtividade_score": round(py_rng.uniform(10, 99), 2),
        })
    df_tecnicos = pd.DataFrame(tec_rows)
    df_tecnicos.to_csv(os.path.join(out_dir, "tecnicos.csv"), index=False)

    # ── ENDEREÇOS ─────────────────────────────────────────────────────────────
    end_rows = []
    cidade_estado_pairs = profile["cidades"]
    for eid in range(1, n + 1):
        cidade, estado = py_rng.choice(cidade_estado_pairs)
        cep_num = py_rng.randint(10000000, 99999999)
        cep = f"{cep_num:08d}"
        end_rows.append({
            "id_endereco": eid,
            "cep": cep,
            "rua": py_rng.choice(RUAS),
            "numero": py_rng.randint(1, 5000),
            "bairro": py_rng.choice(BAIRROS),
            "cidade": cidade,
            "estado": estado,
            "complemento": py_rng.choice(COMPLEMENTOS),
        })
    df_end = pd.DataFrame(end_rows)
    df_end.to_csv(os.path.join(out_dir, "enderecos.csv"), index=False)

    # ── CLIENTES ──────────────────────────────────────────────────────────────
    seg_probs = profile["segmento_probs"]
    score_media = profile["score_media"]
    score_std   = profile["score_std"]
    default_rate = profile["default_rate"]
    churn_rate   = profile["churn_rate"]
    bloq_rate    = profile["bloq_rate"]

    segmentos   = rng.choice(["residencial", "empresarial", "corporativo"], n, p=seg_probs)
    tipo_pessoa = np.where(segmentos == "residencial", "FISICA",
                  np.where(rng.uniform(0,1,n) < 0.85, "JURIDICA", "FISICA"))
    score_arr   = np.clip(rng.normal(score_media, score_std, n), 300, 1000).round(2)

    # risco centrado: o logit sem bias tem média ~1.4, subtraímos 2.0 para centrar em ~0
    risco_logit = (
        3.5 * (1 - score_arr / 1000) +
        0.6 * rng.standard_normal(n) -
        1.5 * (segmentos == "corporativo").astype(float) -
        0.5 * (segmentos == "empresarial").astype(float)
        - 2.0
    )
    risco_base = _sig(risco_logit)

    # status do cliente via quantis para controlar as taxas exatas
    risco_rank = pd.Series(risco_base).rank(pct=True).values
    bloq_mask = risco_rank >= (1 - bloq_rate)
    can_mask  = (~bloq_mask) & (risco_rank >= (1 - bloq_rate - churn_rate))
    status_arr = np.where(bloq_mask, "SUSPENSO", np.where(can_mask, "CANCELADO", "ATIVO"))

    lat_min, lat_max = profile["lat_range"]
    lon_min, lon_max = profile["lon_range"]
    lats = rng.uniform(lat_min, lat_max, n).round(6)
    lons = rng.uniform(lon_min, lon_max, n).round(6)

    cli_rows = []
    nomes_gerados = []
    for i in range(n):
        if tipo_pessoa[i] == "FISICA":
            nome = f"{py_rng.choice(NOMES_PF)} {py_rng.choice(SOBRENOMES)}"
            cpf = _rand_cpf(rng)
            nasc = _rand_date(rng, "1955-01-01", "2005-12-31")
        else:
            nome = f"{py_rng.choice(NOMES_PJ)} {py_rng.choice(SOBRENOMES)} Ltda"
            cpf = _rand_cnpj(rng)
            nasc = ""
        nomes_gerados.append(nome)
        cli_rows.append({
            "id_cliente": i + 1,
            "nome": nome,
            "cpf_cnpj": cpf,
            "tipo_pessoa": tipo_pessoa[i],
            "data_nascimento": nasc,
            "telefone": _rand_phone(rng),
            "email": _rand_email(nome, rng),
            "status": status_arr[i],
            "data_cadastro": _rand_datetime(rng, "2020-01-01", "2026-01-01"),
            "score_credito": score_arr[i],
            "id_endereco": i + 1,
            "latitude": lats[i],
            "longitude": lons[i],
        })
    df_cli = pd.DataFrame(cli_rows)
    df_cli.to_csv(os.path.join(out_dir, "clientes.csv"), index=False)

    # ── CONTRATOS ─────────────────────────────────────────────────────────────
    plano_ids = rng.integers(1, n_planos + 1, n)
    fidelidade = rng.choice([0, 6, 12, 24], n, p=[0.20, 0.20, 0.40, 0.20])
    plano_vals = {row["id_plano"]: row["valor"] for row in planos_rows}

    con_rows = []
    for i in range(n):
        pid = int(plano_ids[i])
        fid = int(fidelidade[i])
        ativ = _rand_date(rng, "2021-01-01", "2025-12-01")
        cancel = ""
        s = status_arr[i]
        if s == "CANCELADO":
            try:
                cancel = _rand_date(rng, ativ, "2026-03-01")
            except Exception:
                cancel = ativ
        valor_m = round(float(plano_vals.get(pid, 100.0)) * rng.uniform(0.90, 1.15), 2)
        login = _rand_login(nomes_gerados[i], rng)
        senha = _rand_pass(rng)
        con_rows.append({
            "id_contrato": i + 1,
            "id_cliente": i + 1,
            "id_plano": pid,
            "data_ativacao": ativ,
            "data_cancelamento": cancel,
            "fidelidade_meses": fid,
            "status": s,
            "valor_mensal": valor_m,
            "ip_fixo": bool(rng.uniform(0,1) < 0.15),
            "login_pppoe": login,
            "senha_pppoe": senha,
        })
    df_con = pd.DataFrame(con_rows)
    df_con.to_csv(os.path.join(out_dir, "contratos.csv"), index=False)

    # ── FATURAS ───────────────────────────────────────────────────────────────
    n_fat = n * 3   # ~3 faturas por cliente
    fat_rows = []
    for fid in range(1, n_fat + 1):
        cid = int(rng.integers(1, n + 1))
        con_id = cid   # 1:1 simplificado
        venc = _rand_date(rng, "2024-01-01", "2026-06-01")
        valor_fat = round(float(df_con.iloc[cid-1]["valor_mensal"]) * rng.uniform(0.95, 1.10), 2)

        # decide status baseado no risco do cliente
        r = float(risco_base[cid - 1])
        if rng.uniform(0,1) < r * default_rate * 2:
            status_fat = "PENDENTE"
            pag = ""
            juros = round(float(valor_fat * rng.uniform(0.01, 0.05)), 2)
            multa = round(float(valor_fat * rng.uniform(0.005, 0.02)), 2)
        else:
            status_fat = "PAGO"
            # pago: às vezes com atraso
            venc_dt = datetime.strptime(venc, "%Y-%m-%d")
            if rng.uniform(0,1) < r * 0.5:
                dias_atraso = int(rng.integers(1, 60))
                pag_dt = venc_dt + timedelta(days=dias_atraso)
            else:
                pag_dt = venc_dt - timedelta(days=int(rng.integers(0, 5)))
            pag = pag_dt.strftime("%Y-%m-%d")
            juros = round(float(valor_fat * rng.uniform(0, 0.02)), 2)
            multa = round(float(valor_fat * rng.uniform(0, 0.01)), 2)
        fat_rows.append({
            "id_fatura": fid,
            "id_cliente": cid,
            "id_contrato": con_id,
            "vencimento": venc,
            "pagamento": pag,
            "valor": valor_fat,
            "juros": juros,
            "multa": multa,
            "status": status_fat,
        })
    df_fat = pd.DataFrame(fat_rows)
    df_fat.to_csv(os.path.join(out_dir, "faturas.csv"), index=False)

    # ── CHAMADOS ──────────────────────────────────────────────────────────────
    n_cha = n * 2
    cha_rows = []
    for chid in range(1, n_cha + 1):
        cid = int(rng.integers(1, n + 1))
        tid = int(rng.integers(1, n_tec + 1))
        s_cha = py_rng.choice(STATUS_CHAMADO)
        abertura = _rand_datetime(rng, "2025-01-01", "2026-05-01")
        if s_cha == "FECHADO":
            abertura_dt = datetime.strptime(abertura, "%Y-%m-%d %H:%M:%S")
            fechamento_dt = abertura_dt + timedelta(hours=float(rng.uniform(1, 240)))
            fechamento = fechamento_dt.strftime("%Y-%m-%d %H:%M:%S")
            sla = int((fechamento_dt - abertura_dt).total_seconds() / 60)
        else:
            fechamento = ""
            sla = int(rng.integers(30, 1440))
        cat = py_rng.choice(CATEGORIAS_CHAMADO)
        # encode categoria com acento para match com o real
        cat_encoded = cat
        cha_rows.append({
            "id_chamado": chid,
            "id_cliente": cid,
            "id_tecnico": tid,
            "categoria": cat_encoded,
            "prioridade": py_rng.choice(PRIORIDADES),
            "status": s_cha,
            "abertura": abertura,
            "fechamento": fechamento,
            "SLA_minutos": sla,
            "descricao": py_rng.choice(DESCRICOES),
        })
    df_cha = pd.DataFrame(cha_rows)
    df_cha.to_csv(os.path.join(out_dir, "chamados.csv"), index=False)

    # ── FEATURES CLIENTES ─────────────────────────────────────────────────────
    # Agrega chamados e faturas para derivar features reais
    fat_pago = df_fat[df_fat["status"] == "PAGO"].copy()
    fat_pago["venc_dt"] = pd.to_datetime(fat_pago["vencimento"], errors="coerce")
    fat_pago["pag_dt"]  = pd.to_datetime(fat_pago["pagamento"],  errors="coerce")
    fat_pago["dias_atraso"] = (fat_pago["pag_dt"] - fat_pago["venc_dt"]).dt.days.clip(lower=0)

    media_atraso = fat_pago.groupby("id_cliente")["dias_atraso"].mean().rename("media_atraso_pagamento")
    qtd_chamados_map = df_cha.groupby("id_cliente")["id_chamado"].count().rename("qtd_chamados_90d")

    # target_churn via quantil: top churn_rate% de risco + todos cancelados
    risco_churn_arr = _sig(5 * (risco_base - 0.5))
    churn_threshold = np.percentile(risco_churn_arr, (1 - churn_rate) * 100)
    target_arr_feat = ((risco_churn_arr >= churn_threshold) | (status_arr == "CANCELADO")).astype(int)

    feat_rows = []
    for i in range(n):
        cid = i + 1
        r = float(risco_base[i])
        ma = float(media_atraso.get(cid, 0.0))
        qtd = int(qtd_chamados_map.get(cid, 0))
        consumo = round(float(rng.uniform(50, 800)), 2)
        uptime  = round(float(np.clip(rng.normal(98.5, 1.5), 85, 100)), 2)
        recl    = int(rng.integers(0, 11))
        risco_churn = round(float(risco_churn_arr[i]), 4)
        risco_inad  = round(float(_sig(5 * (r - 0.45) + 0.5 * (ma / 30))), 4)

        feat_rows.append({
            "id_feature": i + 1,
            "id_cliente": cid,
            "media_atraso_pagamento": round(ma, 2),
            "qtd_chamados_90d": qtd,
            "consumo_medio": consumo,
            "uptime_medio": uptime,
            "reclamacoes": recl,
            "risco_churn": risco_churn,
            "risco_inadimplencia": risco_inad,
            "target_churn": int(target_arr_feat[i]),
        })
    df_feat = pd.DataFrame(feat_rows)
    df_feat.to_csv(os.path.join(out_dir, "features_clientes.csv"), index=False)

    # ── resumo ────────────────────────────────────────────────────────────────
    ativos    = (status_arr == "ATIVO").sum()
    suspensos = (status_arr == "SUSPENSO").sum()
    cancelados= (status_arr == "CANCELADO").sum()
    target_c  = df_feat["target_churn"].sum()
    fat_pend  = (df_fat["status"] == "PENDENTE").sum()
    print(f"  {nome_isp:<22}  clientes={n}  ativo={ativos}  susp={suspensos}  canc={cancelados}  "
          f"churn_target={target_c}  faturas_pend={fat_pend}  -> {out_dir}/")


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\nGerando CSVs adicionais para 4 ISPs...\n")
    for nome, profile in PROFILES.items():
        gerar_isp(nome, profile)
    print("\nConcluido.")
