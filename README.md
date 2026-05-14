# 📊 BusinessData

> Sistema de análise e visualização de dados de vendas, baseado em histórico temporal — **Projeto Integrador V · PUC-Campinas 2026**

---

## 👥 Equipe

| Nome | RA |
|------|----|
| Lucas Ferro do Prado | 24003629 |
| Gabriel Jesus Vilares | 24024988 |
| Andrez Ferreira Lucietto | 21007601 |
| Jorge Miguel Lisboa | 22006679 |

**Professor:** Felipe Cavaleiro · Sistemas de Informação

---

## 🧠 Sobre o Projeto

O **BusinessData** é um sistema com inteligência artificial para analisar o histórico de vendas de lojas virtuais (e-commerce). O usuário faz upload de um arquivo CSV com seus dados de vendas e o sistema automaticamente:

- 🔍 Limpa e padroniza os dados
- 📈 Treina um modelo de **Regressão** (RandomForestRegressor) para prever volumes de venda
- 🎯 Treina um modelo de **Classificação** (HistGradientBoostingClassifier) para identificar produtos em alta/baixa
- 💡 Gera **insights automáticos** com métricas interpretáveis (MAE, R², AUC-ROC, F1)
- 📊 Exibe tudo em um **dashboard interativo** e responsivo

---

## 🛠️ Stack Tecnológica

### Front-end & Back-end
| Tecnologia | Versão | Uso |
|------------|--------|-----|
| Next.js | 16 | Framework full-stack (UI + API Routes) |
| React | 19 | Componentes do dashboard |
| TypeScript | 5 | Tipagem estática |
| Tailwind CSS | 4 | Estilização mobile-first |
| Recharts | 3 | Gráficos interativos |
| Prisma ORM | — | Acesso ao banco de dados |
| SQLite (better-sqlite3) | — | Banco de dados local |
| PapaParse | 5 | Parsing de CSV no browser |

### Motor de IA (Python)
| Tecnologia | Versão | Uso |
|------------|--------|-----|
| Python | — | Linguagem do pipeline de IA |
| Pandas | ≥ 2.0 | Manipulação e limpeza dos dados |
| Scikit-Learn | ≥ 1.4 | Modelos de ML (RandomForest, HistGradientBoosting) |
| NumPy | ≥ 1.26 | Cálculos numéricos |
| Joblib | ≥ 1.3 | Serialização dos modelos |

---

## 🗂️ Estrutura do Projeto

```
pi-5-semestre/
├── src/                    # Código Next.js (páginas, componentes, API routes)
├── prisma/                 # Schema do banco de dados (Prisma)
├── public/                 # Assets estáticos
├── modelo_isp.py           # Motor de IA (regressão + classificação)
├── requirements.txt        # Dependências Python
├── package.json            # Dependências Node.js
├── dev.db                  # Banco SQLite local
└── isp_historico.db        # Banco de histórico de dados
```

---

## ⚙️ Como Rodar

### Pré-requisitos
- Node.js 20+
- Python 3.10+
- pip

### 1. Instale as dependências

```bash
# Dependências do Next.js
npm install

# Dependências do Python
pip install -r requirements.txt
```

### 2. Configure o banco de dados

```bash
npx prisma generate
npx prisma db push
```

### 3. Rode o servidor de desenvolvimento

```bash
npm run dev
```

Acesse [http://localhost:3000](http://localhost:3000) no navegador.

---

## 🤖 Usando o Modelo de IA

O script `modelo_isp.py` pode ser executado diretamente:

```bash
# Saída em texto (para desenvolvimento)
python modelo_isp.py --csv seu_arquivo.csv

# Saída em JSON (usada pela API do Next.js)
python modelo_isp.py --csv seu_arquivo.csv --json
```

O modelo detecta automaticamente colunas numéricas (regressão) e binárias (classificação) no CSV, sem precisar de configuração manual.

---

## 📋 Requisitos do CSV

- Mínimo de **40 linhas** para treinar os modelos
- Pelo menos uma coluna numérica ou binária (0/1)
- Colunas de ID são ignoradas automaticamente

---

## 🚀 Deploy

O projeto pode ser publicado na [Vercel](https://vercel.com) com um único comando:

```bash
vercel deploy
```

---

## 📄 Documentação

A documentação completa do projeto (visão geral, requisitos funcionais/não funcionais, cronograma, benchmark, arquitetura, personas) está disponível no repositório da equipe.
