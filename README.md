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
├── pnpm-lock.yaml          # Lockfile (use pnpm, não npm)
├── .env.example            # Modelo de variáveis de ambiente
├── prisma.config.ts        # URL do banco para o Prisma 7
├── dev.db                  # SQLite do Prisma (criado no db:push)
└── isp_historico.db        # SQLite do histórico de CSVs (criado ao usar a API)
```

---

## ⚙️ Como Rodar

### Pré-requisitos

| Ferramenta | Versão |
|------------|--------|
| [Node.js](https://nodejs.org/) | 20+ |
| [pnpm](https://pnpm.io/installation) | 10+ (`corepack enable` ou `npm i -g pnpm`) |
| [Python](https://www.python.org/) | 3.10+ |
| pip | incluso no Python |

> Use **pnpm** neste projeto (`pnpm-lock.yaml`). Evite `npm install` para não misturar lockfiles.

### 1. Clone e entre na pasta

```bash
git clone <url-do-repositorio>
cd pi-5-semestre
```

### 2. Variáveis de ambiente

```powershell
# Windows (PowerShell)
Copy-Item .env.example .env
```

```bash
# Linux / macOS
cp .env.example .env
```

Edite `.env` se precisar:

| Variável | Uso |
|----------|-----|
| `DATABASE_URL` | Prisma (`db push` / `generate`) → arquivo `dev.db` |
| `SQLITE_HISTORICO_PATH` | API de histórico → `isp_historico.db` |
| `PYTHON_PATH` | Comando Python (`py` no Windows, `python3` no Linux/macOS) |

### 3. Dependências Node (pnpm)

```bash
pnpm install
```

O `pnpm install` já roda `prisma generate` (script `postinstall`). Pacotes nativos `better-sqlite3` e `sharp` são compilados automaticamente via `onlyBuiltDependencies` no `package.json`.

> Se aparecer aviso de `prebuild-install@7.1.3` **deprecated**, é só informativo (subdependência do `better-sqlite3`), não impede a instalação.

### 4. Dependências Python

```bash
pip install -r requirements.txt
```

Aguarde o comando terminar **sem** pressionar Ctrl+C (mensagem `Operation cancelled by user` no final costuma ser interrupção acidental, não falha de instalação).

### 5. Banco de dados (Prisma)

```bash
pnpm db:setup
```

Equivale a `prisma generate` + `prisma db push`. Cria/atualiza `dev.db` conforme `prisma/schema.prisma`.

### 6. Servidor de desenvolvimento

```bash
pnpm dev
```

Acesse [http://localhost:3000](http://localhost:3000).

### Resumo (copiar e colar)

```bash
cp .env.example .env          # ou Copy-Item no PowerShell
pnpm install
pip install -r requirements.txt
pnpm db:setup
pnpm dev
```

### Problemas comuns

| Sintoma | Solução |
|---------|---------|
| `datasource.url property is required` | Crie `.env` a partir de `.env.example` |
| `Ignored build scripts: better-sqlite3` | Rode `pnpm install` de novo (já configurado no `package.json`) |
| Modelo de IA não roda na API | Ajuste `PYTHON_PATH` no `.env` (`py` vs `python3`) |
| `prebuild-install` deprecated | Pode ignorar; vem do `better-sqlite3` |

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
pnpm exec vercel deploy
```

---

## 📄 Documentação

A documentação completa do projeto (visão geral, requisitos funcionais/não funcionais, cronograma, benchmark, arquitetura, personas) está disponível no repositório da equipe.
