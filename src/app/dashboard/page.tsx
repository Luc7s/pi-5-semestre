"use client"

import { useState, useRef, useMemo, useEffect } from "react"
import Papa from "papaparse"
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Cell, LabelList, Legend,
} from "recharts"

type CsvRow = Record<string, string>
type Tab = "dashboard" | "criar" | "ia" | "historico"
type IaStatus = "idle" | "loading" | "done" | "erro"

interface CsvEntry {
  id: string
  name: string
  uploadedAt: Date
  rows: CsvRow[]
  rowCount: number
  rawText: string       // vazio se não coube no localStorage
  hasIaCols: boolean
  savedOffline: boolean // true = rawText foi persistido com sucesso
}

interface IaResultado {
  lineares: Record<string, { MAE: number; R2: number }>
  logisticos: Record<string, { AUC_ROC: number; precision: number; recall: number; f1: number }>
}

interface Insight {
  titulo: string
  texto: string
  qualidade: "alta" | "media" | "baixa"
  tipo: "previsao" | "risco"
}

// ── helpers para leigos ───────────────────────────────────────────────────────

// ── detecção automática de schema ─────────────────────────────────────────────

interface SchemaInfo {
  numeric:     string[]   // colunas com ≥80% de valores numéricos
  categorical: string[]   // texto com ≤50 valores únicos (e não-numérica, não-data)
  binary:      string[]   // exactamente 2 valores únicos (0/1, sim/não etc.)
  dates:       string[]   // colunas que parecem datas
  all:         string[]
}

function analyzeSchema(rows: CsvRow[]): SchemaInfo {
  if (!rows.length) return { numeric: [], categorical: [], binary: [], dates: [], all: [] }
  const cols = Object.keys(rows[0])
  const numeric: string[] = [], categorical: string[] = [], binary: string[] = [], dates: string[] = []

  for (const col of cols) {
    const vals = rows.map(r => r[col]).filter(v => v !== "" && v !== null && v !== undefined)
    if (!vals.length) continue
    const uniq = new Set(vals)

    const numCount = vals.filter(v => !isNaN(parseFloat(v)) && isFinite(Number(v))).length
    const numRatio = numCount / vals.length

    if (uniq.size === 2) { binary.push(col); continue }

    if (numRatio >= 0.80) { numeric.push(col); continue }

    const dateCount = vals.slice(0, 20).filter(v => {
      const d = Date.parse(v); return !isNaN(d) && v.length >= 8
    }).length
    if (dateCount / Math.min(20, vals.length) >= 0.70) { dates.push(col); continue }

    if (uniq.size <= 50) categorical.push(col)
  }

  return { numeric, categorical, binary, dates, all: cols }
}

// frequência de valores de uma coluna categórica → dados para gráfico de barras
function freqChart(rows: CsvRow[], col: string, top = 12) {
  const map: Record<string, number> = {}
  rows.forEach(r => { const v = r[col] || "(vazio)"; map[v] = (map[v] ?? 0) + 1 })
  return Object.entries(map)
    .sort((a, b) => b[1] - a[1])
    .slice(0, top)
    .map(([valor, total]) => ({ valor, total }))
}

// resumo numérico de cada coluna numérica
function numericSummary(rows: CsvRow[], col: string) {
  const vals = rows.map(r => parseFloat(r[col])).filter(v => !isNaN(v))
  if (!vals.length) return null
  const sum = vals.reduce((a, b) => a + b, 0)
  return {
    soma:  sum,
    media: sum / vals.length,
    min:   Math.min(...vals),
    max:   Math.max(...vals),
    count: vals.length,
  }
}

// para coluna binária: contagem de 0s e 1s (ou qualquer dois valores)
function binaryBreakdown(rows: CsvRow[], col: string) {
  const map: Record<string, number> = {}
  rows.forEach(r => { const v = r[col] ?? ""; map[v] = (map[v] ?? 0) + 1 })
  const entries = Object.entries(map)
  if (entries.length !== 2) return null
  const total = rows.length
  return entries.map(([label, count]) => ({
    label,
    count,
    pct: Math.round(count / total * 100),
  }))
}

// distribuição de uma coluna numérica em faixas
function numericHistogram(rows: CsvRow[], col: string, bins = 6) {
  const vals = rows.map(r => parseFloat(r[col])).filter(v => !isNaN(v))
  if (vals.length < 4) return []
  const min = Math.min(...vals), max = Math.max(...vals)
  if (min === max) return [{ faixa: String(min), total: vals.length }]
  const step = (max - min) / bins
  const counts = Array.from({ length: bins }, (_, i) => {
    const lo = min + i * step, hi = lo + step
    const fmt = (n: number) => n >= 1000 ? `${(n/1000).toFixed(0)}k` : n.toFixed(n < 10 ? 1 : 0)
    return {
      faixa: `${fmt(lo)}–${fmt(hi)}`,
      total: vals.filter(v => i === bins - 1 ? v >= lo && v <= hi : v >= lo && v < hi).length,
    }
  })
  return counts.filter(c => c.total > 0)
}

// sazonalidade por coluna de data × coluna numérica ou contagem
function sazonalidadeAuto(rows: CsvRow[], dateCol: string, valueCol?: string) {
  const MESES = ["Jan","Fev","Mar","Abr","Mai","Jun","Jul","Ago","Set","Out","Nov","Dez"]
  const map: Record<number, { total: number; soma: number }> = {}
  for (let i = 0; i < 12; i++) map[i] = { total: 0, soma: 0 }
  rows.forEach(r => {
    const raw = r[dateCol]; if (!raw) return
    const d = new Date(raw); if (isNaN(d.getTime())) return
    const m = d.getMonth()
    map[m].total++
    if (valueCol) map[m].soma += parseFloat(r[valueCol] || "0")
  })
  return Object.entries(map)
    .filter(([, d]) => d.total > 0)
    .map(([m, d]) => ({
      mes: MESES[parseInt(m)],
      total: d.total,
      media: valueCol ? Math.round(d.soma / d.total * 100) / 100 : d.total,
    }))
}

// ── funções legadas de análise ISP (condicionais às colunas existentes) ────────

function getResumoGeral(rows: CsvRow[]) {
  const n = rows.length || 1
  const nAtrasou   = rows.filter(r => r.atrasou   === "1").length
  const nCancelou  = rows.filter(r => r.cancelou  === "1").length
  const nBloqueado = rows.filter(r => r.bloqueado === "1").length
  const nEmRisco   = rows.filter(r =>
    r.atrasou === "1" || r.cancelou === "1" || r.bloqueado === "1"
  ).length
  const valorTotal       = rows.reduce((s, r) => s + parseFloat(r.valor_fatura || "0"), 0)
  const valorEmRisco     = rows
    .filter(r => r.atrasou === "1" || r.cancelou === "1" || r.bloqueado === "1")
    .reduce((s, r) => s + parseFloat(r.valor_fatura || "0"), 0)
  const valorNaoRecebido = rows
    .filter(r => r.atrasou === "1")
    .reduce((s, r) => s + Math.max(0, parseFloat(r.valor_fatura || "0") - parseFloat(r.valor_pago || "0")), 0)
  return {
    n, nAtrasou, nCancelou, nBloqueado, nEmRisco,
    taxaRisco: nEmRisco / n, taxaAtraso: nAtrasou / n,
    valorTotal, valorEmRisco, valorNaoRecebido, ticketMedio: valorTotal / n,
  }
}

function getRiscosPorProduto(rows: CsvRow[]) {
  const map: Record<string, { total: number; risco: number }> = {}
  rows.forEach(r => {
    const k = `Produto ${r.produto_id || "?"}`
    if (!map[k]) map[k] = { total: 0, risco: 0 }
    map[k].total++
    if (r.atrasou === "1" || r.cancelou === "1" || r.bloqueado === "1") map[k].risco++
  })
  return Object.entries(map)
    .filter(([, d]) => d.total >= 5)
    .map(([produto, d]) => ({ produto, taxa: Math.round(d.risco / d.total * 100), total: d.total }))
    .sort((a, b) => b.taxa - a.taxa)
    .slice(0, 8)
}

function getSazonalidade(rows: CsvRow[]) {
  const MESES = ["Jan","Fev","Mar","Abr","Mai","Jun","Jul","Ago","Set","Out","Nov","Dez"]
  const map: Record<number, { total: number; atrasou: number }> = {}
  for (let i = 0; i < 12; i++) map[i] = { total: 0, atrasou: 0 }
  rows.forEach(r => {
    if (!r.data_emissao) return
    const m = new Date(r.data_emissao).getMonth()
    if (m >= 0 && m < 12) { map[m].total++; if (r.atrasou === "1") map[m].atrasou++ }
  })
  return Object.entries(map)
    .filter(([, d]) => d.total > 0)
    .map(([m, d]) => ({ mes: MESES[parseInt(m)], taxa: Math.round(d.atrasou / d.total * 100) }))
}

// ── componentes visuais para leigos ───────────────────────────────────────────

function SectionHeader({ titulo, descricao }: { titulo: string; descricao?: string }) {
  return (
    <div className="mb-4">
      <h2 className="text-base font-bold text-gray-900">{titulo}</h2>
      {descricao && <p className="text-sm text-gray-500 mt-0.5">{descricao}</p>}
    </div>
  )
}

function PainelCarteira({ resumo }: { resumo: ReturnType<typeof getResumoGeral> }) {
  const gravidade = resumo.taxaRisco >= 0.3 ? "red" : resumo.taxaRisco >= 0.15 ? "amber" : "green"
  const msg = gravidade === "red"
    ? "Atenção: sua carteira tem alto índice de inadimplência."
    : gravidade === "amber"
    ? "Sua carteira tem risco moderado — vale monitorar de perto."
    : "Sua carteira está saudável. Mantenha o monitoramento."
  const bar = {
    red:   "from-red-500 to-red-600",
    amber: "from-amber-500 to-amber-600",
    green: "from-emerald-500 to-emerald-600",
  }[gravidade]
  return (
    <div className={`bg-gradient-to-r ${bar} rounded-2xl p-6 text-white`}>
      <p className="text-white/70 text-xs font-medium uppercase tracking-widest mb-1">Resumo da carteira analisada</p>
      <p className="text-lg font-bold mb-1">{msg}</p>
      <p className="text-white/80 text-sm mb-5">
        {resumo.n.toLocaleString("pt-BR")} clientes analisados
      </p>
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
        {[
          { label: "Clientes com algum risco",  value: resumo.nEmRisco.toLocaleString("pt-BR"),  sub: `${(resumo.taxaRisco * 100).toFixed(0)}% do total` },
          { label: "Faturas em risco de atraso", value: brl(resumo.valorEmRisco),                sub: "valor total exposto" },
          { label: "Valor não recebido",         value: brl(resumo.valorNaoRecebido),            sub: "diferença fatura × pago" },
          { label: "Ticket médio por cliente",   value: brl(resumo.ticketMedio),                 sub: "valor médio de fatura" },
        ].map(c => (
          <div key={c.label} className="bg-white/15 rounded-xl px-4 py-3">
            <p className="text-white/70 text-[11px] font-medium">{c.label}</p>
            <p className="text-xl font-bold mt-0.5 truncate">{c.value}</p>
            <p className="text-white/60 text-[11px] mt-0.5">{c.sub}</p>
          </div>
        ))}
      </div>
    </div>
  )
}

function EmCada10({ recall, titulo, descricao, corAtiva, corVazia }: {
  recall: number; titulo: string; descricao: string; corAtiva: string; corVazia: string
}) {
  const n = Math.min(10, Math.max(0, Math.round(recall * 10)))
  return (
    <div className="bg-white rounded-xl border border-gray-200 p-5 space-y-4">
      <div>
        <h3 className="text-sm font-semibold text-gray-800">{titulo}</h3>
        <p className="text-xs text-gray-400 mt-0.5">{descricao}</p>
      </div>
      <div className="flex gap-2 flex-wrap">
        {Array.from({ length: 10 }).map((_, i) => (
          <div key={i}
            className="w-7 h-7 rounded-full flex items-center justify-center text-[11px] font-bold border-2"
            style={{ backgroundColor: i < n ? corAtiva : corVazia, borderColor: i < n ? corAtiva : "#e5e7eb", color: i < n ? "#fff" : "#9ca3af" }}>
            {i + 1}
          </div>
        ))}
      </div>
      <div>
        <p className="text-2xl font-bold text-gray-900">
          {n} <span className="text-sm font-normal text-gray-400">em cada 10 casos detectados</span>
        </p>
        <p className="text-xs text-gray-400 mt-1">
          {n >= 8 ? "Detecção excelente — agir com segurança."
            : n >= 6 ? "Detecção boa — a maioria dos casos será antecipada."
            : "Detecção moderada — combine com monitoramento manual."}
        </p>
      </div>
    </div>
  )
}

function CardAlerta({ label, valor, sub, cor }: { label: string; valor: string; sub: string; cor: "red" | "amber" | "blue" }) {
  const cores = {
    red:   { bg: "bg-red-50",   border: "border-red-200",   text: "text-red-700",   num: "text-red-600"   },
    amber: { bg: "bg-amber-50", border: "border-amber-200", text: "text-amber-700", num: "text-amber-600" },
    blue:  { bg: "bg-blue-50",  border: "border-blue-200",  text: "text-blue-700",  num: "text-blue-600"  },
  }[cor]
  return (
    <div className={`rounded-xl border p-5 ${cores.bg} ${cores.border}`}>
      <p className={`text-xs font-semibold uppercase tracking-widest ${cores.text} mb-2`}>{label}</p>
      <p className={`text-2xl font-bold ${cores.num}`}>{valor}</p>
      <p className={`text-xs mt-1 ${cores.text} opacity-80`}>{sub}</p>
    </div>
  )
}

function InsightCard({ insight }: { insight: Insight }) {
  const styles = {
    alta:  { wrap: "bg-green-50 border-green-200", dot: "bg-green-500", label: "text-green-700", tag: "Alta precisão" },
    media: { wrap: "bg-amber-50 border-amber-200", dot: "bg-amber-400", label: "text-amber-700", tag: "Precisão moderada" },
    baixa: { wrap: "bg-red-50 border-red-200",     dot: "bg-red-400",   label: "text-red-700",   tag: "Precisão baixa" },
  }
  const s = styles[insight.qualidade]
  return (
    <div className="bg-white rounded-xl border border-gray-200 p-5 space-y-3">
      <div className="flex items-start justify-between gap-3">
        <h3 className="text-sm font-semibold text-gray-800">{insight.titulo}</h3>
        <span className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-medium border shrink-0 ${s.wrap} ${s.label}`}>
          <span className={`w-1.5 h-1.5 rounded-full ${s.dot}`} />
          {s.tag}
        </span>
      </div>
      <p className="text-sm text-gray-600 leading-relaxed">{insight.texto}</p>
    </div>
  )
}

function gerarInsights(resultado: IaResultado, rows: CsvRow[]): Insight[] {
  const insights: Insight[] = []
  const { lineares, logisticos } = resultado
  const n = rows.length || 1

  const nivel = (score: number, t: [number, number]): "alta" | "media" | "baixa" =>
    score >= t[0] ? "alta" : score >= t[1] ? "media" : "baixa"

  const nAtrasou  = rows.filter(r => r.atrasou  === "1").length
  const nCancelou = rows.filter(r => r.cancelou === "1").length

  const lf = lineares.valor_fatura
  if (lf) {
    insights.push({
      tipo: "previsao", qualidade: nivel(lf.R2, [0.7, 0.4]),
      titulo: "Quanto cada cliente será faturado",
      texto: `O sistema estima o valor que será cobrado de cada cliente antes mesmo do faturamento acontecer, com uma margem de erro média de apenas ${brl(lf.MAE)}. Isso ajuda a projetar o faturamento do mês com antecedência.`,
    })
  }

  const lp = lineares.valor_pago
  if (lp) {
    insights.push({
      tipo: "previsao", qualidade: nivel(lp.R2, [0.7, 0.4]),
      titulo: "Quanto cada cliente vai de fato pagar",
      texto: `Com base no histórico, o sistema prevê o valor real que cada cliente irá quitar — diferente do que foi faturado. A variação média é de ${brl(lp.MAE)}, o que permite estimar o caixa com mais precisão.`,
    })
  }

  const la = lineares.atraso_dias
  if (la) {
    insights.push({
      tipo: "previsao", qualidade: nivel(la.R2, [0.7, 0.4]),
      titulo: "Quantos dias o pagamento vai atrasar",
      texto: `Para clientes com tendência a atrasar, o sistema consegue estimar quantos dias o pagamento ficará em aberto, com margem de ${la.MAE.toFixed(1)} dia(s). Use isso para priorizar a régua de cobrança.`,
    })
  }

  const ra = logisticos.atrasou
  if (ra) {
    const emRisco = Math.round(nAtrasou * (1 - ra.recall))
    insights.push({
      tipo: "risco", qualidade: nivel(ra.AUC_ROC, [0.8, 0.6]),
      titulo: "Quem vai atrasar o pagamento",
      texto: `O sistema identifica antecipadamente ${Math.round(ra.recall * 100)}% dos clientes que irão atrasar — ou seja, de cada 10 casos de atraso, ${Math.round(ra.recall * 10)} são detectados antes de acontecer. Nos dados analisados, havia ${nAtrasou.toLocaleString("pt-BR")} clientes nessa situação.`,
    })
  }

  const rc = logisticos.cancelou
  if (rc) {
    insights.push({
      tipo: "risco", qualidade: nivel(rc.AUC_ROC, [0.8, 0.6]),
      titulo: "Quem está prestes a cancelar o contrato",
      texto: `${Math.round(rc.recall * 100)}% dos clientes com risco de cancelamento são identificados com antecedência. Isso dá tempo para a equipe comercial agir — seja com uma oferta, desconto ou ligação — antes de perder o cliente. Nos dados: ${nCancelou.toLocaleString("pt-BR")} cancelamentos registrados.`,
    })
  }

  const rb = logisticos.bloqueado
  if (rb) {
    const nBloq = rows.filter(r => r.bloqueado === "1").length
    insights.push({
      tipo: "risco", qualidade: nivel(rb.AUC_ROC, [0.8, 0.6]),
      titulo: "Quem corre risco de bloqueio por inadimplência",
      texto: `O sistema detecta ${Math.round(rb.recall * 100)}% dos clientes que serão bloqueados antes do bloqueio acontecer. Com isso, é possível entrar em contato para negociar a dívida e evitar o bloqueio — que prejudica tanto o cliente quanto a empresa. Nos dados: ${nBloq.toLocaleString("pt-BR")} bloqueios.`,
    })
  }

  return insights
}

const PALETTE = [
  "#4f46e5", "#f59e0b", "#10b981", "#ef4444", "#06b6d4",
  "#f97316", "#8b5cf6", "#84cc16", "#ec4899", "#14b8a6",
]

const REQUIRED_IA_COLS = ["valor_pago", "atraso_dias", "atrasou", "cancelou", "bloqueado"]

const brl = (v: number) =>
  new Intl.NumberFormat("pt-BR", { style: "currency", currency: "BRL" }).format(v)

const pct = (v: number) => `${(v * 100).toFixed(1)}%`


// ── análises ISP ──────────────────────────────────────────────────────────────

function calcKPIs(rows: CsvRow[]) {
  const n = rows.length
  if (!n) return null
  const valorFaturado  = rows.reduce((s, r) => s + parseFloat(r.valor_fatura  || "0"), 0)
  const valorPago      = rows.reduce((s, r) => s + parseFloat(r.valor_pago    || "0"), 0)
  const nAtrasou   = rows.filter(r => r.atrasou   === "1").length
  const nCancelou  = rows.filter(r => r.cancelou  === "1").length
  const nBloqueado = rows.filter(r => r.bloqueado === "1").length
  return { n, valorFaturado, valorPago, nAtrasou, nCancelou, nBloqueado }
}

function getFaturamentoPorEstado(rows: CsvRow[]) {
  const map: Record<string, number> = {}
  rows.forEach(r => {
    if (r.estado) map[r.estado] = (map[r.estado] ?? 0) + parseFloat(r.valor_fatura || "0")
  })
  return Object.entries(map)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 10)
    .map(([estado, valor]) => ({ estado, valor: Math.round(valor * 100) / 100 }))
}

function getDistribuicaoAtraso(rows: CsvRow[]) {
  const buckets: Record<string, number> = {
    "Sem atraso": 0, "1–7 dias": 0, "8–30 dias": 0, "31+ dias": 0,
  }
  rows.forEach(r => {
    const d = parseInt(r.atraso_dias || "0", 10)
    if      (d === 0) buckets["Sem atraso"]++
    else if (d <= 7)  buckets["1–7 dias"]++
    else if (d <= 30) buckets["8–30 dias"]++
    else              buckets["31+ dias"]++
  })
  return Object.entries(buckets).map(([faixa, total]) => ({ faixa, total }))
}

function getStatusClientes(rows: CsvRow[]) {
  const nAtrasou   = rows.filter(r => r.atrasou   === "1").length
  const nCancelou  = rows.filter(r => r.cancelou  === "1").length
  const nBloqueado = rows.filter(r => r.bloqueado === "1").length
  const nOk = rows.length - Math.max(nAtrasou, nCancelou, nBloqueado)
  return [
    { status: "Adimplente", total: Math.max(0, nOk) },
    { status: "Atrasou",    total: nAtrasou   },
    { status: "Cancelou",   total: nCancelou  },
    { status: "Bloqueado",  total: nBloqueado },
  ]
}

function getTopEmpresas(rows: CsvRow[]) {
  const map: Record<string, number> = {}
  rows.forEach(r => {
    const k = r.razao_social || `Empresa ${r.empresa_id}`
    map[k] = (map[k] ?? 0) + parseFloat(r.valor_fatura || "0")
  })
  return Object.entries(map)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 8)
    .map(([empresa, valor]) => ({ empresa: empresa.slice(0, 18), valor: Math.round(valor * 100) / 100 }))
}

function getPrevalenciaRiscos(rows: CsvRow[]) {
  const n = rows.length || 1
  return [
    { risco: "Atrasaram",  pct: Math.round(rows.filter(r => r.atrasou   === "1").length / n * 100) },
    { risco: "Cancelaram", pct: Math.round(rows.filter(r => r.cancelou  === "1").length / n * 100) },
    { risco: "Bloqueados", pct: Math.round(rows.filter(r => r.bloqueado === "1").length / n * 100) },
  ]
}

function getDeteccaoRiscos(resultado: IaResultado) {
  return [
    { risco: "Atraso",       detecta: Math.round((resultado.logisticos.atrasou?.recall   ?? 0) * 100) },
    { risco: "Cancelamento", detecta: Math.round((resultado.logisticos.cancelou?.recall  ?? 0) * 100) },
    { risco: "Bloqueio",     detecta: Math.round((resultado.logisticos.bloqueado?.recall ?? 0) * 100) },
  ]
}

function getComparativoValores(rows: CsvRow[]) {
  const n = rows.length || 1
  const faturado = rows.reduce((s, r) => s + parseFloat(r.valor_fatura || "0"), 0) / n
  const pago     = rows.reduce((s, r) => s + parseFloat(r.valor_pago   || "0"), 0) / n
  return [
    { categoria: "Média faturada", valor: Math.round(faturado * 100) / 100 },
    { categoria: "Média paga",     valor: Math.round(pago     * 100) / 100 },
  ]
}

function getColumnCounts(rows: CsvRow[]) {
  if (!rows.length) return []
  return Object.keys(rows[0]).map(col => ({
    col,
    count: rows.filter(r => r[col] !== undefined && r[col] !== "").length,
  }))
}

// ── novas funções de análise ───────────────────────────────────────────────────

function groupBy<T>(rows: CsvRow[], key: string, val: (r: CsvRow) => T, agg: (acc: T, cur: T) => T, init: () => T) {
  const map: Record<string, T> = {}
  rows.forEach(r => {
    const k = r[key] || "(vazio)"
    map[k] = k in map ? agg(map[k], val(r)) : init()
  })
  return map
}

function getTecnologiaBreakdown(rows: CsvRow[]) {
  if (!rows.some(r => r.tecnologia)) return []
  const map: Record<string, { total: number; risco: number; fatura: number }> = {}
  rows.forEach(r => {
    const k = r.tecnologia || "N/A"
    if (!map[k]) map[k] = { total: 0, risco: 0, fatura: 0 }
    map[k].total++
    if (r.atrasou === "1" || r.cancelou === "1" || r.bloqueado === "1") map[k].risco++
    map[k].fatura += parseFloat(r.valor_fatura || "0")
  })
  return Object.entries(map).map(([tecnologia, d]) => ({
    tecnologia,
    total: d.total,
    taxaRisco: Math.round(d.risco / d.total * 100),
    ticketMedio: Math.round(d.fatura / d.total * 100) / 100,
  })).sort((a, b) => b.total - a.total)
}

function getSegmentoBreakdown(rows: CsvRow[]) {
  if (!rows.some(r => r.segmento)) return []
  const map: Record<string, { total: number; risco: number; fatura: number }> = {}
  rows.forEach(r => {
    const k = r.segmento || "N/A"
    if (!map[k]) map[k] = { total: 0, risco: 0, fatura: 0 }
    map[k].total++
    if (r.atrasou === "1" || r.cancelou === "1" || r.bloqueado === "1") map[k].risco++
    map[k].fatura += parseFloat(r.valor_fatura || "0")
  })
  return Object.entries(map).map(([segmento, d]) => ({
    segmento: segmento.charAt(0).toUpperCase() + segmento.slice(1),
    total: d.total,
    taxaRisco: Math.round(d.risco / d.total * 100),
    ticketMedio: Math.round(d.fatura / d.total * 100) / 100,
  })).sort((a, b) => b.total - a.total)
}

function getFormaPagamentoRisco(rows: CsvRow[]) {
  if (!rows.some(r => r.forma_pagamento)) return []
  const map: Record<string, { total: number; atrasou: number }> = {}
  rows.forEach(r => {
    const k = (r.forma_pagamento || "N/A").replace("_", " ").replace(/\b\w/g, c => c.toUpperCase())
    if (!map[k]) map[k] = { total: 0, atrasou: 0 }
    map[k].total++
    if (r.atrasou === "1") map[k].atrasou++
  })
  return Object.entries(map)
    .map(([forma, d]) => ({ forma, total: d.total, taxaAtraso: Math.round(d.atrasou / d.total * 100) }))
    .sort((a, b) => b.taxaAtraso - a.taxaAtraso)
}

function getNPSDistribuicao(rows: CsvRow[]) {
  if (!rows.some(r => r.nps_score)) return []
  const cats = { "Detratores (0-6)": 0, "Neutros (7-8)": 0, "Promotores (9-10)": 0 }
  rows.forEach(r => {
    const v = parseInt(r.nps_score || "0", 10)
    if (v <= 6) cats["Detratores (0-6)"]++
    else if (v <= 8) cats["Neutros (7-8)"]++
    else cats["Promotores (9-10)"]++
  })
  return Object.entries(cats).map(([categoria, total]) => ({ categoria, total }))
}

function getCanalVendaRisco(rows: CsvRow[]) {
  if (!rows.some(r => r.canal_venda)) return []
  const map: Record<string, { total: number; risco: number }> = {}
  rows.forEach(r => {
    const k = (r.canal_venda || "N/A").charAt(0).toUpperCase() + (r.canal_venda || "N/A").slice(1)
    if (!map[k]) map[k] = { total: 0, risco: 0 }
    map[k].total++
    if (r.atrasou === "1" || r.cancelou === "1") map[k].risco++
  })
  return Object.entries(map)
    .map(([canal, d]) => ({ canal, total: d.total, taxaRisco: Math.round(d.risco / d.total * 100) }))
    .sort((a, b) => b.total - a.total)
}

function getRedeQualidade(rows: CsvRow[]) {
  if (!rows.some(r => r.tecnologia)) return []
  const map: Record<string, { lat: number[]; sinal: number[]; pkt: number[] }> = {}
  rows.forEach(r => {
    const k = r.tecnologia || "N/A"
    if (!map[k]) map[k] = { lat: [], sinal: [], pkt: [] }
    if (r.latencia_ms)          map[k].lat.push(parseFloat(r.latencia_ms))
    if (r.sinal_potencia_dbm)   map[k].sinal.push(parseFloat(r.sinal_potencia_dbm))
    if (r.pacotes_perdidos_pct) map[k].pkt.push(parseFloat(r.pacotes_perdidos_pct))
  })
  const avg = (arr: number[]) => arr.length ? Math.round(arr.reduce((a, b) => a + b, 0) / arr.length * 10) / 10 : 0
  return Object.entries(map).map(([tecnologia, d]) => ({
    tecnologia,
    latenciaMedia: avg(d.lat),
    sinalMedio: avg(d.sinal),
    pacotesPerdidos: avg(d.pkt),
  }))
}

function getEquipamentoIdade(rows: CsvRow[]) {
  if (!rows.some(r => r.ano_instalacao)) return []
  const map: Record<string, { total: number; risco: number }> = {}
  rows.forEach(r => {
    const ano = parseInt(r.ano_instalacao || "0", 10)
    if (!ano) return
    const idade = 2025 - ano
    const faixa = idade <= 1 ? "0–1 ano" : idade <= 3 ? "2–3 anos" : idade <= 5 ? "4–5 anos" : "6+ anos"
    if (!map[faixa]) map[faixa] = { total: 0, risco: 0 }
    map[faixa].total++
    if (r.atrasou === "1" || r.cancelou === "1" || r.bloqueado === "1") map[faixa].risco++
  })
  const order = ["0–1 ano", "2–3 anos", "4–5 anos", "6+ anos"]
  return order.filter(f => map[f]).map(faixa => ({
    faixa,
    total: map[faixa].total,
    taxaRisco: Math.round(map[faixa].risco / map[faixa].total * 100),
  }))
}

function getScoreCreditoFaixas(rows: CsvRow[]) {
  if (!rows.some(r => r.score_credito)) return []
  const map: Record<string, { total: number; atrasou: number }> = {
    "300–499": { total: 0, atrasou: 0 },
    "500–599": { total: 0, atrasou: 0 },
    "600–699": { total: 0, atrasou: 0 },
    "700–799": { total: 0, atrasou: 0 },
    "800+":    { total: 0, atrasou: 0 },
  }
  rows.forEach(r => {
    const s = parseInt(r.score_credito || "0", 10)
    const faixa = s < 500 ? "300–499" : s < 600 ? "500–599" : s < 700 ? "600–699" : s < 800 ? "700–799" : "800+"
    if (map[faixa]) {
      map[faixa].total++
      if (r.atrasou === "1") map[faixa].atrasou++
    }
  })
  return Object.entries(map)
    .filter(([, d]) => d.total > 0)
    .map(([faixa, d]) => ({ faixa, total: d.total, taxaAtraso: Math.round(d.atrasou / d.total * 100) }))
}

function getSuporteResumo(rows: CsvRow[]) {
  if (!rows.some(r => r.nps_score)) return null
  const n = rows.length || 1
  const nps = rows.map(r => parseFloat(r.nps_score || "0"))
  const tickets = rows.map(r => parseFloat(r.tickets_mes || "0"))
  const npsMedia = nps.reduce((a, b) => a + b, 0) / n
  const ticketsMedia = tickets.reduce((a, b) => a + b, 0) / n
  const nPromotor  = rows.filter(r => parseFloat(r.nps_score || "0") >= 9).length
  const nDetrator  = rows.filter(r => parseFloat(r.nps_score || "0") <= 6).length
  const npsScore   = Math.round((nPromotor - nDetrator) / n * 100)
  return { npsMedia: Math.round(npsMedia * 10) / 10, ticketsMedia: Math.round(ticketsMedia * 10) / 10, npsScore }
}

// ── gráfico customizado (genérico) ────────────────────────────────────────────

type Metric = "count" | "total_fatura" | "total_pago"
type ChartStyle = "grouped" | "stacked"

function getMetricValue(r: CsvRow, metric: Metric): number {
  if (metric === "total_fatura") return parseFloat(r.valor_fatura || "0")
  if (metric === "total_pago")   return parseFloat(r.valor_pago   || "0")
  return 1
}

function buildCustomData(rows: CsvRow[], xField: string, groupField: string, metric: Metric) {
  if (!groupField) {
    const map: Record<string, number> = {}
    rows.forEach(r => {
      const key = r[xField] || "(vazio)"
      map[key] = (map[key] ?? 0) + getMetricValue(r, metric)
    })
    const keys = Object.keys(map).sort((a, b) => map[b] - map[a])
    return {
      data: keys.map(k => ({ __x: k, valor: Math.round(map[k] * 100) / 100 })),
      groups: null as string[] | null,
    }
  }

  const groupTotals: Record<string, number> = {}
  rows.forEach(r => {
    const g = r[groupField] || "(vazio)"
    groupTotals[g] = (groupTotals[g] ?? 0) + getMetricValue(r, metric)
  })
  const topGroups = Object.entries(groupTotals)
    .sort((a, b) => b[1] - a[1]).slice(0, 10).map(([g]) => g)

  const pivot: Record<string, Record<string, number>> = {}
  rows.forEach(r => {
    const xKey = r[xField] || "(vazio)"
    const gKey = r[groupField] || "(vazio)"
    if (!topGroups.includes(gKey)) return
    if (!pivot[xKey]) pivot[xKey] = {}
    pivot[xKey][gKey] = (pivot[xKey][gKey] ?? 0) + getMetricValue(r, metric)
  })

  const xKeys = Object.keys(pivot).sort()
  const data = xKeys.map(xKey => {
    const row: Record<string, number | string> = { __x: xKey }
    topGroups.forEach(g => { row[g] = Math.round((pivot[xKey]?.[g] ?? 0) * 100) / 100 })
    return row
  })
  return { data, groups: topGroups }
}

function metricLabel(metric: Metric) {
  if (metric === "total_fatura") return "Valor Faturado"
  if (metric === "total_pago")   return "Valor Pago"
  return "Contagem"
}

function metricFmt(metric: Metric) {
  return (v: number) => metric !== "count" ? brl(v) : v.toLocaleString("pt-BR")
}

function CustomChartBuilder({ rows }: { rows: CsvRow[] }) {
  const columns = useMemo(() => (rows.length > 0 ? Object.keys(rows[0]) : []), [rows])
  const [cfg, setCfg] = useState({ xField: columns[0] ?? "", groupField: "", metric: "count" as Metric, style: "grouped" as ChartStyle })
  const [built, setBuilt] = useState<typeof cfg | null>(null)

  const result = useMemo(() => {
    if (!built?.xField) return null
    return buildCustomData(rows, built.xField, built.groupField, built.metric)
  }, [rows, built])

  const fmt = built ? metricFmt(built.metric) : (v: number) => v

  return (
    <div className="space-y-6">
      <div className="bg-white rounded-xl border border-gray-200 p-6 space-y-5">
        <h2 className="text-sm font-semibold text-gray-800">Configure seu gráfico</h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {[
            { label: "Eixo X", key: "xField" as const, opts: columns, hint: "Eixo horizontal" },
          ].map(({ label, key, opts, hint }) => (
            <div key={key} className="flex flex-col gap-1.5">
              <label className="text-xs font-medium text-gray-500 uppercase tracking-widest">{label}</label>
              <select value={cfg[key]} onChange={e => setCfg(p => ({ ...p, [key]: e.target.value }))}
                className="text-sm border border-gray-300 rounded-lg px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-indigo-400">
                {opts.map(c => <option key={c} value={c}>{c}</option>)}
              </select>
              <p className="text-[11px] text-gray-400">{hint}</p>
            </div>
          ))}
          <div className="flex flex-col gap-1.5">
            <label className="text-xs font-medium text-gray-500 uppercase tracking-widest">Agrupar por</label>
            <select value={cfg.groupField} onChange={e => setCfg(p => ({ ...p, groupField: e.target.value }))}
              className="text-sm border border-gray-300 rounded-lg px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-indigo-400">
              <option value="">(sem agrupamento)</option>
              {columns.filter(c => c !== cfg.xField).map(c => <option key={c} value={c}>{c}</option>)}
            </select>
            <p className="text-[11px] text-gray-400">Separa as barras por categoria</p>
          </div>
          <div className="flex flex-col gap-1.5">
            <label className="text-xs font-medium text-gray-500 uppercase tracking-widest">Métrica</label>
            <select value={cfg.metric} onChange={e => setCfg(p => ({ ...p, metric: e.target.value as Metric }))}
              className="text-sm border border-gray-300 rounded-lg px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-indigo-400">
              <option value="count">Contagem</option>
              <option value="total_fatura">Soma valor faturado</option>
              <option value="total_pago">Soma valor pago</option>
            </select>
            <p className="text-[11px] text-gray-400">O que medir em cada barra</p>
          </div>
          <div className="flex flex-col gap-1.5">
            <label className={`text-xs font-medium uppercase tracking-widest ${cfg.groupField ? "text-gray-500" : "text-gray-300"}`}>Estilo</label>
            <select value={cfg.style} onChange={e => setCfg(p => ({ ...p, style: e.target.value as ChartStyle }))}
              disabled={!cfg.groupField}
              className="text-sm border border-gray-300 rounded-lg px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-indigo-400 disabled:opacity-40">
              <option value="grouped">Agrupadas</option>
              <option value="stacked">Empilhadas</option>
            </select>
          </div>
        </div>
        <button onClick={() => setBuilt({ ...cfg })} disabled={!cfg.xField}
          className="bg-indigo-600 hover:bg-indigo-700 disabled:opacity-40 text-white text-sm font-medium px-5 py-2.5 rounded-lg transition-colors cursor-pointer">
          Gerar gráfico
        </button>
      </div>

      {result && built && (
        <div className="bg-white rounded-xl border border-gray-200 p-6">
          <h3 className="text-sm font-semibold text-gray-800 mb-5 capitalize">
            {built.groupField ? `${built.groupField} por ${built.xField}` : built.xField} ({metricLabel(built.metric)})
          </h3>
          {result.data.length === 0
            ? <p className="text-sm text-gray-400 text-center py-12">Nenhum dado encontrado.</p>
            : result.groups
              ? <ResponsiveContainer width="100%" height={360}>
                  <BarChart data={result.data} margin={{ top: 16, right: 16, left: 4, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
                    <XAxis dataKey="__x" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                    <YAxis tick={{ fontSize: 11 }} axisLine={false} tickLine={false}
                      tickFormatter={built.metric !== "count" ? v => `R$${(v/1000).toFixed(0)}k` : undefined} />
                    <Tooltip formatter={(v, name) => [fmt(v as number), name as string]}
                      contentStyle={{ borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }} />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    {result.groups.map((g, i) => (
                      <Bar key={g} dataKey={g} fill={PALETTE[i % PALETTE.length]}
                        stackId={built.style === "stacked" ? "s" : undefined}
                        radius={built.style === "stacked" ? undefined : [3, 3, 0, 0]} />
                    ))}
                  </BarChart>
                </ResponsiveContainer>
              : <ResponsiveContainer width="100%" height={320}>
                  <BarChart data={result.data} margin={{ top: 20, right: 8, left: 4, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
                    <XAxis dataKey="__x" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                    <YAxis tick={{ fontSize: 11 }} axisLine={false} tickLine={false}
                      tickFormatter={built.metric !== "count" ? v => `R$${(v/1000).toFixed(0)}k` : undefined} />
                    <Tooltip formatter={v => [fmt(v as number), metricLabel(built.metric)]}
                      contentStyle={{ borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }} />
                    <Bar dataKey="valor" radius={[5, 5, 0, 0]}>
                      <LabelList dataKey="valor" position="top" formatter={v => fmt(v as number)}
                        style={{ fontSize: 10, fill: "#6b7280", fontWeight: 600 }} />
                      {result.data.map((_, i) => <Cell key={i} fill={PALETTE[i % PALETTE.length]} />)}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
          }
        </div>
      )}

      {!built && (
        <p className="text-center text-sm text-gray-400 py-8">
          Configure os campos acima e clique em <strong className="text-gray-500">Gerar gráfico</strong>
        </p>
      )}
    </div>
  )
}


// ── sub-componentes ───────────────────────────────────────────────────────────

function KpiCard({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="bg-white rounded-xl border border-gray-200 px-6 py-5">
      <p className="text-xs font-medium text-gray-400 uppercase tracking-widest">{label}</p>
      <p className="text-2xl font-bold text-gray-900 mt-1">{value}</p>
      {sub && <p className="text-xs text-gray-400 mt-0.5">{sub}</p>}
    </div>
  )
}

function ColumnCard({ col, count }: { col: string; count: number }) {
  return (
    <div className="bg-white rounded-lg border border-gray-200 px-3 py-2 min-w-0">
      <span className="text-sm font-medium text-gray-700 truncate">{col}</span>
    </div>
  )
}

function UploadIcon({ className = "w-5 h-5" }: { className?: string }) {
  return (
    <svg className={className} fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
      <path strokeLinecap="round" strokeLinejoin="round" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12" />
    </svg>
  )
}


// ── aba previsões IA ──────────────────────────────────────────────────────────

function AbaIA({ status, resultado, erroMsg, rows }: { status: IaStatus; resultado: IaResultado | null; erroMsg: string; rows: CsvRow[] }) {
  if (status === "idle") {
    return (
      <div className="text-center py-20 text-sm text-gray-400">
        Importe um CSV para gerar as previsões de IA.
      </div>
    )
  }

  if (status === "loading") {
    return (
      <div className="flex flex-col items-center justify-center py-24 gap-4 text-gray-500">
        <svg className="animate-spin w-8 h-8 text-indigo-500" fill="none" viewBox="0 0 24 24">
          <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
          <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z" />
        </svg>
        <p className="text-sm font-medium">Analisando os dados do CSV…</p>
        <p className="text-xs text-gray-400">Isso pode levar alguns segundos</p>
      </div>
    )
  }

  if (status === "erro") {
    return (
      <div className="bg-red-50 border border-red-200 rounded-xl p-5 text-sm text-red-700 space-y-1">
        <p className="font-semibold">Não foi possível processar o CSV</p>
        <p className="text-red-600">{erroMsg}</p>
        <p className="text-red-500 text-xs">Verifique se o arquivo possui as colunas obrigatórias: valor_pago, atraso_dias, atrasou, cancelou, bloqueado.</p>
      </div>
    )
  }

  if (status === "done" && resultado) {
    const todos      = gerarInsights(resultado, rows)
    const previsoes  = todos.filter(i => i.tipo === "previsao")
    const riscos     = todos.filter(i => i.tipo === "risco")
    const resumo     = getResumoGeral(rows)
    const porProduto = getRiscosPorProduto(rows)
    const sazon      = getSazonalidade(rows)
    const comparativo = getComparativoValores(rows)
    const distAtraso  = getDistribuicaoAtraso(rows)
    const prevalencia = getPrevalenciaRiscos(rows)

    const ra = resultado.logisticos.atrasou
    const rc = resultado.logisticos.cancelou
    const rb = resultado.logisticos.bloqueado

    return (
      <div className="space-y-10">

        {/* ── 1. Painel situação da carteira ── */}
        <PainelCarteira resumo={resumo} />

        {/* ── 2. Alertas financeiros ── */}
        <section>
          <SectionHeader
            titulo="Alertas financeiros"
            descricao="Os números mais importantes que você precisa acompanhar agora."
          />
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <CardAlerta
              label="Valor em risco de inadimplência"
              valor={brl(resumo.valorEmRisco)}
              sub={`${resumo.nEmRisco.toLocaleString("pt-BR")} clientes com algum risco identificado`}
              cor="red"
            />
            <CardAlerta
              label="Dinheiro que deixou de entrar"
              valor={brl(resumo.valorNaoRecebido)}
              sub="diferença entre o que foi cobrado e o que foi pago"
              cor="amber"
            />
            <CardAlerta
              label="Clientes que atrasaram"
              valor={resumo.nAtrasou.toLocaleString("pt-BR")}
              sub={`${(resumo.taxaAtraso * 100).toFixed(1)}% da base — ticket médio ${brl(resumo.ticketMedio)}`}
              cor="blue"
            />
          </div>
        </section>

        {/* ── 3. O que o sistema consegue detectar ── */}
        <section>
          <SectionHeader
            titulo="O que o sistema consegue detectar com antecedência"
            descricao="Para cada tipo de problema, veja quantos casos o sistema identifica antes de acontecer — assim você age a tempo."
          />
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {ra && (
              <EmCada10
                recall={ra.recall}
                titulo="Atrasos de pagamento"
                descricao="Clientes que vão pagar depois do vencimento"
                corAtiva="#f59e0b"
                corVazia="#fef9c3"
              />
            )}
            {rc && (
              <EmCada10
                recall={rc.recall}
                titulo="Cancelamentos de contrato"
                descricao="Clientes que vão encerrar o serviço"
                corAtiva="#ef4444"
                corVazia="#fee2e2"
              />
            )}
            {rb && (
              <EmCada10
                recall={rb.recall}
                titulo="Bloqueios por inadimplência"
                descricao="Clientes que serão bloqueados por falta de pagamento"
                corAtiva="#7c3aed"
                corVazia="#ede9fe"
              />
            )}
          </div>
          <p className="text-xs text-gray-400 mt-3">
            Exemplo de leitura: "8 em cada 10" significa que, de 10 clientes que iriam atrasar, o sistema identifica 8 com antecedência — 2 passariam despercebidos.
          </p>
        </section>

        {/* ── 4. Perfil de risco da base ── */}
        <section>
          <SectionHeader
            titulo="Como o risco se distribui na sua base de clientes"
            descricao="Veja quais produtos e períodos concentram mais problemas."
          />
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">

            {porProduto.length > 0 && (
              <div className="bg-white rounded-xl border border-gray-200 p-5">
                <h3 className="text-sm font-semibold text-gray-800 mb-1">Risco por produto</h3>
                <p className="text-xs text-gray-400 mb-4">% de clientes com atraso, cancelamento ou bloqueio em cada produto</p>
                <ResponsiveContainer width="100%" height={240}>
                  <BarChart data={porProduto} layout="vertical" margin={{ top: 4, right: 48, left: 0, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" vertical={false} />
                    <XAxis type="number" tickFormatter={v => `${v}%`} tick={{ fontSize: 11 }} axisLine={false} tickLine={false} domain={[0, 100]} />
                    <YAxis type="category" dataKey="produto" tick={{ fontSize: 11 }} width={80} axisLine={false} tickLine={false} />
                    <Tooltip formatter={v => [`${v}%`, "taxa de risco"]}
                      contentStyle={{ borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }} />
                    <Bar dataKey="taxa" radius={[0, 5, 5, 0]}>
                      <LabelList dataKey="taxa" position="right" formatter={(v: unknown) => `${v}%`}
                        style={{ fontSize: 11, fill: "#6b7280", fontWeight: 600 }} />
                      {porProduto.map((d, i) => (
                        <Cell key={i} fill={d.taxa >= 40 ? "#ef4444" : d.taxa >= 25 ? "#f59e0b" : "#10b981"} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
                <p className="text-[11px] text-gray-400 mt-2">Verde = saudável · Amarelo = atenção · Vermelho = alto risco</p>
              </div>
            )}

            {sazon.length > 0 && (
              <div className="bg-white rounded-xl border border-gray-200 p-5">
                <h3 className="text-sm font-semibold text-gray-800 mb-1">Em que época do ano há mais atrasos?</h3>
                <p className="text-xs text-gray-400 mb-4">Porcentagem de clientes que atrasaram em cada mês</p>
                <ResponsiveContainer width="100%" height={240}>
                  <BarChart data={sazon} margin={{ top: 16, right: 8, left: 4, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
                    <XAxis dataKey="mes" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                    <YAxis tickFormatter={v => `${v}%`} tick={{ fontSize: 11 }} axisLine={false} tickLine={false} domain={[0, 100]} />
                    <Tooltip formatter={v => [`${v}%`, "taxa de atraso"]}
                      contentStyle={{ borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }} />
                    <Bar dataKey="taxa" radius={[5, 5, 0, 0]}>
                      <LabelList dataKey="taxa" position="top" formatter={(v: unknown) => `${v}%`}
                        style={{ fontSize: 10, fill: "#6b7280", fontWeight: 600 }} />
                      {sazon.map((d, i) => (
                        <Cell key={i} fill={d.taxa >= 40 ? "#ef4444" : d.taxa >= 25 ? "#f59e0b" : "#4f46e5"} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
                <p className="text-[11px] text-gray-400 mt-2">Meses em vermelho exigem reforço na cobrança preventiva.</p>
              </div>
            )}

            <div className="bg-white rounded-xl border border-gray-200 p-5">
              <h3 className="text-sm font-semibold text-gray-800 mb-1">Quanto os clientes costumam atrasar?</h3>
              <p className="text-xs text-gray-400 mb-4">Distribuição dos dias de atraso em toda a base</p>
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={distAtraso} margin={{ top: 16, right: 8, left: 4, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
                  <XAxis dataKey="faixa" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                  <YAxis tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                  <Tooltip formatter={v => [v, "clientes"]}
                    contentStyle={{ borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }} />
                  <Bar dataKey="total" radius={[5, 5, 0, 0]}>
                    <LabelList dataKey="total" position="top" style={{ fontSize: 11, fill: "#6b7280", fontWeight: 600 }} />
                    {distAtraso.map((_, i) => <Cell key={i} fill={PALETTE[i % PALETTE.length]} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="bg-white rounded-xl border border-gray-200 p-5">
              <h3 className="text-sm font-semibold text-gray-800 mb-1">O que é cobrado versus o que entra no caixa</h3>
              <p className="text-xs text-gray-400 mb-4">Valor médio por cliente: faturado vs efetivamente pago</p>
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={comparativo} margin={{ top: 16, right: 8, left: 4, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
                  <XAxis dataKey="categoria" tick={{ fontSize: 12 }} axisLine={false} tickLine={false} />
                  <YAxis tickFormatter={v => `R$${(v).toFixed(0)}`} tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                  <Tooltip formatter={v => [brl(v as number), ""]}
                    contentStyle={{ borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }} />
                  <Bar dataKey="valor" radius={[5, 5, 0, 0]}>
                    <LabelList dataKey="valor" position="top" formatter={(v: unknown) => brl(v as number)}
                      style={{ fontSize: 10, fill: "#6b7280", fontWeight: 600 }} />
                    {comparativo.map((_, i) => <Cell key={i} fill={["#4f46e5", "#10b981"][i % 2]} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
              <p className="text-[11px] text-gray-400 mt-2">
                A diferença entre as duas barras representa o valor médio não recebido por cliente.
              </p>
            </div>
          </div>
        </section>

        {/* ── 5. Detalhamento das previsões ── */}
        <section>
          <SectionHeader
            titulo="O que o sistema prevê para cada cliente"
            descricao="Entenda em detalhes o que a análise identificou nos seus dados."
          />
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-6">
            {previsoes.map(i => <InsightCard key={i.titulo} insight={i} />)}
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {riscos.map(i => <InsightCard key={i.titulo} insight={i} />)}
          </div>
        </section>

        {/* ── 6. O que fazer com essas informações ── */}
        <section>
          <SectionHeader
            titulo="Como agir com base nessa análise"
            descricao="Sugestões práticas para usar as previsões no dia a dia."
          />
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {[
              {
                cor: "border-l-red-500",
                urgencia: "Ação imediata",
                titulo: "Clientes com risco de bloqueio",
                acao: `Entre em contato com os ${resumo.nBloqueado.toLocaleString("pt-BR")} clientes identificados com risco de bloqueio. Uma negociação antecipada costuma evitar o bloqueio e manter o relacionamento.`,
              },
              {
                cor: "border-l-amber-500",
                urgencia: "Monitorar de perto",
                titulo: "Clientes com tendência a atrasar",
                acao: `Reforce a régua de cobrança para os ${resumo.nAtrasou.toLocaleString("pt-BR")} clientes com histórico de atraso. Lembretes por SMS ou e-mail 3 dias antes do vencimento reduzem significativamente a inadimplência.`,
              },
              {
                cor: "border-l-blue-500",
                urgencia: "Planejamento",
                titulo: "Projete seu fluxo de caixa",
                acao: `Com ${brl(resumo.valorEmRisco)} em faturas de clientes em risco, planeje seu caixa considerando que uma parte desse valor pode atrasar ou não entrar. Use a previsão de valor pago como base.`,
              },
            ].map(card => (
              <div key={card.titulo} className={`bg-white rounded-xl border border-gray-200 border-l-4 ${card.cor} p-5 space-y-2`}>
                <p className="text-[11px] font-bold uppercase tracking-widest text-gray-400">{card.urgencia}</p>
                <h3 className="text-sm font-semibold text-gray-800">{card.titulo}</h3>
                <p className="text-sm text-gray-600 leading-relaxed">{card.acao}</p>
              </div>
            ))}
          </div>
        </section>

      </div>
    )
  }

  return null
}


// ── aba histórico de CSVs ─────────────────────────────────────────────────────

function AbaHistorico({
  historico,
  activeId,
  onSwitch,
  onRemove,
}: {
  historico: CsvEntry[]
  activeId: string | null
  onSwitch: (entry: CsvEntry) => void
  onRemove: (id: string) => void
}) {
  if (historico.length === 0) {
    return (
      <div className="text-center py-20 text-sm text-gray-400">
        Nenhum arquivo carregado ainda. Importe um CSV para começar.
      </div>
    )
  }

  const fmt = (d: Date) =>
    d.toLocaleDateString("pt-BR", { day: "2-digit", month: "short", year: "numeric" }) +
    " às " + d.toLocaleTimeString("pt-BR", { hour: "2-digit", minute: "2-digit" })

  return (
    <div className="space-y-6">
      <p className="text-sm text-gray-500">
        {historico.length} arquivo(s) salvos. O histórico é preservado entre sessões. Clique em <strong>Usar este CSV</strong> para trocar a análise ativa.
      </p>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {historico.map(entry => {
          const ativo = entry.id === activeId
          return (
            <div key={entry.id}
              className={`rounded-xl border-2 p-5 space-y-4 transition-colors ${
                ativo ? "border-indigo-500 bg-indigo-50/30" : "border-gray-200 bg-white"
              }`}>

              {/* cabeçalho */}
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <div className="flex items-center gap-2 mb-0.5">
                    <svg className="w-4 h-4 text-gray-400 shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M19.5 14.25v-2.625a3.375 3.375 0 00-3.375-3.375h-1.5A1.125 1.125 0 0113.5 7.125v-1.5a3.375 3.375 0 00-3.375-3.375H8.25m0 12.75h7.5m-7.5 3H12M10.5 2.25H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 00-9-9z" />
                    </svg>
                    <p className="text-sm font-semibold text-gray-800 truncate">{entry.name}</p>
                  </div>
                  <p className="text-xs text-gray-400">{fmt(entry.uploadedAt)}</p>
                </div>
                {ativo && (
                  <span className="shrink-0 text-[11px] font-semibold text-indigo-600 bg-indigo-100 px-2.5 py-1 rounded-full">
                    Ativo
                  </span>
                )}
              </div>

              {/* estatísticas */}
              <div className="grid grid-cols-2 gap-2">
                <div className="bg-gray-50 rounded-lg px-3 py-2">
                  <p className="text-[11px] text-gray-400 uppercase tracking-wide">Registros</p>
                  <p className="text-sm font-bold text-gray-800">{entry.rowCount.toLocaleString("pt-BR")}</p>
                </div>
                <div className="bg-gray-50 rounded-lg px-3 py-2">
                  <p className="text-[11px] text-gray-400 uppercase tracking-wide">Colunas</p>
                  <p className="text-sm font-bold text-gray-800">{entry.rows[0] ? Object.keys(entry.rows[0]).length : "—"}</p>
                </div>
                <div className={`rounded-lg px-3 py-2 col-span-2 ${entry.hasIaCols ? "bg-green-50" : "bg-gray-50"}`}>
                  <p className={`text-[11px] uppercase tracking-wide font-medium ${entry.hasIaCols ? "text-green-600" : "text-gray-400"}`}>
                    {entry.hasIaCols ? "Compatível com Previsões IA" : "Sem colunas para Previsões IA"}
                  </p>
                </div>
                {!entry.savedOffline && (
                  <div className="rounded-lg px-3 py-2 col-span-2 bg-amber-50 border border-amber-200">
                    <p className="text-[11px] text-amber-700 font-medium">
                      Arquivo não salvo localmente — recarregue o CSV para usar as Previsões IA
                    </p>
                  </div>
                )}
              </div>

              {/* ações */}
              <div className="flex gap-2">
                {!ativo && (
                  <button
                    onClick={() => onSwitch(entry)}
                    disabled={entry.rows.length === 0}
                    title={entry.rows.length === 0 ? "Dados não disponíveis — recarregue o arquivo" : undefined}
                    className="flex-1 text-sm font-medium bg-indigo-600 hover:bg-indigo-700 disabled:opacity-40 disabled:cursor-not-allowed text-white px-3 py-2 rounded-lg transition-colors cursor-pointer">
                    Usar este CSV
                  </button>
                )}
                <button
                  onClick={() => onRemove(entry.id)}
                  className={`text-sm font-medium border border-gray-200 hover:bg-red-50 hover:border-red-200 hover:text-red-600 text-gray-500 px-3 py-2 rounded-lg transition-colors cursor-pointer ${!ativo ? "" : "flex-1"}`}>
                  Remover
                </button>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}


// ── página principal ──────────────────────────────────────────────────────────

type StoredEntry = Omit<CsvEntry, "rows" | "uploadedAt"> & { uploadedAt: string }

function parseStoredEntries(stored: StoredEntry[]): CsvEntry[] {
  return stored.map(e => {
    let rows: CsvRow[] = []
    if (e.rawText) {
      const r = Papa.parse<CsvRow>(e.rawText, { header: true, skipEmptyLines: true })
      rows = r.data
    }
    return { ...e, uploadedAt: new Date(e.uploadedAt), rows }
  })
}

async function fetchHistorico(): Promise<CsvEntry[]> {
  try {
    const res = await fetch("/api/historico")
    if (!res.ok) return []
    const data: StoredEntry[] = await res.json()
    return parseStoredEntries(data)
  } catch { return [] }
}

async function saveEntryToDB(entry: CsvEntry): Promise<void> {
  await fetch("/api/historico", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      id:           entry.id,
      name:         entry.name,
      uploadedAt:   entry.uploadedAt.toISOString(),
      rowCount:     entry.rowCount,
      rawText:      entry.rawText,
      hasIaCols:    entry.hasIaCols,
      savedOffline: entry.savedOffline,
    }),
  })
}

async function deleteEntryFromDB(id: string): Promise<void> {
  await fetch(`/api/historico/${id}`, { method: "DELETE" })
}

export default function DashboardPage() {
  const [rows, setRows]             = useState<CsvRow[]>([])
  const [fileName, setFileName]     = useState<string | null>(null)
  const [tab, setTab]               = useState<Tab>("dashboard")
  const [iaStatus, setIaStatus]     = useState<IaStatus>("idle")
  const [iaResultado, setIaResultado] = useState<IaResultado | null>(null)
  const [iaErroMsg, setIaErroMsg]   = useState<string>("")
  const [historico, setHistorico]   = useState<CsvEntry[]>([])
  const [activeId, setActiveId]     = useState<string | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)

  // carrega a lista do histórico — sem auto-selecionar nenhum arquivo
  // se houver arquivos salvos, navega para a aba de seleção
  useEffect(() => {
    fetchHistorico().then(entries => {
      if (entries.length > 0) {
        setHistorico(entries)
        setTab("historico")
      }
    })
  }, [])

  async function treinarModelo(file: File) {
    setIaStatus("loading")
    setIaResultado(null)
    setIaErroMsg("")
    try {
      const fd = new FormData()
      fd.append("csv", file)
      const res = await fetch("/api/modelo", { method: "POST", body: fd })
      const data = await res.json()
      if (data.erro) throw new Error(data.erro)
      setIaResultado(data)
      setIaStatus("done")
    } catch (e) {
      setIaErroMsg(String(e))
      setIaStatus("erro")
    }
  }

  function handleFile(file: File) {
    const reader = new FileReader()
    reader.onload = e => {
      const rawText = (e.target?.result as string) ?? ""
      Papa.parse<CsvRow>(rawText, {
        header: true,
        skipEmptyLines: true,
        complete: r => {
          const hasIaCols = REQUIRED_IA_COLS.every(c => c in (r.data[0] ?? {}))
          const entry: CsvEntry = {
            id: `${Date.now()}-${Math.random().toString(36).slice(2)}`,
            name: file.name,
            uploadedAt: new Date(),
            rows: r.data,
            rowCount: r.data.length,
            rawText,
            hasIaCols,
            savedOffline: true,
          }
          saveEntryToDB(entry)
          setHistorico(prev => [entry, ...prev.filter(e => e.name !== file.name)])
          setActiveId(entry.id)
          setFileName(file.name)
          setRows(r.data)
          setIaStatus("idle")
          setIaResultado(null)
          setIaErroMsg("")
          if (hasIaCols) treinarModelo(file)
        },
      })
    }
    reader.readAsText(file, "UTF-8")
  }

  function switchToCsv(entry: CsvEntry) {
    setRows(entry.rows)
    setFileName(entry.name)
    setActiveId(entry.id)
    setTab("dashboard")
    setIaResultado(null)
    if (entry.hasIaCols && entry.rawText) {
      const blob = new Blob([entry.rawText], { type: "text/csv" })
      const file = new File([blob], entry.name, { type: "text/csv" })
      treinarModelo(file)
    } else {
      setIaStatus("idle")
      setIaErroMsg("")
    }
  }

  function removeFromHistorico(id: string) {
    deleteEntryFromDB(id)
    const remaining = historico.filter(e => e.id !== id)
    setHistorico(remaining)
    if (id === activeId) {
      if (remaining.length > 0) {
        switchToCsv(remaining[0])
      } else {
        setRows([])
        setFileName(null)
        setActiveId(null)
        setIaStatus("idle")
        setIaResultado(null)
      }
    }
  }

  const schema          = useMemo(() => analyzeSchema(rows),            [rows])
  const kpis            = useMemo(() => calcKPIs(rows),                 [rows])
  // gráficos genéricos: até 6 colunas categóricas e 4 numéricas
  const catCharts       = useMemo(() =>
    schema.categorical.slice(0, 6).map(col => ({ col, data: freqChart(rows, col) })),
    [rows, schema])
  const numSummaries    = useMemo(() =>
    schema.numeric.slice(0, 6).map(col => ({ col, info: numericSummary(rows, col) })).filter(x => x.info),
    [rows, schema])
  const numHistograms   = useMemo(() =>
    schema.numeric.slice(0, 4).map(col => ({ col, data: numericHistogram(rows, col) })).filter(x => x.data.length > 1),
    [rows, schema])
  const binaryCards     = useMemo(() =>
    schema.binary.map(col => ({ col, data: binaryBreakdown(rows, col) })).filter(x => x.data),
    [rows, schema])
  const dateCharts      = useMemo(() => {
    if (!schema.dates.length) return []
    const dateCol = schema.dates[0]
    const valueCol = schema.numeric[0]
    return [{ dateCol, valueCol, data: sazonalidadeAuto(rows, dateCol, valueCol) }]
  }, [rows, schema])
  // blocos ISP (condicionais)
  const tecnologiaData  = useMemo(() => getTecnologiaBreakdown(rows),   [rows])
  const segmentoData    = useMemo(() => getSegmentoBreakdown(rows),     [rows])
  const pagamentoData   = useMemo(() => getFormaPagamentoRisco(rows),   [rows])
  const npsData         = useMemo(() => getNPSDistribuicao(rows),       [rows])
  const canalData       = useMemo(() => getCanalVendaRisco(rows),       [rows])
  const redeData        = useMemo(() => getRedeQualidade(rows),         [rows])
  const equipData       = useMemo(() => getEquipamentoIdade(rows),      [rows])
  const scoreData       = useMemo(() => getScoreCreditoFaixas(rows),    [rows])
  const suporteResumo   = useMemo(() => getSuporteResumo(rows),         [rows])

  const TABS: { id: Tab; label: string; loading?: boolean; badge?: number }[] = [
    { id: "dashboard", label: "Dashboard" },
    { id: "criar",     label: "Criar Gráfico" },
    { id: "ia",        label: "Previsões IA", loading: iaStatus === "loading" },
    { id: "historico", label: "Meus Arquivos", badge: historico.length },
  ]

  return (
    <div className="min-h-screen bg-gray-50 font-sans">
      {/* header */}
      <header className="bg-white border-b border-gray-200 sticky top-0 z-10">
        <div className="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between">
          <div>
            <h1 className="text-lg font-semibold text-gray-900">Análise ISP</h1>
            {fileName
              ? <p className="text-xs text-gray-400 mt-0.5">{fileName} · {rows.length.toLocaleString("pt-BR")} registros</p>
              : <p className="text-xs text-gray-400 mt-0.5">Importe um CSV para começar</p>
            }
          </div>
          <button
            onClick={() => fileRef.current?.click()}
            className="flex items-center gap-2 bg-indigo-600 hover:bg-indigo-700 text-white text-sm font-medium px-4 py-2 rounded-lg transition-colors cursor-pointer"
          >
            <UploadIcon />
            {rows.length > 0 ? "Trocar CSV" : "Importar CSV"}
          </button>
          <input ref={fileRef} type="file" accept=".csv" className="hidden"
            onChange={e => { const f = e.target.files?.[0]; if (f) handleFile(f) }} />
        </div>

        {(rows.length > 0 || historico.length > 0) && (
          <div className="max-w-7xl mx-auto px-6 flex gap-1 border-t border-gray-100">
            {TABS.map(t => (
              <button key={t.id} onClick={() => setTab(t.id)}
                className={`flex items-center gap-2 px-4 py-2.5 text-sm font-medium transition-colors border-b-2 -mb-px cursor-pointer ${
                  tab === t.id ? "border-indigo-600 text-indigo-600" : "border-transparent text-gray-500 hover:text-gray-700"
                }`}>
                {t.label}
                {t.loading && (
                  <svg className="animate-spin w-3.5 h-3.5 text-indigo-400" fill="none" viewBox="0 0 24 24">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z" />
                  </svg>
                )}
                {t.badge !== undefined && t.badge > 0 && (
                  <span className={`text-[11px] font-bold px-1.5 py-0.5 rounded-full min-w-[18px] text-center leading-none ${
                    tab === t.id ? "bg-indigo-100 text-indigo-600" : "bg-gray-100 text-gray-500"
                  }`}>{t.badge}</span>
                )}
              </button>
            ))}
          </div>
        )}
      </header>

      <main className="max-w-7xl mx-auto px-6 py-8 space-y-6">

        {/* empty state */}
        {!rows.length && (
          <div className="space-y-4">
            <div onClick={() => fileRef.current?.click()}
              className="border-2 border-dashed border-gray-300 rounded-2xl p-20 text-center cursor-pointer hover:border-indigo-400 hover:bg-indigo-50/40 transition-colors">
              <div className="flex justify-center mb-4">
                <div className="w-14 h-14 bg-indigo-100 rounded-2xl flex items-center justify-center">
                  <UploadIcon className="w-6 h-6 text-indigo-600" />
                </div>
              </div>
              <p className="font-medium text-gray-700">Arraste ou clique para importar um CSV</p>
              <p className="text-sm text-gray-400 mt-1">Suporta o formato de dados ISP com colunas de fatura, pagamento e status</p>
            </div>
            {historico.length > 0 && (
              <div className="flex items-center justify-center gap-3">
                <span className="text-sm text-gray-400">ou selecione um arquivo já importado</span>
                <button
                  onClick={() => setTab("historico")}
                  className="text-sm font-medium text-indigo-600 hover:text-indigo-800 underline underline-offset-2 cursor-pointer transition-colors">
                  Ver Meus Arquivos ({historico.length})
                </button>
              </div>
            )}
          </div>
        )}

        {/* aba: dashboard */}
        {rows.length > 0 && tab === "dashboard" && (
          <>
            {/* KPIs */}
            {kpis && (
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
                <KpiCard label="Total de Faturas" value={kpis.n.toLocaleString("pt-BR")} />
                <KpiCard label="Valor Faturado"   value={brl(kpis.valorFaturado)} />
                <KpiCard label="Valor Pago"        value={brl(kpis.valorPago)} />
                <KpiCard label="Taxa de Atraso"    value={pct(kpis.nAtrasou / kpis.n)}   sub={`${kpis.nAtrasou} clientes`} />
                <KpiCard label="Cancelamentos"     value={pct(kpis.nCancelou / kpis.n)}  sub={`${kpis.nCancelou} clientes`} />
                <KpiCard label="Bloqueios"         value={pct(kpis.nBloqueado / kpis.n)} sub={`${kpis.nBloqueado} clientes`} />
              </div>
            )}

            {/* colunas */}
            <div>
              <p className="text-xs font-semibold text-gray-400 uppercase tracking-widest mb-3">Colunas do arquivo</p>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
                {colCounts.map(({ col, count }) => <ColumnCard key={col} col={col} count={count} />)}
              </div>
            </div>

            {/* gráficos */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {/* faturamento por estado */}
              <div className="bg-white rounded-xl border border-gray-200 p-5">
                <h2 className="text-sm font-semibold text-gray-800 mb-5">Faturamento por Estado</h2>
                <ResponsiveContainer width="100%" height={280}>
                  <BarChart data={estadoData} margin={{ top: 16, right: 8, left: 4, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
                    <XAxis dataKey="estado" tick={{ fontSize: 12 }} axisLine={false} tickLine={false} />
                    <YAxis tickFormatter={v => `R$${(v/1000).toFixed(0)}k`} tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                    <Tooltip formatter={v => [brl(v as number), "Faturamento"]}
                      contentStyle={{ borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }} />
                    <Bar dataKey="valor" radius={[5, 5, 0, 0]}>
                      {estadoData.map((_, i) => <Cell key={i} fill={PALETTE[i % PALETTE.length]} />)}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>

              {/* distribuição de atraso */}
              <div className="bg-white rounded-xl border border-gray-200 p-5">
                <h2 className="text-sm font-semibold text-gray-800 mb-5">Distribuição de Atraso</h2>
                <ResponsiveContainer width="100%" height={280}>
                  <BarChart data={atrasoData} margin={{ top: 16, right: 8, left: 4, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
                    <XAxis dataKey="faixa" tick={{ fontSize: 12 }} axisLine={false} tickLine={false} />
                    <YAxis tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                    <Tooltip formatter={v => [v, "Faturas"]}
                      contentStyle={{ borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }} />
                    <Bar dataKey="total" radius={[5, 5, 0, 0]}>
                      <LabelList dataKey="total" position="top" style={{ fontSize: 11, fill: "#6b7280", fontWeight: 600 }} />
                      {atrasoData.map((_, i) => <Cell key={i} fill={PALETTE[i % PALETTE.length]} />)}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>

              {/* status dos clientes */}
              <div className="bg-white rounded-xl border border-gray-200 p-5">
                <h2 className="text-sm font-semibold text-gray-800 mb-5">Status dos Clientes</h2>
                <ResponsiveContainer width="100%" height={280}>
                  <BarChart data={statusData} margin={{ top: 16, right: 8, left: 4, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
                    <XAxis dataKey="status" tick={{ fontSize: 12 }} axisLine={false} tickLine={false} />
                    <YAxis tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                    <Tooltip formatter={v => [v, "Clientes"]}
                      contentStyle={{ borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }} />
                    <Bar dataKey="total" radius={[5, 5, 0, 0]}>
                      <LabelList dataKey="total" position="top" style={{ fontSize: 11, fill: "#6b7280", fontWeight: 600 }} />
                      {statusData.map((_, i) => <Cell key={i} fill={PALETTE[i % PALETTE.length]} />)}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>

              {/* top empresas */}
              <div className="bg-white rounded-xl border border-gray-200 p-5">
                <h2 className="text-sm font-semibold text-gray-800 mb-5">Top Empresas por Faturamento</h2>
                <ResponsiveContainer width="100%" height={280}>
                  <BarChart data={empresaData} layout="vertical" margin={{ top: 4, right: 40, left: 0, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" vertical={false} />
                    <XAxis type="number" tick={{ fontSize: 11 }} axisLine={false} tickLine={false}
                      tickFormatter={v => `R$${(v/1000).toFixed(0)}k`} />
                    <YAxis type="category" dataKey="empresa" tick={{ fontSize: 11 }} width={120} axisLine={false} tickLine={false} />
                    <Tooltip formatter={v => [brl(v as number), "Faturamento"]}
                      contentStyle={{ borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }} />
                    <Bar dataKey="valor" radius={[0, 5, 5, 0]}>
                      <LabelList dataKey="valor" position="right" formatter={v => brl(v as number)}
                        style={{ fontSize: 10, fill: "#6b7280", fontWeight: 600 }} />
                      {empresaData.map((_, i) => <Cell key={i} fill={PALETTE[i % PALETTE.length]} />)}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* ── bloco: clientes & planos ── */}
            {(tecnologiaData.length > 0 || segmentoData.length > 0) && (
              <>
                <p className="text-xs font-semibold text-gray-400 uppercase tracking-widest mt-4">Clientes &amp; Planos</p>
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">

                  {tecnologiaData.length > 0 && (
                    <div className="bg-white rounded-xl border border-gray-200 p-5">
                      <h2 className="text-sm font-semibold text-gray-800 mb-1">Tecnologia de Conexão</h2>
                      <p className="text-xs text-gray-400 mb-4">Clientes e taxa de risco por tipo de tecnologia</p>
                      <ResponsiveContainer width="100%" height={260}>
                        <BarChart data={tecnologiaData} margin={{ top: 16, right: 48, left: 4, bottom: 4 }} layout="vertical">
                          <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" vertical={false} />
                          <XAxis type="number" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                          <YAxis type="category" dataKey="tecnologia" tick={{ fontSize: 11 }} width={70} axisLine={false} tickLine={false} />
                          <Tooltip formatter={(v, name) => [name === "taxaRisco" ? `${v}%` : (v as number)?.toLocaleString("pt-BR"), name === "taxaRisco" ? "Taxa de risco" : "Total de clientes"]}
                            contentStyle={{ borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }} />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Bar dataKey="total" name="Clientes" fill="#4f46e5" radius={[0, 3, 3, 0]} />
                          <Bar dataKey="taxaRisco" name="Risco (%)" fill="#ef4444" radius={[0, 3, 3, 0]}>
                            <LabelList dataKey="taxaRisco" position="right" formatter={(v: unknown) => `${v}%`}
                              style={{ fontSize: 10, fill: "#6b7280", fontWeight: 600 }} />
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  )}

                  {segmentoData.length > 0 && (
                    <div className="bg-white rounded-xl border border-gray-200 p-5">
                      <h2 className="text-sm font-semibold text-gray-800 mb-1">Segmento de Clientes</h2>
                      <p className="text-xs text-gray-400 mb-4">Residencial, empresarial e corporativo</p>
                      <ResponsiveContainer width="100%" height={260}>
                        <BarChart data={segmentoData} margin={{ top: 16, right: 8, left: 4, bottom: 4 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
                          <XAxis dataKey="segmento" tick={{ fontSize: 12 }} axisLine={false} tickLine={false} />
                          <YAxis tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                          <Tooltip formatter={(v, name) => [name === "taxaRisco" ? `${v}%` : brl(v as number), name === "taxaRisco" ? "Taxa de risco" : "Ticket médio"]}
                            contentStyle={{ borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }} />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Bar dataKey="total" name="Clientes" fill="#06b6d4" radius={[4, 4, 0, 0]}>
                            <LabelList dataKey="total" position="top" style={{ fontSize: 10, fill: "#6b7280", fontWeight: 600 }} />
                          </Bar>
                          <Bar dataKey="taxaRisco" name="Risco (%)" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  )}

                </div>
              </>
            )}

            {/* ── bloco: financeiro ── */}
            {(pagamentoData.length > 0 || scoreData.length > 0) && (
              <>
                <p className="text-xs font-semibold text-gray-400 uppercase tracking-widest mt-4">Financeiro</p>
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">

                  {pagamentoData.length > 0 && (
                    <div className="bg-white rounded-xl border border-gray-200 p-5">
                      <h2 className="text-sm font-semibold text-gray-800 mb-1">Forma de Pagamento vs Inadimplência</h2>
                      <p className="text-xs text-gray-400 mb-4">Taxa de atraso por método de pagamento</p>
                      <ResponsiveContainer width="100%" height={240}>
                        <BarChart data={pagamentoData} margin={{ top: 16, right: 8, left: 4, bottom: 4 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
                          <XAxis dataKey="forma" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                          <YAxis tickFormatter={v => `${v}%`} tick={{ fontSize: 11 }} axisLine={false} tickLine={false} domain={[0, 100]} />
                          <Tooltip formatter={v => [`${v}%`, "taxa de atraso"]}
                            contentStyle={{ borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }} />
                          <Bar dataKey="taxaAtraso" radius={[5, 5, 0, 0]}>
                            <LabelList dataKey="taxaAtraso" position="top" formatter={(v: unknown) => `${v}%`}
                              style={{ fontSize: 10, fill: "#6b7280", fontWeight: 600 }} />
                            {pagamentoData.map((d, i) => (
                              <Cell key={i} fill={d.taxaAtraso >= 40 ? "#ef4444" : d.taxaAtraso >= 20 ? "#f59e0b" : "#10b981"} />
                            ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  )}

                  {scoreData.length > 0 && (
                    <div className="bg-white rounded-xl border border-gray-200 p-5">
                      <h2 className="text-sm font-semibold text-gray-800 mb-1">Score de Crédito vs Atraso</h2>
                      <p className="text-xs text-gray-400 mb-4">Relação entre pontuação de crédito e inadimplência</p>
                      <ResponsiveContainer width="100%" height={240}>
                        <BarChart data={scoreData} margin={{ top: 16, right: 8, left: 4, bottom: 4 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
                          <XAxis dataKey="faixa" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                          <YAxis tickFormatter={v => `${v}%`} tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                          <Tooltip formatter={(v, name) => [name === "taxaAtraso" ? `${v}%` : (v as number)?.toLocaleString("pt-BR"), name === "taxaAtraso" ? "Taxa de atraso" : "Clientes"]}
                            contentStyle={{ borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }} />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Bar dataKey="total" name="Clientes" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
                          <Bar dataKey="taxaAtraso" name="Atraso (%)" fill="#ef4444" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  )}

                </div>
              </>
            )}

            {/* ── bloco: suporte & comercial ── */}
            {(npsData.length > 0 || canalData.length > 0) && (
              <>
                <p className="text-xs font-semibold text-gray-400 uppercase tracking-widest mt-4">Suporte &amp; Comercial</p>

                {suporteResumo && (
                  <div className="grid grid-cols-3 gap-4">
                    <KpiCard label="NPS Score" value={`${suporteResumo.npsScore > 0 ? "+" : ""}${suporteResumo.npsScore}`} sub="promotores − detratores" />
                    <KpiCard label="Satisfação Média" value={`${suporteResumo.npsMedia}/10`} sub="média de NPS dos clientes" />
                    <KpiCard label="Chamados / mês" value={suporteResumo.ticketsMedia.toFixed(1)} sub="média por cliente" />
                  </div>
                )}

                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">

                  {npsData.length > 0 && (
                    <div className="bg-white rounded-xl border border-gray-200 p-5">
                      <h2 className="text-sm font-semibold text-gray-800 mb-1">Satisfação dos Clientes (NPS)</h2>
                      <p className="text-xs text-gray-400 mb-4">Promotores, neutros e detratores na base</p>
                      <ResponsiveContainer width="100%" height={220}>
                        <BarChart data={npsData} margin={{ top: 16, right: 8, left: 4, bottom: 4 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
                          <XAxis dataKey="categoria" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                          <YAxis tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                          <Tooltip formatter={v => [(v as number)?.toLocaleString("pt-BR"), "clientes"]}
                            contentStyle={{ borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }} />
                          <Bar dataKey="total" radius={[5, 5, 0, 0]}>
                            <LabelList dataKey="total" position="top" style={{ fontSize: 11, fill: "#6b7280", fontWeight: 600 }} />
                            {npsData.map((d, i) => (
                              <Cell key={i} fill={["#ef4444","#f59e0b","#10b981"][i % 3]} />
                            ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  )}

                  {canalData.length > 0 && (
                    <div className="bg-white rounded-xl border border-gray-200 p-5">
                      <h2 className="text-sm font-semibold text-gray-800 mb-1">Canal de Venda</h2>
                      <p className="text-xs text-gray-400 mb-4">Volume de clientes e risco por canal de aquisição</p>
                      <ResponsiveContainer width="100%" height={220}>
                        <BarChart data={canalData} margin={{ top: 16, right: 8, left: 4, bottom: 4 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
                          <XAxis dataKey="canal" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                          <YAxis tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                          <Tooltip formatter={(v, name) => [name === "taxaRisco" ? `${v}%` : (v as number)?.toLocaleString("pt-BR"), name === "taxaRisco" ? "Taxa de risco" : "Clientes"]}
                            contentStyle={{ borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }} />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Bar dataKey="total" name="Clientes" fill="#14b8a6" radius={[4, 4, 0, 0]} />
                          <Bar dataKey="taxaRisco" name="Risco (%)" fill="#f97316" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  )}

                </div>
              </>
            )}

            {/* ── bloco: rede & equipamentos ── */}
            {(redeData.length > 0 || equipData.length > 0) && (
              <>
                <p className="text-xs font-semibold text-gray-400 uppercase tracking-widest mt-4">Rede &amp; Equipamentos</p>
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">

                  {redeData.length > 0 && (
                    <div className="bg-white rounded-xl border border-gray-200 p-5">
                      <h2 className="text-sm font-semibold text-gray-800 mb-1">Qualidade de Rede por Tecnologia</h2>
                      <p className="text-xs text-gray-400 mb-4">Latência média (ms) e pacotes perdidos (%) por tipo de conexão</p>
                      <ResponsiveContainer width="100%" height={240}>
                        <BarChart data={redeData} margin={{ top: 16, right: 8, left: 4, bottom: 4 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
                          <XAxis dataKey="tecnologia" tick={{ fontSize: 12 }} axisLine={false} tickLine={false} />
                          <YAxis tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                          <Tooltip contentStyle={{ borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }} />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Bar dataKey="latenciaMedia" name="Latência (ms)" fill="#4f46e5" radius={[4, 4, 0, 0]}>
                            <LabelList dataKey="latenciaMedia" position="top" formatter={(v: unknown) => `${v}ms`}
                              style={{ fontSize: 10, fill: "#6b7280", fontWeight: 600 }} />
                          </Bar>
                          <Bar dataKey="pacotesPerdidos" name="Pkt perdidos (%)" fill="#ef4444" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  )}

                  {equipData.length > 0 && (
                    <div className="bg-white rounded-xl border border-gray-200 p-5">
                      <h2 className="text-sm font-semibold text-gray-800 mb-1">Idade dos Equipamentos vs Risco</h2>
                      <p className="text-xs text-gray-400 mb-4">Equipamentos mais antigos concentram mais riscos</p>
                      <ResponsiveContainer width="100%" height={240}>
                        <BarChart data={equipData} margin={{ top: 16, right: 8, left: 4, bottom: 4 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
                          <XAxis dataKey="faixa" tick={{ fontSize: 12 }} axisLine={false} tickLine={false} />
                          <YAxis tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                          <Tooltip formatter={(v, name) => [name === "taxaRisco" ? `${v}%` : (v as number)?.toLocaleString("pt-BR"), name === "taxaRisco" ? "Taxa de risco" : "Equipamentos"]}
                            contentStyle={{ borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }} />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Bar dataKey="total" name="Equipamentos" fill="#84cc16" radius={[4, 4, 0, 0]} />
                          <Bar dataKey="taxaRisco" name="Risco (%)" fill="#f59e0b" radius={[4, 4, 0, 0]}>
                            {equipData.map((d, i) => (
                              <Cell key={i} fill={d.taxaRisco >= 40 ? "#ef4444" : d.taxaRisco >= 25 ? "#f59e0b" : "#10b981"} />
                            ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  )}

                </div>
              </>
            )}

          </>
        )}

        {/* aba: criar gráfico */}
        {rows.length > 0 && tab === "criar" && <CustomChartBuilder rows={rows} />}

        {/* aba: previsões IA */}
        {tab === "ia" && <AbaIA status={iaStatus} resultado={iaResultado} erroMsg={iaErroMsg} rows={rows} />}

        {/* aba: histórico de arquivos */}
        {tab === "historico" && (
          <AbaHistorico
            historico={historico}
            activeId={activeId}
            onSwitch={switchToCsv}
            onRemove={removeFromHistorico}
          />
        )}
      </main>
    </div>
  )
}
