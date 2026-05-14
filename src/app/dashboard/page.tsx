"use client"

import { useState, useRef, useMemo, useEffect } from "react"
import Papa from "papaparse"
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Cell, LabelList, Legend,
  LineChart, Line, AreaChart, Area, PieChart, Pie,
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

interface RegResultado {
  MAE:             number
  R2:              number
  media_prevista:  number
  min_previsto:    number
  max_previsto:    number
  total_registros: number
  distribuicao:    { faixa: string; total: number }[]
  comparativo:     { real: number; previsto: number }[]
}
interface ClsResultado {
  AUC_ROC:         number
  precision:       number
  recall:          number
  f1:              number
  positivos:       number
  negativos:       number
  total_registros: number
  pct_positivos:   number
}
interface IaResultado {
  regressao:       Record<string, RegResultado>
  classificacao:   Record<string, ClsResultado>
  features_usadas: string[]
  linhas_treino:   number
  linhas_teste:    number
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

const PALETTE = [
  "#4f46e5", "#f59e0b", "#10b981", "#ef4444", "#06b6d4",
  "#f97316", "#8b5cf6", "#84cc16", "#ec4899", "#14b8a6",
]

const REQUIRED_IA_COLS = ["valor_pago", "atraso_dias", "atrasou", "cancelou", "bloqueado"]

function detectCsvType(rows: CsvRow[]): string {
  if (!rows.length) return ""
  const cols = new Set(Object.keys(rows[0]).map(c => c.toLowerCase()))
  if (cols.has("latitude") || cols.has("longitude"))              return "clientes"
  if (cols.has("complemento"))                                     return "enderecos"
  if (cols.has("vencimento") && cols.has("juros"))                return "faturas"
  if (cols.has("fidelidade_meses") || cols.has("data_ativacao"))  return "contratos"
  return ""
}

const CSV_TYPE_CONFIG: Record<string, {
  excludeCols?: string[]
  hideDateCharts?: boolean
  hideNumHistograms?: boolean
}> = {
  clientes:  { excludeCols: ["latitude", "longitude"], hideDateCharts: true },
  contratos: { hideDateCharts: true },
  enderecos: { excludeCols: ["complemento"], hideNumHistograms: true },
  faturas:   { hideDateCharts: true },
}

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

type ChartType  = "bar-v" | "bar-h" | "line" | "area" | "pie"
type MetricType = "count" | "sum" | "avg"
type ChartStyle = "grouped" | "stacked"

function buildChartData(
  rows: CsvRow[],
  xField: string,
  groupField: string,
  metricType: MetricType,
  valueField: string,
) {
  const getValue = (r: CsvRow) => {
    if (metricType === "count") return 1
    const v = parseFloat(r[valueField] || "0")
    return isNaN(v) ? 0 : v
  }
  const agg = (sum: number, count: number) =>
    metricType === "avg" ? Math.round(sum / count * 100) / 100 : Math.round(sum * 100) / 100

  if (!groupField) {
    const map: Record<string, { sum: number; count: number }> = {}
    rows.forEach(r => {
      const k = r[xField] || "(vazio)"
      if (!map[k]) map[k] = { sum: 0, count: 0 }
      map[k].sum += getValue(r); map[k].count++
    })
    const sorted = Object.entries(map).sort((a, b) => agg(b[1].sum, b[1].count) - agg(a[1].sum, a[1].count))
    return {
      data: sorted.slice(0, 20).map(([k, d]) => ({ __x: k, valor: agg(d.sum, d.count) })),
      groups: null as string[] | null,
    }
  }

  const groupTotals: Record<string, number> = {}
  rows.forEach(r => { const g = r[groupField] || "(vazio)"; groupTotals[g] = (groupTotals[g] ?? 0) + getValue(r) })
  const topGroups = Object.entries(groupTotals).sort((a, b) => b[1] - a[1]).slice(0, 8).map(([g]) => g)

  const pivot: Record<string, Record<string, { sum: number; count: number }>> = {}
  rows.forEach(r => {
    const xKey = r[xField] || "(vazio)"; const gKey = r[groupField] || "(vazio)"
    if (!topGroups.includes(gKey)) return
    if (!pivot[xKey]) pivot[xKey] = {}
    if (!pivot[xKey][gKey]) pivot[xKey][gKey] = { sum: 0, count: 0 }
    pivot[xKey][gKey].sum += getValue(r); pivot[xKey][gKey].count++
  })
  const data = Object.keys(pivot).sort().slice(0, 20).map(xKey => {
    const row: Record<string, number | string> = { __x: xKey }
    topGroups.forEach(g => { const d = pivot[xKey]?.[g]; row[g] = d ? agg(d.sum, d.count) : 0 })
    return row
  })
  return { data, groups: topGroups }
}

function fmtMetric(metricType: MetricType) {
  return (v: number) => metricType === "count" ? v.toLocaleString("pt-BR") : v.toLocaleString("pt-BR", { maximumFractionDigits: 2 })
}

function labelMetric(metricType: MetricType, valueField: string) {
  if (metricType === "sum") return `Soma de ${valueField}`
  if (metricType === "avg") return `Média de ${valueField}`
  return "Contagem"
}

const CHART_TYPES: { id: ChartType; label: string; icon: string }[] = [
  { id: "bar-v", label: "Barras",      icon: "▐█ █▌" },
  { id: "bar-h", label: "Horizontal",  icon: "≡"      },
  { id: "line",  label: "Linha",       icon: "∿"      },
  { id: "area",  label: "Área",        icon: "◭"      },
  { id: "pie",   label: "Pizza",       icon: "◕"      },
]

function CustomChartBuilder({ rows }: { rows: CsvRow[] }) {
  const columns    = useMemo(() => rows.length > 0 ? Object.keys(rows[0]) : [], [rows])
  const numericCols = useMemo(() =>
    columns.filter(col => {
      const vals = rows.slice(0, 50).map(r => r[col]).filter(v => v !== "" && v !== undefined)
      return vals.length > 0 && vals.filter(v => !isNaN(parseFloat(v))).length / vals.length >= 0.8
    }), [rows, columns])

  const [cfg, setCfg] = useState({
    chartType:  "bar-v"    as ChartType,
    xField:     columns[0] ?? "",
    metricType: "count"    as MetricType,
    valueField: numericCols[0] ?? "",
    groupField: "",
    style:      "grouped"  as ChartStyle,
  })
  const [built, setBuilt] = useState<typeof cfg | null>(null)

  const result = useMemo(() => {
    if (!built?.xField) return null
    return buildChartData(rows, built.xField, built.chartType === "pie" ? "" : built.groupField, built.metricType, built.valueField)
  }, [rows, built])

  const tooltipStyle = { borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }

  function renderChart() {
    if (!result || !built || result.data.length === 0)
      return <p className="text-sm text-gray-400 text-center py-12">Nenhum dado encontrado.</p>

    const fmt     = fmtMetric(built.metricType)
    const mlabel  = labelMetric(built.metricType, built.valueField)
    const { data, groups } = result
    const isH     = built.chartType === "bar-h"

    if (built.chartType === "pie") {
      const pieData = data.map(d => ({ name: String(d.__x), value: Number(d.valor) }))
      return (
        <ResponsiveContainer width="100%" height={400}>
          <PieChart>
            <Pie data={pieData} dataKey="value" nameKey="name" cx="50%" cy="50%" outerRadius={150}
              label={({ name, percent }) => `${name} (${((percent ?? 0) * 100).toFixed(0)}%)`} labelLine>
              {pieData.map((_, i) => <Cell key={i} fill={PALETTE[i % PALETTE.length]} />)}
            </Pie>
            <Tooltip formatter={v => [fmt(v as number), ""]} contentStyle={tooltipStyle} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
          </PieChart>
        </ResponsiveContainer>
      )
    }

    if (built.chartType === "line") {
      return (
        <ResponsiveContainer width="100%" height={360}>
          <LineChart data={data} margin={{ top: 16, right: 16, left: 4, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
            <XAxis dataKey="__x" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
            <YAxis tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
            <Tooltip formatter={(v, n) => [fmt(v as number), n as string]} contentStyle={tooltipStyle} />
            {groups
              ? <>{groups.map((g, i) => <Line key={g} type="monotone" dataKey={g} stroke={PALETTE[i % PALETTE.length]} dot={false} strokeWidth={2} />)}<Legend wrapperStyle={{ fontSize: 12 }} /></>
              : <Line type="monotone" dataKey="valor" name={mlabel} stroke={PALETTE[0]} dot={false} strokeWidth={2} />
            }
          </LineChart>
        </ResponsiveContainer>
      )
    }

    if (built.chartType === "area") {
      return (
        <ResponsiveContainer width="100%" height={360}>
          <AreaChart data={data} margin={{ top: 16, right: 16, left: 4, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
            <XAxis dataKey="__x" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
            <YAxis tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
            <Tooltip formatter={(v, n) => [fmt(v as number), n as string]} contentStyle={tooltipStyle} />
            {groups
              ? <>{groups.map((g, i) => <Area key={g} type="monotone" dataKey={g} stroke={PALETTE[i % PALETTE.length]} fill={PALETTE[i % PALETTE.length]} fillOpacity={0.2} dot={false} strokeWidth={2} />)}<Legend wrapperStyle={{ fontSize: 12 }} /></>
              : <Area type="monotone" dataKey="valor" name={mlabel} stroke={PALETTE[0]} fill={PALETTE[0]} fillOpacity={0.2} dot={false} strokeWidth={2} />
            }
          </AreaChart>
        </ResponsiveContainer>
      )
    }

    // bar-v / bar-h
    if (groups) {
      return (
        <ResponsiveContainer width="100%" height={360}>
          <BarChart data={data} layout={isH ? "vertical" : "horizontal"} margin={{ top: 16, right: 16, left: isH ? 90 : 4, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" vertical={isH} horizontal={!isH} />
            {isH ? <><XAxis type="number" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} /><YAxis type="category" dataKey="__x" tick={{ fontSize: 11 }} width={90} axisLine={false} tickLine={false} /></>
                 : <><XAxis dataKey="__x" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} /><YAxis tick={{ fontSize: 11 }} axisLine={false} tickLine={false} /></>}
            <Tooltip formatter={(v, n) => [fmt(v as number), n as string]} contentStyle={tooltipStyle} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            {groups.map((g, i) => (
              <Bar key={g} dataKey={g} fill={PALETTE[i % PALETTE.length]}
                stackId={built.style === "stacked" ? "s" : undefined}
                radius={isH ? [0, 3, 3, 0] : [3, 3, 0, 0]} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      )
    }

    return (
      <ResponsiveContainer width="100%" height={360}>
        <BarChart data={data} layout={isH ? "vertical" : "horizontal"} margin={{ top: 16, right: isH ? 16 : 8, left: isH ? 110 : 4, bottom: 4 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" vertical={isH} horizontal={!isH} />
          {isH ? <><XAxis type="number" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} /><YAxis type="category" dataKey="__x" tick={{ fontSize: 11 }} width={110} axisLine={false} tickLine={false} /></>
               : <><XAxis dataKey="__x" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} /><YAxis tick={{ fontSize: 11 }} axisLine={false} tickLine={false} /></>}
          <Tooltip formatter={v => [fmt(v as number), mlabel]} contentStyle={tooltipStyle} />
          <Bar dataKey="valor" radius={isH ? [0, 4, 4, 0] : [4, 4, 0, 0]}>
            <LabelList dataKey="valor" position={isH ? "right" : "top"} formatter={(v: unknown) => fmt(v as number)}
              style={{ fontSize: 10, fill: "#6b7280", fontWeight: 600 }} />
            {data.map((_, i) => <Cell key={i} fill={PALETTE[i % PALETTE.length]} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    )
  }

  return (
    <div className="space-y-6">
      <div className="bg-white rounded-xl border border-gray-200 p-6 space-y-5">

        {/* seletor de tipo */}
        <div>
          <p className="text-xs font-medium text-gray-500 uppercase tracking-widest mb-3">Tipo de gráfico</p>
          <div className="flex flex-wrap gap-2">
            {CHART_TYPES.map(ct => (
              <button key={ct.id} onClick={() => setCfg(p => ({ ...p, chartType: ct.id }))}
                className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium border transition-colors cursor-pointer ${
                  cfg.chartType === ct.id
                    ? "bg-indigo-600 text-white border-indigo-600"
                    : "bg-white text-gray-600 border-gray-200 hover:border-indigo-400 hover:text-indigo-600"
                }`}>
                <span className="font-mono text-base leading-none">{ct.icon}</span>
                {ct.label}
              </button>
            ))}
          </div>
        </div>

        {/* campos de configuração */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="flex flex-col gap-1.5">
            <label className="text-xs font-medium text-gray-500 uppercase tracking-widest">
              {cfg.chartType === "pie" ? "Categoria" : "Eixo X"}
            </label>
            <select value={cfg.xField} onChange={e => setCfg(p => ({ ...p, xField: e.target.value }))}
              className="text-sm border border-gray-300 rounded-lg px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-indigo-400">
              {columns.map(c => <option key={c} value={c}>{c}</option>)}
            </select>
          </div>

          <div className="flex flex-col gap-1.5">
            <label className="text-xs font-medium text-gray-500 uppercase tracking-widest">Métrica</label>
            <select value={cfg.metricType} onChange={e => setCfg(p => ({ ...p, metricType: e.target.value as MetricType }))}
              className="text-sm border border-gray-300 rounded-lg px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-indigo-400">
              <option value="count">Contagem</option>
              <option value="sum">Soma</option>
              <option value="avg">Média</option>
            </select>
          </div>

          {cfg.metricType !== "count" && (
            <div className="flex flex-col gap-1.5">
              <label className="text-xs font-medium text-gray-500 uppercase tracking-widest">Coluna de valor</label>
              <select value={cfg.valueField} onChange={e => setCfg(p => ({ ...p, valueField: e.target.value }))}
                className="text-sm border border-gray-300 rounded-lg px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-indigo-400">
                {numericCols.length > 0
                  ? numericCols.map(c => <option key={c} value={c}>{c}</option>)
                  : <option value="">Nenhuma coluna numérica</option>}
              </select>
            </div>
          )}

          {cfg.chartType !== "pie" && (
            <div className="flex flex-col gap-1.5">
              <label className="text-xs font-medium text-gray-500 uppercase tracking-widest">Agrupar por</label>
              <select value={cfg.groupField} onChange={e => setCfg(p => ({ ...p, groupField: e.target.value }))}
                className="text-sm border border-gray-300 rounded-lg px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-indigo-400">
                <option value="">(sem agrupamento)</option>
                {columns.filter(c => c !== cfg.xField).map(c => <option key={c} value={c}>{c}</option>)}
              </select>
            </div>
          )}
        </div>

        {/* estilo agrupado/empilhado — só para barras com agrupamento */}
        {cfg.chartType.startsWith("bar") && cfg.groupField && (
          <div className="flex items-center gap-2">
            <span className="text-xs font-medium text-gray-500 uppercase tracking-widest mr-1">Estilo</span>
            {(["grouped", "stacked"] as ChartStyle[]).map(s => (
              <button key={s} onClick={() => setCfg(p => ({ ...p, style: s }))}
                className={`px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors cursor-pointer ${
                  cfg.style === s ? "bg-indigo-600 text-white border-indigo-600" : "text-gray-600 border-gray-200 hover:border-indigo-400"
                }`}>
                {s === "grouped" ? "Agrupadas" : "Empilhadas"}
              </button>
            ))}
          </div>
        )}

        <button
          onClick={() => setBuilt({ ...cfg })}
          disabled={!cfg.xField || (cfg.metricType !== "count" && !cfg.valueField)}
          className="bg-indigo-600 hover:bg-indigo-700 disabled:opacity-40 text-white text-sm font-medium px-5 py-2.5 rounded-lg transition-colors cursor-pointer">
          Gerar gráfico
        </button>
      </div>

      {result && built && (
        <div className="bg-white rounded-xl border border-gray-200 p-6">
          <h3 className="text-sm font-semibold text-gray-800 mb-5">
            {labelMetric(built.metricType, built.valueField)} por {built.xField}
            {built.groupField && built.chartType !== "pie" ? ` · agrupado por ${built.groupField}` : ""}
          </h3>
          {renderChart()}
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

const TOOLTIP_STYLE = { borderRadius: 10, border: "none", boxShadow: "0 4px 20px #0002", fontSize: 12 }

function AbaIA({ status, resultado, erroMsg }: { status: IaStatus; resultado: IaResultado | null; erroMsg: string; rows: CsvRow[] }) {
  if (status === "idle") {
    return (
      <div className="flex flex-col items-center justify-center py-24 gap-4 text-center">
        <div className="w-16 h-16 rounded-2xl bg-indigo-50 flex items-center justify-center">
          <svg className="w-8 h-8 text-indigo-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M9.813 15.904L9 18.75l-.813-2.846a4.5 4.5 0 00-3.09-3.09L2.25 12l2.846-.813a4.5 4.5 0 003.09-3.09L9 5.25l.813 2.846a4.5 4.5 0 003.09 3.09L15.75 12l-2.846.813a4.5 4.5 0 00-3.09 3.09z" />
          </svg>
        </div>
        <div>
          <p className="text-base font-semibold text-gray-700">Inteligência artificial pronta</p>
          <p className="text-sm text-gray-400 mt-1">Importe um CSV para o sistema aprender com seus dados e gerar previsões.</p>
        </div>
      </div>
    )
  }

  if (status === "loading") {
    return (
      <div className="flex flex-col items-center justify-center py-24 gap-5 text-center">
        <div className="relative w-16 h-16">
          <div className="absolute inset-0 rounded-full border-4 border-indigo-100" />
          <div className="absolute inset-0 rounded-full border-4 border-indigo-500 border-t-transparent animate-spin" />
          <div className="absolute inset-3 rounded-full bg-indigo-50 flex items-center justify-center">
            <svg className="w-5 h-5 text-indigo-500" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M9.813 15.904L9 18.75l-.813-2.846a4.5 4.5 0 00-3.09-3.09L2.25 12l2.846-.813a4.5 4.5 0 003.09-3.09L9 5.25l.813 2.846a4.5 4.5 0 003.09 3.09L15.75 12l-2.846.813a4.5 4.5 0 00-3.09 3.09z" />
            </svg>
          </div>
        </div>
        <div>
          <p className="text-base font-semibold text-gray-700">O sistema está aprendendo com seus dados…</p>
          <p className="text-sm text-gray-400 mt-1">Isso pode levar alguns segundos. Não feche a página.</p>
        </div>
        <div className="flex gap-6 text-xs text-gray-400">
          {["Lendo o arquivo", "Identificando padrões", "Gerando previsões"].map((step, i) => (
            <div key={step} className="flex items-center gap-1.5">
              <div className="w-1.5 h-1.5 rounded-full bg-indigo-400 animate-pulse" style={{ animationDelay: `${i * 300}ms` }} />
              {step}
            </div>
          ))}
        </div>
      </div>
    )
  }

  if (status === "erro") {
    return (
      <div className="max-w-lg mx-auto py-16 text-center space-y-4">
        <div className="w-14 h-14 rounded-2xl bg-red-50 flex items-center justify-center mx-auto">
          <svg className="w-7 h-7 text-red-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v3.75m9-.75a9 9 0 11-18 0 9 9 0 0118 0zm-9 3.75h.008v.008H12v-.008z" />
          </svg>
        </div>
        <div>
          <p className="text-base font-semibold text-gray-800">Não foi possível analisar este arquivo</p>
          <p className="text-sm text-gray-500 mt-1">
            O sistema precisa de pelo menos 40 registros e de colunas com números ou valores sim/não para gerar previsões.
          </p>
        </div>
        <details className="text-left bg-red-50 border border-red-100 rounded-xl p-4 cursor-pointer">
          <summary className="text-xs text-red-600 font-medium select-none">Ver detalhe do problema</summary>
          <p className="text-xs text-red-500 mt-2 break-all">{erroMsg}</p>
        </details>
      </div>
    )
  }

  if (status === "done" && resultado) {
    const { regressao, classificacao, features_usadas, linhas_treino, linhas_teste } = resultado
    const hasReg = Object.keys(regressao).length > 0
    const hasCls = Object.keys(classificacao).length > 0
    const totalRegistros = linhas_treino + linhas_teste

    const qualReg = (r2: number) =>
      r2 >= 0.7 ? { label: "Alta confiança",    tag: "bg-emerald-100 text-emerald-700", bar: "#10b981", borda: "border-emerald-200", fundo: "bg-emerald-50" }
      : r2 >= 0.4 ? { label: "Confiança média", tag: "bg-amber-100 text-amber-700",    bar: "#f59e0b", borda: "border-amber-200",   fundo: "bg-amber-50"   }
      :             { label: "Use com cautela",  tag: "bg-gray-100 text-gray-600",      bar: "#9ca3af", borda: "border-gray-200",    fundo: "bg-gray-50"    }

    const qualCls = (auc: number) =>
      auc >= 0.8 ? { label: "Alta confiança",    tag: "bg-emerald-100 text-emerald-700", bar: "#10b981", borda: "border-emerald-200", fundo: "bg-emerald-50" }
      : auc >= 0.6 ? { label: "Confiança média", tag: "bg-amber-100 text-amber-700",    bar: "#f59e0b", borda: "border-amber-200",   fundo: "bg-amber-50"   }
      :              { label: "Use com cautela",  tag: "bg-gray-100 text-gray-600",      bar: "#9ca3af", borda: "border-gray-200",    fundo: "bg-gray-50"    }

    const fmtN = (v: number) => v.toLocaleString("pt-BR", { maximumFractionDigits: 2 })

    return (
      <div className="space-y-10">

        {/* ── Banner ── */}
        <div className="bg-gradient-to-br from-indigo-600 to-indigo-700 rounded-2xl p-7 text-white">
          <div className="flex flex-col sm:flex-row sm:items-center gap-5 mb-6">
            <div className="w-12 h-12 rounded-xl bg-white/15 flex items-center justify-center shrink-0">
              <svg className="w-6 h-6 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M9.813 15.904L9 18.75l-.813-2.846a4.5 4.5 0 00-3.09-3.09L2.25 12l2.846-.813a4.5 4.5 0 003.09-3.09L9 5.25l.813 2.846a4.5 4.5 0 003.09 3.09L15.75 12l-2.846.813a4.5 4.5 0 00-3.09 3.09z" />
              </svg>
            </div>
            <div>
              <h2 className="text-lg font-bold">Análise concluída — previsões geradas</h2>
              <p className="text-indigo-200 text-sm mt-0.5">
                O sistema estudou <strong className="text-white">{totalRegistros.toLocaleString("pt-BR")} registros</strong> e produziu{" "}
                <strong className="text-white">{Object.keys(regressao).length + Object.keys(classificacao).length} previsões</strong> sobre seus dados.
              </p>
            </div>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            {[
              { label: "Total de registros",        value: totalRegistros.toLocaleString("pt-BR") },
              { label: "Usados no aprendizado",     value: linhas_treino.toLocaleString("pt-BR")  },
              { label: "Usados na validação",       value: linhas_teste.toLocaleString("pt-BR")   },
              { label: "Colunas analisadas",        value: String(features_usadas.length)          },
            ].map(({ label, value }) => (
              <div key={label} className="bg-white/10 rounded-xl px-4 py-3">
                <p className="text-indigo-200 text-[11px] uppercase tracking-wide">{label}</p>
                <p className="text-xl font-bold mt-0.5">{value}</p>
              </div>
            ))}
          </div>
        </div>

        {/* ── Previsões numéricas ── */}
        {hasReg && (
          <section>
            <div className="mb-5">
              <h2 className="text-base font-bold text-gray-900">Previsões de valores numéricos</h2>
              <p className="text-sm text-gray-500 mt-0.5">
                O sistema estimou o valor de cada campo abaixo para todos os {totalRegistros.toLocaleString("pt-BR")} registros do arquivo.
              </p>
            </div>
            <div className="space-y-5">
              {Object.entries(regressao).map(([col, m]) => {
                const q = qualReg(m.R2)
                const confPct = Math.max(0, Math.min(100, Math.round(m.R2 * 100)))
                const descConf = confPct >= 70
                  ? "O sistema acerta com consistência — pode usar para tomar decisões."
                  : confPct >= 40
                  ? "Acertos razoáveis — bom como referência, confirme casos importantes."
                  : "Padrão muito variável — use como estimativa inicial apenas."
                return (
                  <div key={col} className={`bg-white rounded-2xl border-2 ${q.borda} overflow-hidden`}>
                    {/* cabeçalho */}
                    <div className={`${q.fundo} px-6 py-4 flex flex-wrap items-center justify-between gap-3`}>
                      <div>
                        <p className="text-[11px] text-gray-400 uppercase tracking-wide font-medium">Campo previsto</p>
                        <p className="text-lg font-bold text-gray-800">{col}</p>
                      </div>
                      <span className={`px-3 py-1 rounded-full text-xs font-semibold ${q.tag}`}>{q.label}</span>
                    </div>

                    {/* corpo: stats + gráfico */}
                    <div className="grid grid-cols-1 md:grid-cols-[220px_1fr] divide-y md:divide-y-0 md:divide-x divide-gray-100">

                      {/* stats */}
                      <div className="p-5 space-y-4">
                        <div>
                          <p className="text-xs text-gray-400 mb-1">Valor médio estimado</p>
                          <p className="text-3xl font-bold text-gray-900">{fmtN(m.media_prevista)}</p>
                        </div>
                        <div className="grid grid-cols-2 gap-3">
                          <div className="bg-gray-50 rounded-xl p-3">
                            <p className="text-[11px] text-gray-400">Mínimo previsto</p>
                            <p className="text-sm font-bold text-gray-700 mt-0.5">{fmtN(m.min_previsto)}</p>
                          </div>
                          <div className="bg-gray-50 rounded-xl p-3">
                            <p className="text-[11px] text-gray-400">Máximo previsto</p>
                            <p className="text-sm font-bold text-gray-700 mt-0.5">{fmtN(m.max_previsto)}</p>
                          </div>
                        </div>
                        <div className="space-y-1.5">
                          <div className="flex justify-between text-xs">
                            <span className="text-gray-500">Nível de acerto</span>
                            <span className="font-bold text-gray-700">{confPct}%</span>
                          </div>
                          <div className="h-2 rounded-full bg-gray-100 overflow-hidden">
                            <div className="h-full rounded-full" style={{ width: `${confPct}%`, backgroundColor: q.bar }} />
                          </div>
                          <p className="text-[11px] text-gray-400">{descConf}</p>
                        </div>
                        <div className="bg-gray-50 rounded-xl p-3 text-xs text-gray-500">
                          Margem de erro média: <strong className="text-gray-800">±{fmtN(m.MAE)}</strong>
                        </div>
                      </div>

                      {/* gráfico: distribuição das previsões */}
                      <div className="p-5">
                        <p className="text-xs font-semibold text-gray-500 mb-3 uppercase tracking-wide">
                          Como os valores previstos se distribuem ({m.total_registros.toLocaleString("pt-BR")} registros)
                        </p>
                        {m.distribuicao.length > 0 ? (
                          <ResponsiveContainer width="100%" height={200}>
                            <BarChart data={m.distribuicao} margin={{ top: 4, right: 8, left: 0, bottom: 4 }}>
                              <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" vertical={false} />
                              <XAxis dataKey="faixa" tick={{ fontSize: 10 }} axisLine={false} tickLine={false} />
                              <YAxis tick={{ fontSize: 10 }} axisLine={false} tickLine={false} />
                              <Tooltip
                                formatter={(v) => [(v as number).toLocaleString("pt-BR"), "registros"]}
                                contentStyle={TOOLTIP_STYLE}
                              />
                              <Bar dataKey="total" radius={[5, 5, 0, 0]} fill={q.bar}>
                                <LabelList dataKey="total" position="top" style={{ fontSize: 10, fill: "#6b7280", fontWeight: 600 }} />
                              </Bar>
                            </BarChart>
                          </ResponsiveContainer>
                        ) : (
                          <p className="text-sm text-gray-400 py-10 text-center">Sem dados suficientes para o gráfico.</p>
                        )}

                        {/* comparativo real vs previsto */}
                        {m.comparativo.length > 0 && (
                          <>
                            <p className="text-xs font-semibold text-gray-500 mt-5 mb-3 uppercase tracking-wide">
                              Real vs. estimado — amostra de {m.comparativo.length} registros de validação
                            </p>
                            <ResponsiveContainer width="100%" height={160}>
                              <LineChart data={m.comparativo} margin={{ top: 4, right: 8, left: 0, bottom: 4 }}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
                                <XAxis hide />
                                <YAxis tick={{ fontSize: 10 }} axisLine={false} tickLine={false} />
                                <Tooltip
                                  formatter={(v, name) => [fmtN(v as number), name === "real" ? "Valor real" : "Estimativa da IA"]}
                                  contentStyle={TOOLTIP_STYLE}
                                />
                                <Legend formatter={(v: string) => v === "real" ? "Valor real" : "Estimativa da IA"} wrapperStyle={{ fontSize: 11 }} />
                                <Line type="monotone" dataKey="real"     stroke="#6b7280" dot={false} strokeWidth={1.5} />
                                <Line type="monotone" dataKey="previsto" stroke={q.bar}   dot={false} strokeWidth={2} strokeDasharray="4 2" />
                              </LineChart>
                            </ResponsiveContainer>
                          </>
                        )}
                      </div>
                    </div>
                  </div>
                )
              })}
            </div>
          </section>
        )}

        {/* ── Detecção de eventos ── */}
        {hasCls && (
          <section>
            <div className="mb-5">
              <h2 className="text-base font-bold text-gray-900">Detecção de eventos sim/não</h2>
              <p className="text-sm text-gray-500 mt-0.5">
                Para cada campo abaixo, o sistema identificou quantos registros tendem a ter o valor "sim" (1).
              </p>
            </div>
            <div className="space-y-5">
              {Object.entries(classificacao).map(([col, m]) => {
                const q = qualCls(m.AUC_ROC)
                const acertos = Math.min(10, Math.max(0, Math.round(m.recall * 10)))
                const descAcertos = acertos >= 8 ? "Detecção excelente — quase todos os casos são identificados antecipadamente."
                  : acertos >= 6 ? "Detecção boa — a maioria dos eventos será sinalizada antes de acontecer."
                  : acertos >= 4 ? "Detecção moderada — combine com outras informações para decisões importantes."
                  : "Padrão difícil de detectar — use como indicativo, não como certeza."
                const pieData = [
                  { name: "Evento esperado (sim)", value: m.positivos,  fill: q.bar    },
                  { name: "Não ocorre (não)",      value: m.negativos,  fill: "#e5e7eb" },
                ]
                return (
                  <div key={col} className={`bg-white rounded-2xl border-2 ${q.borda} overflow-hidden`}>
                    {/* cabeçalho */}
                    <div className={`${q.fundo} px-6 py-4 flex flex-wrap items-center justify-between gap-3`}>
                      <div>
                        <p className="text-[11px] text-gray-400 uppercase tracking-wide font-medium">Evento detectado</p>
                        <p className="text-lg font-bold text-gray-800">{col}</p>
                      </div>
                      <span className={`px-3 py-1 rounded-full text-xs font-semibold ${q.tag}`}>{q.label}</span>
                    </div>

                    {/* corpo: stats + gráfico */}
                    <div className="grid grid-cols-1 md:grid-cols-[260px_1fr] divide-y md:divide-y-0 md:divide-x divide-gray-100">

                      {/* stats */}
                      <div className="p-5 space-y-4">
                        <div>
                          <p className="text-xs text-gray-400 mb-0.5">Registros com evento esperado</p>
                          <p className="text-3xl font-bold text-gray-900">{m.positivos.toLocaleString("pt-BR")}</p>
                          <p className="text-sm text-gray-400 mt-0.5">
                            de {m.total_registros.toLocaleString("pt-BR")} no total — <strong style={{ color: q.bar }}>{m.pct_positivos}%</strong>
                          </p>
                        </div>
                        <div className="grid grid-cols-2 gap-3">
                          <div className="rounded-xl p-3" style={{ backgroundColor: `${q.bar}18` }}>
                            <p className="text-[11px] text-gray-500">Evento ocorre</p>
                            <p className="text-base font-bold mt-0.5" style={{ color: q.bar }}>{m.positivos.toLocaleString("pt-BR")}</p>
                          </div>
                          <div className="bg-gray-50 rounded-xl p-3">
                            <p className="text-[11px] text-gray-400">Não ocorre</p>
                            <p className="text-base font-bold text-gray-600 mt-0.5">{m.negativos.toLocaleString("pt-BR")}</p>
                          </div>
                        </div>
                        <div className="space-y-2">
                          <p className="text-xs font-semibold text-gray-600">
                            Capacidade de detecção antecipada
                          </p>
                          <p className="text-xs text-gray-500">
                            De cada 10 casos reais, o sistema sinaliza <strong className="text-gray-800">{acertos}</strong> com antecedência
                          </p>
                          <div className="flex gap-1">
                            {Array.from({ length: 10 }, (_, i) => (
                              <div key={i} className="flex-1 h-5 rounded-sm"
                                style={{ backgroundColor: i < acertos ? q.bar : "#e5e7eb" }} />
                            ))}
                          </div>
                          <p className="text-[11px] text-gray-400">{descAcertos}</p>
                        </div>
                      </div>

                      {/* gráfico: pizza */}
                      <div className="p-5 flex flex-col items-center justify-center">
                        <p className="text-xs font-semibold text-gray-500 mb-2 uppercase tracking-wide self-start">
                          Distribuição das previsões
                        </p>
                        <ResponsiveContainer width="100%" height={240}>
                          <PieChart>
                            <Pie
                              data={pieData}
                              dataKey="value"
                              nameKey="name"
                              cx="50%" cy="50%"
                              innerRadius={55}
                              outerRadius={95}
                              paddingAngle={3}
                              label={({ percent }) =>
                                (percent ?? 0) > 0.05 ? `${((percent ?? 0) * 100).toFixed(0)}%` : ""
                              }
                              labelLine={false}
                            >
                              {pieData.map((entry, i) => (
                                <Cell key={i} fill={entry.fill} />
                              ))}
                            </Pie>
                            <Tooltip
                              formatter={(v, name) => [(v as number).toLocaleString("pt-BR") + " registros", name as string]}
                              contentStyle={TOOLTIP_STYLE}
                            />
                            <Legend wrapperStyle={{ fontSize: 12 }} />
                          </PieChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  </div>
                )
              })}
            </div>
          </section>
        )}

        {/* ── Colunas usadas ── */}
        {features_usadas.length > 0 && (
          <section>
            <div className="mb-4">
              <h2 className="text-base font-bold text-gray-900">O que o sistema levou em conta</h2>
              <p className="text-sm text-gray-500 mt-0.5">
                Estas {features_usadas.length} colunas foram lidas pelo sistema para identificar padrões e gerar as previsões acima.
              </p>
            </div>
            <div className="bg-white rounded-xl border border-gray-200 p-5">
              <div className="flex flex-wrap gap-2">
                {features_usadas.map(f => (
                  <span key={f} className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-indigo-50 border border-indigo-100 text-indigo-700 text-xs font-medium">
                    <span className="w-1.5 h-1.5 rounded-full bg-indigo-400 shrink-0" />
                    {f}
                  </span>
                ))}
              </div>
            </div>
          </section>
        )}

        {!hasReg && !hasCls && (
          <div className="text-center py-16 space-y-3">
            <p className="text-base font-semibold text-gray-600">Nenhuma previsão gerada</p>
            <p className="text-sm text-gray-400 max-w-md mx-auto">
              O arquivo não tem colunas numéricas ou de sim/não em quantidade suficiente para o sistema aprender.
            </p>
          </div>
        )}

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
          const entry: CsvEntry = {
            id: `${Date.now()}-${Math.random().toString(36).slice(2)}`,
            name: file.name,
            uploadedAt: new Date(),
            rows: r.data,
            rowCount: r.data.length,
            rawText,
            hasIaCols: true,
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
          treinarModelo(file)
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
    if (entry.rawText) {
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
  const csvType         = useMemo(() => detectCsvType(rows),            [rows])
  // gráficos genéricos: até 6 colunas categóricas e 4 numéricas (exclui IDs e colunas por tipo de CSV)
  const isIdCol = (col: string) => /^id[_\W]|[_\W]id$/i.test(col) || /^id$/i.test(col)
  const excludedCols = useMemo(() => new Set((CSV_TYPE_CONFIG[csvType]?.excludeCols ?? []).map(c => c.toLowerCase())), [csvType])
  const catCharts       = useMemo(() =>
    schema.categorical.filter(col => !isIdCol(col) && !excludedCols.has(col.toLowerCase())).slice(0, 6).map(col => ({ col, data: freqChart(rows, col) })),
    [rows, schema, excludedCols])
  const numHistograms   = useMemo(() =>
    schema.numeric.filter(col => !isIdCol(col) && !excludedCols.has(col.toLowerCase())).slice(0, 4).map(col => ({ col, data: numericHistogram(rows, col) })).filter(x => x.data.length > 1),
    [rows, schema, excludedCols])
  const binaryCards     = useMemo(() =>
    schema.binary.map(col => ({ col, data: binaryBreakdown(rows, col) })).filter(x => x.data),
    [rows, schema])
  const dateCharts      = useMemo(() => {
    if (!schema.dates.length) return []
    const dateCol = schema.dates[0]
    const valueCol = schema.numeric[0]
    return [{ dateCol, valueCol, data: sazonalidadeAuto(rows, dateCol, valueCol) }]
  }, [rows, schema])
  const colCounts       = useMemo(() => getColumnCounts(rows),           [rows])
  const hasIspCols      = useMemo(() =>
    rows.length > 0 && REQUIRED_IA_COLS.every(c => c in rows[0]),
    [rows])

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
              <p className="text-sm text-gray-400 mt-1">Qualquer CSV — os gráficos são gerados automaticamente pelas colunas</p>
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
            {/* KPIs gerais — sempre visíveis */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
              <KpiCard label="Total de Registros"   value={rows.length.toLocaleString("pt-BR")} />
              <KpiCard label="Total de Colunas"      value={schema.all.length.toString()} />
              <KpiCard label="Colunas Numéricas"     value={schema.numeric.length.toString()}
                sub={schema.numeric.slice(0, 3).join(", ") || "—"} />
              <KpiCard label="Colunas Categóricas"   value={schema.categorical.length.toString()}
                sub={schema.categorical.slice(0, 3).join(", ") || "—"} />
            </div>

            {/* KPIs ISP — apenas se o CSV tiver colunas ISP */}
            {hasIspCols && kpis && (
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
                <KpiCard label="Total de Faturas" value={kpis.n.toLocaleString("pt-BR")} />
                <KpiCard label="Valor Faturado"   value={brl(kpis.valorFaturado)} />
                <KpiCard label="Valor Pago"       value={brl(kpis.valorPago)} />
                <KpiCard label="Taxa de Atraso"   value={pct(kpis.nAtrasou / kpis.n)}   sub={`${kpis.nAtrasou} clientes`} />
                <KpiCard label="Cancelamentos"    value={pct(kpis.nCancelou / kpis.n)}  sub={`${kpis.nCancelou} clientes`} />
                <KpiCard label="Bloqueios"        value={pct(kpis.nBloqueado / kpis.n)} sub={`${kpis.nBloqueado} clientes`} />
              </div>
            )}

            {/* colunas do arquivo */}
            <div>
              <p className="text-xs font-semibold text-gray-400 uppercase tracking-widest mb-3">Colunas do arquivo</p>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
                {colCounts.map(({ col, count }) => <ColumnCard key={col} col={col} count={count} />)}
              </div>
            </div>

            {/* gráficos categóricos */}
            {catCharts.length > 0 && (
              <>
                <p className="text-xs font-semibold text-gray-400 uppercase tracking-widest mt-2">Distribuição Categórica</p>
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  {catCharts.map(({ col, data }) => (
                    <div key={col} className="bg-white rounded-xl border border-gray-200 p-5">
                      <h2 className="text-sm font-semibold text-gray-800 mb-5">{col}</h2>
                      <ResponsiveContainer width="100%" height={220}>
                        <BarChart data={data} margin={{ top: 8, right: 8, left: 4, bottom: 4 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
                          <XAxis dataKey="valor" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                          <YAxis tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                          <Tooltip contentStyle={{ borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }} />
                          <Bar dataKey="total" radius={[4, 4, 0, 0]}>
                            <LabelList dataKey="total" position="top" style={{ fontSize: 10, fill: "#6b7280", fontWeight: 600 }} />
                            {data.map((_, i) => <Cell key={i} fill={PALETTE[i % PALETTE.length]} />)}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  ))}
                </div>
              </>
            )}

            {/* histogramas numéricos */}
            {numHistograms.length > 0 && !CSV_TYPE_CONFIG[csvType]?.hideNumHistograms && (
              <>
                <p className="text-xs font-semibold text-gray-400 uppercase tracking-widest mt-2">Distribuição Numérica</p>
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  {numHistograms.map(({ col, data }) => (
                    <div key={col} className="bg-white rounded-xl border border-gray-200 p-5">
                      <h2 className="text-sm font-semibold text-gray-800 mb-5">{col}</h2>
                      <ResponsiveContainer width="100%" height={220}>
                        <BarChart data={data} margin={{ top: 8, right: 8, left: 4, bottom: 4 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
                          <XAxis dataKey="faixa" tick={{ fontSize: 10 }} axisLine={false} tickLine={false} />
                          <YAxis tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                          <Tooltip formatter={v => [v, "registros"]} contentStyle={{ borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }} />
                          <Bar dataKey="total" fill="#4f46e5" radius={[4, 4, 0, 0]}>
                            <LabelList dataKey="total" position="top" style={{ fontSize: 10, fill: "#6b7280", fontWeight: 600 }} />
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  ))}
                </div>
              </>
            )}

            {/* colunas binárias */}
            {binaryCards.length > 0 && (
              <>
                <p className="text-xs font-semibold text-gray-400 uppercase tracking-widest mt-2">Colunas Binárias</p>
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
                  {binaryCards.map(({ col, data }) => data && (
                    <div key={col} className="bg-white rounded-xl border border-gray-200 p-5">
                      <h2 className="text-sm font-semibold text-gray-800 mb-4">{col}</h2>
                      <div className="flex gap-3">
                        {data.map((d, i) => (
                          <div key={d.label} className="flex-1 rounded-lg p-3 text-center"
                            style={{ backgroundColor: `${PALETTE[i]}20`, border: `1px solid ${PALETTE[i]}40` }}>
                            <p className="text-2xl font-bold" style={{ color: PALETTE[i] }}>{d.pct}%</p>
                            <p className="text-xs text-gray-500 mt-1">{d.label}</p>
                            <p className="text-[11px] text-gray-400">{d.count.toLocaleString("pt-BR")} registros</p>
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              </>
            )}

            {/* séries temporais */}
            {dateCharts.length > 0 && !CSV_TYPE_CONFIG[csvType]?.hideDateCharts && (
              <>
                <p className="text-xs font-semibold text-gray-400 uppercase tracking-widest mt-2">Séries Temporais</p>
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  {dateCharts.map(({ dateCol, valueCol, data }) => (
                    <div key={dateCol} className="bg-white rounded-xl border border-gray-200 p-5">
                      <h2 className="text-sm font-semibold text-gray-800 mb-5">
                        {valueCol ? `${valueCol} por ${dateCol}` : `Volume por ${dateCol}`}
                      </h2>
                      <ResponsiveContainer width="100%" height={220}>
                        <BarChart data={data} margin={{ top: 8, right: 8, left: 4, bottom: 4 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#f3f4f6" />
                          <XAxis dataKey="mes" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                          <YAxis tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
                          <Tooltip contentStyle={{ borderRadius: 8, border: "none", boxShadow: "0 4px 20px #0001" }} />
                          <Bar dataKey={valueCol ? "media" : "total"} radius={[4, 4, 0, 0]}>
                            {data.map((_, i) => <Cell key={i} fill={PALETTE[i % PALETTE.length]} />)}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  ))}
                </div>
              </>
            )}

            {/* fallback: CSV sem colunas identificáveis */}
            {catCharts.length === 0 && numHistograms.length === 0 && binaryCards.length === 0 && dateCharts.length === 0 && (
              <div className="text-center py-16 bg-white rounded-2xl border border-gray-200">
                <p className="font-medium text-gray-700">Nenhum gráfico gerado automaticamente</p>
                <p className="text-sm text-gray-400 mt-1">
                  Este CSV não possui colunas categóricas, numéricas ou de data identificáveis.<br />
                  Use a aba <strong>Criar Gráfico</strong> para configurar visualizações manualmente.
                </p>
              </div>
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
