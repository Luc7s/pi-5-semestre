import { listCsvFiles, upsertCsvFile, DbCsvFile } from "@/lib/db"

export async function GET() {
  const rows = listCsvFiles()
  const entries = rows.map((r: DbCsvFile) => ({
    id:           r.id,
    name:         r.name,
    uploadedAt:   r.uploaded_at,
    rowCount:     r.row_count,
    rawText:      r.raw_text,
    hasIaCols:    r.has_ia_cols === 1,
    savedOffline: r.saved_offline === 1,
  }))
  return Response.json(entries)
}

export async function POST(request: Request) {
  const body = await request.json()
  upsertCsvFile({
    id:           body.id,
    name:         body.name,
    uploadedAt:   body.uploadedAt,
    rowCount:     body.rowCount,
    rawText:      body.rawText,
    hasIaCols:    body.hasIaCols,
    savedOffline: body.savedOffline,
  })
  return Response.json({ ok: true })
}
