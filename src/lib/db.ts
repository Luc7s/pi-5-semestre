import Database from "better-sqlite3"
import path from "path"

const DB_PATH = path.join(
  process.cwd(),
  process.env.SQLITE_HISTORICO_PATH ?? "isp_historico.db"
)

let _db: ReturnType<typeof Database> | null = null

function getDb() {
  if (_db) return _db
  _db = new Database(DB_PATH)
  _db.pragma("journal_mode = WAL")
  _db.exec(`
    CREATE TABLE IF NOT EXISTS csv_files (
      id           TEXT PRIMARY KEY,
      name         TEXT NOT NULL,
      uploaded_at  TEXT NOT NULL,
      row_count    INTEGER NOT NULL,
      raw_text     TEXT NOT NULL,
      has_ia_cols  INTEGER NOT NULL,
      saved_offline INTEGER NOT NULL DEFAULT 1,
      created_at   TEXT NOT NULL DEFAULT (datetime('now'))
    )
  `)
  return _db
}

export interface DbCsvFile {
  id: string
  name: string
  uploaded_at: string
  row_count: number
  raw_text: string
  has_ia_cols: number
  saved_offline: number
  created_at: string
}

export function listCsvFiles(): DbCsvFile[] {
  return getDb()
    .prepare("SELECT * FROM csv_files ORDER BY uploaded_at DESC")
    .all() as DbCsvFile[]
}

export function upsertCsvFile(entry: {
  id: string
  name: string
  uploadedAt: string
  rowCount: number
  rawText: string
  hasIaCols: boolean
  savedOffline: boolean
}) {
  getDb()
    .prepare(`
      INSERT INTO csv_files (id, name, uploaded_at, row_count, raw_text, has_ia_cols, saved_offline)
      VALUES (@id, @name, @uploadedAt, @rowCount, @rawText, @hasIaCols, @savedOffline)
      ON CONFLICT(id) DO UPDATE SET
        name          = excluded.name,
        uploaded_at   = excluded.uploaded_at,
        row_count     = excluded.row_count,
        raw_text      = excluded.raw_text,
        has_ia_cols   = excluded.has_ia_cols,
        saved_offline = excluded.saved_offline
    `)
    .run({
      id: entry.id,
      name: entry.name,
      uploadedAt: entry.uploadedAt,
      rowCount: entry.rowCount,
      rawText: entry.rawText,
      hasIaCols: entry.hasIaCols ? 1 : 0,
      savedOffline: entry.savedOffline ? 1 : 0,
    })
}

export function deleteCsvFile(id: string) {
  getDb().prepare("DELETE FROM csv_files WHERE id = ?").run(id)
}
