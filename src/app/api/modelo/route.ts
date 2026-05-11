import { spawn } from "child_process"
import { writeFile, unlink } from "fs/promises"
import { tmpdir } from "os"
import { join } from "path"

const PYTHON = process.env.PYTHON_PATH ?? "python"

export async function POST(request: Request) {
  const formData = await request.formData()
  const file = formData.get("csv") as File | null

  if (!file) {
    return Response.json({ erro: "Arquivo CSV não enviado" }, { status: 400 })
  }

  const buffer = Buffer.from(await file.arrayBuffer())
  const tmpPath = join(tmpdir(), `isp_${Date.now()}.csv`)

  try {
    await writeFile(tmpPath, buffer)

    const saida = await new Promise<string>((resolve, reject) => {
      const proc = spawn(
        PYTHON,
        ["modelo_isp.py", "--csv", tmpPath, "--json"],
        { cwd: process.cwd() }
      )

      let stdout = ""
      let stderr = ""
      proc.stdout.on("data", (chunk: Buffer) => { stdout += chunk.toString() })
      proc.stderr.on("data", (chunk: Buffer) => { stderr += chunk.toString() })
      proc.on("close", (code) => {
        if (code === 0) resolve(stdout.trim())
        else reject(new Error(stderr || stdout))
      })
    })

    return Response.json(JSON.parse(saida))
  } catch (e) {
    return Response.json({ erro: String(e) }, { status: 500 })
  } finally {
    await unlink(tmpPath).catch(() => {})
  }
}
