export function ErrorBox({ error }: { error: unknown }) {
  if (!error) return null
  return <div className="error">⚠️ {error instanceof Error ? error.message : String(error)}</div>
}
