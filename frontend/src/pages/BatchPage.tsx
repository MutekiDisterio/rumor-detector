import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { api } from '../api/client'
import { MODEL_LABELS, MODELS } from '../api/models'
import type { AnalysisResponse, ModelName } from '../api/types'
import { ErrorBox } from '../components/ErrorBox'

/** Експорт результатів у CSV / Export results to CSV */
function downloadCsv(rows: AnalysisResponse[]) {
  const escape = (s: string) => `"${s.replace(/"/g, '""')}"`
  const lines = ['text,model,probability,label', ...rows.map((r) => {
    const res = r.results[0]
    return [escape(r.text), res.model, res.probability, res.label].join(',')
  })]
  const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = 'rumor-results.csv'
  a.click()
}

export function BatchPage() {
  const [file, setFile] = useState<File | null>(null)
  const [model, setModel] = useState<ModelName>('tfidf_logreg')
  const mutation = useMutation({ mutationFn: () => api.batch(file!, model) })

  return (
    <section>
      <h1>Пакетний аналіз</h1>
      <p className="muted">CSV з колонкою <code>text</code> або просто один текст на рядок (до 100 рядків).</p>

      <div className="row">
        <input type="file" accept=".csv,.txt" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        <select value={model} onChange={(e) => setModel(e.target.value as ModelName)}>
          {MODELS.map((m) => <option key={m} value={m}>{MODEL_LABELS[m]}</option>)}
        </select>
        <button disabled={!file || mutation.isPending} onClick={() => mutation.mutate()}>
          {mutation.isPending ? 'Обробка…' : 'Аналізувати'}
        </button>
        {mutation.data && <button onClick={() => downloadCsv(mutation.data)}>Експорт CSV</button>}
      </div>

      <ErrorBox error={mutation.error} />

      {mutation.data && (
        <table className="table">
          <thead><tr><th>Текст</th><th>Ймовірність</th><th>Мітка</th></tr></thead>
          <tbody>
            {mutation.data.map((r) => {
              const res = r.results[0]
              return (
                <tr key={r.id}>
                  <td>{r.text}</td>
                  <td>{Math.round(res.probability * 100)}%</td>
                  <td className={res.label === 'Rumor' ? 'text-rumor' : 'text-news'}>
                    {res.label === 'Rumor' ? 'чутка' : 'новина'}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      )}
    </section>
  )
}
