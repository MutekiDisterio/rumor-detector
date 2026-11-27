import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api } from '../api/client'
import { MODEL_LABELS } from '../api/models'
import type { ModelName } from '../api/types'
import { useAuth } from '../auth/AuthContext'
import { ErrorBox } from '../components/ErrorBox'
import { ResultCard } from '../components/ResultCard'

const modelLabel = (m: string) => MODEL_LABELS[m as ModelName] ?? m

/** Особиста історія перевірок (маршрут захищений RequireAuth) / Personal history (route guarded by RequireAuth) */
export function HistoryPage() {
  const { user } = useAuth()
  const [page, setPage] = useState(1)
  const [selected, setSelected] = useState<string | null>(null)
  const queryClient = useQueryClient()

  const history = useQuery({ queryKey: ['history', page], queryFn: () => api.history(page) })
  const details = useQuery({
    queryKey: ['historyEntry', selected],
    queryFn: () => api.historyEntry(selected!),
    enabled: !!selected,
  })
  const remove = useMutation({
    mutationFn: api.deleteHistoryEntry,
    onSuccess: () => {
      setSelected(null)
      queryClient.invalidateQueries({ queryKey: ['history'] })
    },
  })

  const totalPages = history.data ? Math.max(1, Math.ceil(history.data.totalCount / history.data.pageSize)) : 1

  return (
    <section>
      <h1>Історія перевірок</h1>
      <p className="muted">Перевірки, які ви робили під акаунтом {user?.email}. Їх бачите лише ви.</p>
      <ErrorBox error={history.error ?? remove.error} />

      <div className="card" style={{ padding: 0, overflow: 'hidden' }}>
        <table className="table">
          <thead><tr><th>Дата</th><th>Текст</th><th>Моделі</th><th>Ймовірність</th><th /></tr></thead>
          <tbody>
            {history.data?.items.map((h) => (
              <tr key={h.id} className="clickable" onClick={() => setSelected(h.id)}>
                <td style={{ whiteSpace: 'nowrap' }}>{new Date(h.createdAt).toLocaleString('uk-UA')}</td>
                <td>{h.textPreview}</td>
                <td>{h.models.split(',').map(modelLabel).join(', ')}</td>
                <td className={h.label === 'Rumor' ? 'text-rumor' : 'text-news'}>{Math.round(h.probability * 100)}%</td>
                <td>
                  <button className="link" aria-label="Видалити"
                    onClick={(e) => { e.stopPropagation(); remove.mutate(h.id) }}>Видалити</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {history.data?.items.length === 0 && (
          <p className="muted" style={{ padding: '0 20px' }}>Поки що порожньо. Перевірте перший пост на сторінці «Аналіз».</p>
        )}
      </div>

      {totalPages > 1 && (
        <div className="row">
          <button className="secondary small" disabled={page <= 1} onClick={() => setPage(page - 1)}>←</button>
          <span>{page} / {totalPages}</span>
          <button className="secondary small" disabled={page >= totalPages} onClick={() => setPage(page + 1)}>→</button>
        </div>
      )}

      {details.data && (
        <div className="card">
          <p className="analyzed-text">{details.data.text}</p>
          <div className="grid-3">
            {details.data.results.map((r) => <ResultCard key={r.model} result={r} />)}
          </div>
        </div>
      )}
    </section>
  )
}
