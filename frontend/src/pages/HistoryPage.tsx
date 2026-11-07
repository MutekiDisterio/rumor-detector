import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api } from '../api/client'
import { ErrorBox } from '../components/ErrorBox'
import { ResultCard } from '../components/ResultCard'

export function HistoryPage() {
  const [page, setPage] = useState(1)
  const [selected, setSelected] = useState<string | null>(null)
  const queryClient = useQueryClient()

  const history = useQuery({ queryKey: ['history', page], queryFn: () => api.history(page) })
  const details = useQuery({
    queryKey: ['analysis', selected],
    queryFn: () => api.getAnalysis(selected!),
    enabled: !!selected,
  })
  const remove = useMutation({
    mutationFn: api.deleteAnalysis,
    onSuccess: () => {
      setSelected(null)
      queryClient.invalidateQueries({ queryKey: ['history'] })
    },
  })

  const totalPages = history.data ? Math.max(1, Math.ceil(history.data.totalCount / history.data.pageSize)) : 1

  return (
    <section>
      <h1>Історія перевірок</h1>
      <ErrorBox error={history.error ?? remove.error} />

      <table className="table">
        <thead><tr><th>Дата</th><th>Текст</th><th>Модель</th><th>Ймовірність</th><th /></tr></thead>
        <tbody>
          {history.data?.items.map((h) => (
            <tr key={h.id} className="clickable" onClick={() => setSelected(h.id)}>
              <td>{new Date(h.createdAt).toLocaleString('uk-UA')}</td>
              <td>{h.textPreview}</td>
              <td>{h.topModel}</td>
              <td className={h.label === 'Rumor' ? 'text-rumor' : 'text-news'}>{Math.round(h.probability * 100)}%</td>
              <td>
                <button className="link" onClick={(e) => { e.stopPropagation(); remove.mutate(h.id) }}>🗑</button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {history.data?.items.length === 0 && <p className="muted">Поки що порожньо</p>}

      <div className="row">
        <button disabled={page <= 1} onClick={() => setPage(page - 1)}>←</button>
        <span>{page} / {totalPages}</span>
        <button disabled={page >= totalPages} onClick={() => setPage(page + 1)}>→</button>
      </div>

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
