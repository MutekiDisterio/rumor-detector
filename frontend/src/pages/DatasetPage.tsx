import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { api } from '../api/client'
import { ErrorBox } from '../components/ErrorBox'
import { ThreadTree } from '../components/ThreadTree'

export function DatasetPage() {
  const [event, setEvent] = useState('')
  const [label, setLabel] = useState('')
  const [page, setPage] = useState(1)
  const [selected, setSelected] = useState<string | null>(null)

  const stats = useQuery({ queryKey: ['dataset-stats'], queryFn: api.datasetStats })
  const threads = useQuery({
    queryKey: ['threads', event, label, page],
    queryFn: () => api.threads({ event, label, page }),
  })
  const thread = useQuery({
    queryKey: ['thread', selected],
    queryFn: () => api.thread(selected!),
    enabled: !!selected,
  })

  const totalPages = threads.data ? Math.max(1, Math.ceil(threads.data.totalCount / threads.data.pageSize)) : 1

  return (
    <section>
      <h1>Датасет PHEME</h1>
      {stats.data && (
        <p className="muted">
          Гілок: <b>{stats.data.totalThreads}</b>, відповідей: <b>{stats.data.totalReplies}</b>, подій: <b>{stats.data.byEvent.length}</b>
        </p>
      )}

      <div className="row">
        <select value={event} onChange={(e) => { setEvent(e.target.value); setPage(1) }}>
          <option value="">Усі події</option>
          {stats.data?.byEvent.map((e) => (
            <option key={e.event} value={e.event}>{e.event} ({e.rumors}/{e.nonRumors})</option>
          ))}
        </select>
        <select value={label} onChange={(e) => { setLabel(e.target.value); setPage(1) }}>
          <option value="">Усі мітки</option>
          <option value="Rumor">Чутки</option>
          <option value="NonRumor">Не чутки</option>
        </select>
      </div>

      <ErrorBox error={threads.error} />

      <div className="grid-2">
        <div>
          {threads.data?.items.map((t) => (
            <div
              key={t.id}
              className={`card clickable ${selected === t.id ? 'active' : ''}`}
              onClick={() => setSelected(t.id)}
            >
              <div className="card-header">
                <small className="muted">{t.event}</small>
                <span className={`badge ${t.label === 'Rumor' ? 'badge-rumor' : 'badge-news'}`}>
                  {t.label === 'Rumor' ? `чутка${t.veracity ? ` · ${t.veracity}` : ''}` : 'не чутка'}
                </span>
              </div>
              <p>{t.textPreview}</p>
              <small className="muted">💬 {t.replyCount}</small>
            </div>
          ))}
          <div className="row">
            <button disabled={page <= 1} onClick={() => setPage(page - 1)}>←</button>
            <span>{page} / {totalPages}</span>
            <button disabled={page >= totalPages} onClick={() => setPage(page + 1)}>→</button>
          </div>
        </div>

        <div>
          {thread.data && (
            <div className="card sticky">
              <h3>@{thread.data.authorName} {thread.data.authorVerified && '✔'}</h3>
              <small className="muted">{thread.data.authorFollowers} підписників · {new Date(thread.data.createdAt).toLocaleString('uk-UA')}</small>
              <p className="analyzed-text">{thread.data.text}</p>
              <h4>Відповіді ({thread.data.replies.length})</h4>
              <ThreadTree rootId={thread.data.id} replies={thread.data.replies} />
            </div>
          )}
        </div>
      </div>
    </section>
  )
}
