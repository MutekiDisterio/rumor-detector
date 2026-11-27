import type {
  AnalysisResponse, DatasetStats, DatasetThread, DatasetThreadShort, Experiments,
  HistoryItem, ModelInfo, ModelName, PagedResult,
} from './types'

// У dev запити йдуть через проксі Vite, у Docker — через nginx
// In dev requests go through the Vite proxy, in Docker — through nginx
const BASE = import.meta.env.VITE_API_URL ?? ''

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  // no-store: браузер не кешує відповіді API (інакше видно старі результати)
  // no-store: the browser does not cache API responses (otherwise stale results show)
  const res = await fetch(`${BASE}${path}`, { cache: 'no-store', ...init })
  if (!res.ok) {
    // C# повертає ProblemDetails / C# returns ProblemDetails
    const problem = await res.json().catch(() => null)
    throw new Error(problem?.detail ?? problem?.title ?? `HTTP ${res.status}`)
  }
  return res.status === 204 ? (undefined as T) : res.json()
}

const json = (body: unknown): RequestInit => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

export const api = {
  analyze: (text: string, model: ModelName) =>
    request<AnalysisResponse>('/api/analysis', json({ text, model })),

  compare: (text: string) =>
    request<AnalysisResponse>('/api/analysis/compare', json({ text })),

  batch: (file: File, model: ModelName) => {
    const form = new FormData()
    form.append('file', file)
    return request<AnalysisResponse[]>(`/api/analysis/batch?model=${model}`, { method: 'POST', body: form })
  },

  history: (page = 1, pageSize = 20) =>
    request<PagedResult<HistoryItem>>(`/api/analysis/history?page=${page}&pageSize=${pageSize}`),

  getAnalysis: (id: string) => request<AnalysisResponse>(`/api/analysis/${id}`),

  deleteAnalysis: (id: string) => request<void>(`/api/analysis/${id}`, { method: 'DELETE' }),

  models: () => request<ModelInfo[]>('/api/models'),

  experiments: () => request<Experiments>('/api/experiments'),

  threads: (params: { event?: string; label?: string; page?: number }) => {
    const q = new URLSearchParams()
    if (params.event) q.set('event', params.event)
    if (params.label) q.set('label', params.label)
    q.set('page', String(params.page ?? 1))
    return request<PagedResult<DatasetThreadShort>>(`/api/dataset/threads?${q}`)
  },

  thread: (id: string) => request<DatasetThread>(`/api/dataset/threads/${id}`),

  datasetStats: () => request<DatasetStats>('/api/dataset/stats'),
}
