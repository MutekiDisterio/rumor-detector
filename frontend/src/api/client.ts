import type {
  AnalysisResponse, DatasetStats, DatasetThread, DatasetThreadShort, Experiments,
  HistoryItem, ModelInfo, ModelName, PagedResult, User,
} from './types'

// У dev запити йдуть через проксі Vite, у Docker — через nginx (той самий origin, тож cookie входу надсилається сам)
// In dev requests go through the Vite proxy, in Docker through nginx (same origin, so the auth cookie is sent automatically)
const BASE = import.meta.env.VITE_API_URL ?? ''

/** Помилка API з HTTP-кодом / API error with the HTTP status */
export class ApiError extends Error {
  status: number
  constructor(message: string, status: number) {
    super(message)
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  // no-store: браузер не кешує відповіді API (інакше видно старі результати)
  // no-store: the browser does not cache API responses (otherwise stale results show)
  const res = await fetch(`${BASE}${path}`, { cache: 'no-store', credentials: 'include', ...init })
  if (!res.ok) {
    // C# повертає ProblemDetails / C# returns ProblemDetails
    const problem = await res.json().catch(() => null)
    const firstValidation = problem?.errors ? Object.values(problem.errors as Record<string, string[]>)[0]?.[0] : null
    throw new ApiError(problem?.detail ?? firstValidation ?? problem?.title ?? `HTTP ${res.status}`, res.status)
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

  // Особиста історія (потрібен вхід) / Personal history (sign-in required)
  history: (page = 1, pageSize = 20) =>
    request<PagedResult<HistoryItem>>(`/api/history?page=${page}&pageSize=${pageSize}`),

  historyEntry: (id: string) => request<AnalysisResponse>(`/api/history/${id}`),

  deleteHistoryEntry: (id: string) => request<void>(`/api/history/${id}`, { method: 'DELETE' }),

  // Авторизація / Auth
  register: (email: string, password: string, displayName?: string) =>
    request<User>('/api/auth/register', json({ email, password, displayName: displayName || null })),

  login: (email: string, password: string) =>
    request<User>('/api/auth/login', json({ email, password })),

  logout: () => request<void>('/api/auth/logout', { method: 'POST' }),

  /** Поточний користувач або null, якщо не увійшов / Current user or null when signed out */
  me: async (): Promise<User | null> => {
    try {
      return await request<User>('/api/auth/me')
    } catch (e) {
      if (e instanceof ApiError && e.status === 401) return null
      throw e
    }
  },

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
