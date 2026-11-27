// Типи відповідей C# API / C# API response types

export type ModelName = 'rules' | 'tfidf_logreg' | 'xlmr'

export interface TokenWeight {
  token: string
  weight: number
}

export interface ModelResult {
  model: ModelName
  probability: number
  label: 'Rumor' | 'NonRumor'
  explanation: TokenWeight[]
  latencyMs: number
}

export interface AnalysisResponse {
  id: string
  text: string
  createdAt: string
  results: ModelResult[]
}

export interface HistoryItem {
  /** Id запису історії / History entry id */
  id: string
  textPreview: string
  createdAt: string
  /** Моделі, які запускав користувач, через кому / Models the user ran, comma-separated */
  models: string
  topModel: string
  probability: number
  label: string
}

export interface User {
  id: string
  email: string
  displayName: string
}

export interface PagedResult<T> {
  items: T[]
  page: number
  pageSize: number
  totalCount: number
}

export interface ModelInfo {
  name: ModelName
  displayName: string
  description: string
  version: string
  metrics: Record<string, number>
}

export interface DatasetThreadShort {
  id: string
  event: string
  textPreview: string
  label: string
  veracity: string | null
  replyCount: number
}

export interface DatasetReply {
  id: string
  parentId: string | null
  text: string
  stance: string | null
  createdAt: string
}

export interface DatasetThread {
  id: string
  event: string
  text: string
  label: string
  veracity: string | null
  authorName: string
  authorFollowers: number
  authorVerified: boolean
  createdAt: string
  replies: DatasetReply[]
}

export interface DatasetStats {
  totalThreads: number
  totalReplies: number
  byEvent: { event: string; rumors: number; nonRumors: number }[]
}

export interface MetricRow {
  name: string
  precision: number
  recall: number
  f1: number
  accuracy: number
}

export interface Experiments {
  evaluation: string
  models: MetricRow[]
  perEvent: ({ event: string; size: number } & Record<string, number | string>)[]
  confusion: Record<string, number[][]>
  topTokens: { rumor: TokenWeight[]; nonRumor: TokenWeight[] }
  /** Текст vs реакції (train_reactions.py) / Text vs reactions */
  reactions?: {
    evaluation: string
    models: MetricRow[]
    perEvent: ({ event: string; size: number } & Record<string, number | string>)[]
    featureWeights: { feature: string; weight: number }[]
    featureMeans: { feature: string; rumor: number; nonRumor: number }[]
  }
  /** Порівняння всіх моделей на одній відкладеній події (eval_xlmr.py) / All models on one held-out event */
  heldOut?: {
    event: string
    size: number
    models: MetricRow[]
    confusion: Record<string, number[][]>
    /** H2: взаємодоповнюваність TF-IDF і XLM-R / complementarity */
    complementarity?: {
      disagreementRate: number
      disagreements: number
      tfidfRightOnDisagreement: number
      xlmrRightOnDisagreement: number
      cohenKappa: number
      ensemble: Omit<MetricRow, 'name'>
      oracle: Omit<MetricRow, 'name'>
    }
  }
  /** Абляція і гіпотези H1, H3, H4 (train_ablation.py) / Ablation and hypotheses */
  ablation?: {
    evaluation: string
    cGrid: number[]
    variants: (MetricRow & { C: number | null })[]
    perEvent: ({ event: string; size: number } & Record<string, number | string>)[]
    generalizationGap: { name: string; randomF1: number; loeoF1: number; gap: number }[]
    topicSpecificity: Record<'raw' | 'mask', {
      threshold: number
      topK: number
      shareTopicSpecific: number
      features: { token: string; weight: number; class: string; topEvent: string; eventShare: number }[]
    }>
    lexicalSimilarity: { event: string; similarity: number; textMinusReactions: number }[]
    h3: { spearman: number; pValue: number; n: number } | null
  }
}
