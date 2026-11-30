// Типи відповідей C# API / C# API response types

export type ModelName = 'dummy' | 'rules' | 'tfidf_logreg' | 'emb_lr' | 'xlmr'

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

/** Парний bootstrap різниці F1 (A − B) / Paired bootstrap of the F1 difference */
export interface BootstrapTest {
  a: string
  b: string
  diff: number
  ciLow: number
  ciHigh: number
  p: number
  significant: boolean
  n: number
  /** Те саме для pooled F1 (усі гілки разом) / Same for pooled F1 */
  pooled?: Omit<BootstrapTest, 'a' | 'b' | 'pooled'>
}

/** Результат моделі за чесним протоколом (compare_models.py) / Model result under the honest protocol */
export interface ComparisonModel {
  name: string
  step: number
  title: string
  meanF1: number
  meanF1At05: number
  pooled: Omit<MetricRow, 'name'>
  perEvent: Record<string, number>
  thresholds: Record<string, number>
  stdEvents?: number
  meanAuc?: number
  seeds?: { n: number; meanF1: number; std: number; values: number[] }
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
  /** Чесне порівняння: поріг і C на навчальних подіях, середнє по 7 подіях, bootstrap */
  comparison?: {
    protocol: { evaluation: string; testEvents: string[]; excludedTestEvents: string[]; metric: string; tuning: string; bootstrap: number }
    models: ComparisonModel[]
    bootstrap: BootstrapTest[]
  }
  /** Ранні реакції (train_early.py) / Early reactions */
  early?: {
    windows: Record<string, string>
    windowStats: Record<string, { meanReplies: number; noReplyShare: number }>
    features: string[]
    /** Основний варіант, оголошений заздалегідь / primary variant declared in advance */
    primary: {
      name: string
      meanF1: number
      textF1: number
      vsText: BootstrapTest
      perEvent: Record<string, { text: number; withReplies: number; diff: number }>
    }
    sensitivity: { name: string; meanF1: number; vsText: BootstrapTest; pHolm: number; significantHolm: boolean }[]
    reference: { name: string; meanF1: number; vsText: BootstrapTest }
    curve: { n: number; meanF1: number; diff: number; ciLow: number; ciHigh: number; p: number; significant: boolean }[]
    noReply: {
      noReplyFlag: { meanF1: number; vsText: BootstrapTest }
      threadsWithReplies: { share: number; vsText: BootstrapTest }
    }
    xlmrReplies: { meanF1: number; baseF1: number; vsText: BootstrapTest } | null
  }
  /** Калібрування XLM-R (calibrate_xlmr.py) / XLM-R calibration */
  calibration?: {
    temperatureFinal: number
    temperaturePerEvent: Record<string, number>
    brierBefore: number
    brierAfter: number
    eceBefore: number
    eceAfter: number
    shareAbove95Before: number
    shareAbove95After: number
    reliabilityBefore: { bin: string; meanPred: number; fracRumour: number; n: number }[]
    reliabilityAfter: { bin: string; meanPred: number; fracRumour: number; n: number }[]
    serviceThreshold: { raw: number; calibrated: number }
  }
  /** Гіпотези H1, H2 (hypotheses.py) */
  hypotheses?: {
    H1: {
      dedup: { total: number; retweets: number; exactDuplicates: number; nearDuplicates: number; kept: number }
      randomPooledF1: number
      loeoPooledF1: number
      gapPooled: BootstrapTest
      confirmed: boolean
    }
    H2: {
      meanF1: { tfidf_lr: number; xlmr: number; stacking: number }
      stackVsBest: BootstrapTest & { best: string }
      stackVsBestPooled: BootstrapTest
      mcnemar: { onlyA: number; onlyB: number; disagree: number; p: number }
      kappa: number
      confirmed: boolean
    }
  }
  /** Вибір фінальної моделі (explain_models.py, bench_models.py) / final model choice */
  finalModel?: {
    table: {
      name: string
      enMeanF1: number | null
      enStd: number | null
      enSeeds?: { n: number; meanF1: number; std: number } | null
      ukF1: number | null
      ukCi: [number, number] | null
      msPerPost: number | null
      sizeMb: number | null
      explainability: string
    }[]
    topWords: { C: number; rumour: { token: string; weight: number }[]; nonRumour: { token: string; weight: number }[] }
    surrogate: { fidelity: number; fidelityPerEvent: Record<string, number>; usableAsExplanation: boolean }
    decision: string
  }
  /** Аналіз помилок (error_analysis.py) / error analysis */
  errors?: {
    pheme: {
      n: number; errors: number; fp: number; fn: number
      slices: Record<string, { value: string; n: number; errorRate: number; fp: number; fn: number }[]>
      putinmissing: { n: number; errors: number; fp: number; fn: number; questionShareRumours: number }
    }
    ukrainian: {
      n: number; errors: number; fp: number; fn: number
      slices: Record<string, { value: string; n: number; errorRate: number; fp: number; fn: number }[]>
    }
  }
  /** κ Коена для українського набору (kappa_ukrainian.py) */
  ukrainianAgreement?: { n: number; kappa: number; agreement: number; level: string; disagreements: number }
  /** Перевірка на українських постах з Telegram (eval_ukrainian.py) / Ukrainian Telegram check */
  ukrainian?: {
    size: number
    rumourShare: number
    source: string
    training: string
    models: (Omit<MetricRow, 'name'> & { name: string; threshold: number; ciLow: number; ciHigh: number; rumourShare: number })[]
    bootstrap: BootstrapTest[]
  }
}
