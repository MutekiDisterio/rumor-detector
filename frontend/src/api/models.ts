import type { ModelName } from './types'

// Підписи моделей в інтерфейсі / Model labels in the UI
export const MODEL_LABELS: Record<ModelName, string> = {
  dummy: 'Dummy (завжди «не чутка»)',
  rules: 'Правила (базова лінія)',
  tfidf_logreg: 'TF-IDF + LogReg',
  emb_lr: 'Ембедінги + LogReg',
  xlmr: 'XLM-RoBERTa',
}

export const MODELS = Object.keys(MODEL_LABELS) as ModelName[]
