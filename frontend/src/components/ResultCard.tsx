import type { ModelResult } from '../api/types'
import { MODEL_LABELS } from '../api/models'
import { ProbabilityGauge } from './ProbabilityGauge'

interface Props {
  result: ModelResult
}

export function ResultCard({ result }: Props) {
  const isRumor = result.label === 'Rumor'
  return (
    <div className="card">
      <div className="card-header">
        <h3>{MODEL_LABELS[result.model] ?? result.model}</h3>
        <span className={`badge ${isRumor ? 'badge-rumor' : 'badge-news'}`}>
          {isRumor ? 'Схоже на чутку' : 'Схоже на новину'}
        </span>
      </div>
      <ProbabilityGauge probability={result.probability} />
      {result.explanation.length > 0 && (
        <ul className="tokens">
          {result.explanation.map((t) => (
            <li key={t.token} className={t.weight > 0 ? 'pos' : 'neg'}>
              {t.token} <small>{t.weight > 0 ? '+' : ''}{t.weight.toFixed(2)}</small>
            </li>
          ))}
        </ul>
      )}
      <small className="muted">{result.latencyMs} мс</small>
    </div>
  )
}
