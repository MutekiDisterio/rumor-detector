import { useState } from 'react'
import { Link } from 'react-router-dom'
import { useMutation } from '@tanstack/react-query'
import { api } from '../api/client'
import { MODEL_LABELS, MODELS } from '../api/models'
import type { ModelName } from '../api/types'
import { useAuth } from '../auth/AuthContext'
import { ErrorBox } from '../components/ErrorBox'
import { HighlightedText } from '../components/HighlightedText'
import { ResultCard } from '../components/ResultCard'

const EXAMPLES = [
  'BREAKING: reportedly gunmen are still inside the building, unconfirmed!!!',
  'Police have confirmed that both suspects were arrested this morning. Full statement: https://police.gov/news',
  'Кажуть, що завтра в місті ТЕРМІНОВО відключать світло на весь день!!!',
]

export function AnalyzePage() {
  const { user } = useAuth()
  const [text, setText] = useState('')
  const [model, setModel] = useState<ModelName>('tfidf_logreg')
  const mutation = useMutation({ mutationFn: () => api.analyze(text, model) })
  const result = mutation.data?.results[0]

  return (
    <section>
      <div className="hero">
        <div className="hero-left">
          <h1>Перевірте пост<br />на чутки</h1>
          <p className="lead">до того, як він розлетиться мережею</p>

          <textarea
            rows={5}
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Вставте текст поста…"
          />
          <div className="row">
            <select value={model} onChange={(e) => setModel(e.target.value as ModelName)}>
              {MODELS.map((m) => <option key={m} value={m}>{MODEL_LABELS[m]}</option>)}
            </select>
            <button disabled={text.trim().length < 10 || mutation.isPending} onClick={() => mutation.mutate()}>
              {mutation.isPending ? 'Аналізую…' : 'Перевірити'}
            </button>
          </div>
          <div className="examples">
            Приклади:{' '}
            {EXAMPLES.map((e, i) => (
              <button key={i} className="link" onClick={() => setText(e)}>#{i + 1}</button>
            ))}
          </div>
          {!user && (
            <p className="muted" style={{ fontSize: '0.85rem', marginBottom: 0 }}>
              <Link to="/login">Увійдіть</Link>, щоб перевірки зберігалися в особистій історії.
            </p>
          )}
        </div>

        <div className="hero-right">
          {result ? (
            <ResultCard result={result} />
          ) : (
            <div className="hero-placeholder">
              Тут з'явиться ймовірність того, що пост є чуткою, і слова, які вплинули на рішення
            </div>
          )}
        </div>
      </div>

      <ErrorBox error={mutation.error} />

      {result && mutation.data && (
        <div className="card">
          <h3>Що вплинуло на рішення</h3>
          <HighlightedText text={mutation.data.text} explanation={result.explanation} />
        </div>
      )}
    </section>
  )
}
