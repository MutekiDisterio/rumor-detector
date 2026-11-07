import { useQuery } from '@tanstack/react-query'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api/client'
import { MODEL_LABELS } from '../api/models'
import type { ModelName } from '../api/types'
import { ConfusionMatrix } from '../components/ConfusionMatrix'
import { ErrorBox } from '../components/ErrorBox'

const COLORS = ['#94a3b8', '#3b82f6', '#8b5cf6']
const label = (name: string) => MODEL_LABELS[name as ModelName] ?? name



/** Результати експериментів з ml/research/results/experiments.json */
export function ResearchPage() {
  const { data, error, isLoading } = useQuery({ queryKey: ['experiments'], queryFn: api.experiments })

  if (isLoading) return <p>Завантаження…</p>
  if (error || !data)
    return (
      <section>
        <h1>Результати дослідження</h1>
        <ErrorBox error={error ?? 'Немає даних'} />
        <p className="muted">Запустіть <code>ml/research/scripts/train_baselines.py</code>, щоб згенерувати результати.</p>
      </section>
    )

  const modelNames = data.models.map((m) => m.name)
  const metricsChart = ['precision', 'recall', 'f1'].map((metric) => ({
    metric,
    ...Object.fromEntries(data.models.map((m) => [m.name, m[metric as 'f1']])),
  }))

  return (
    <section>
      <h1>Результати дослідження</h1>
      <p className="muted">Оцінка: <b>{data.evaluation}</b> — модель тестується на події, якої не бачила під час навчання.</p>

      <div className="card">
        <h3>Метрики моделей (macro)</h3>
        <table className="table">
          <thead><tr><th>Модель</th><th>Precision</th><th>Recall</th><th>F1</th><th>Accuracy</th></tr></thead>
          <tbody>
            {data.models.map((m) => (
              <tr key={m.name}>
                <td>{label(m.name)}</td>
                <td>{m.precision.toFixed(3)}</td>
                <td>{m.recall.toFixed(3)}</td>
                <td><b>{m.f1.toFixed(3)}</b></td>
                <td>{m.accuracy.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={metricsChart}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="metric" />
            <YAxis domain={[0, 1]} />
            <Tooltip />
            <Legend formatter={label} />
            {modelNames.map((n, i) => <Bar key={n} dataKey={n} name={n} fill={COLORS[i % COLORS.length]} />)}
          </BarChart>
        </ResponsiveContainer>
      </div>

      {data.heldOut && (
        <div className="card">
          <h3>Усі три моделі на події «{data.heldOut.event}» ({data.heldOut.size} гілок)</h3>
          <p className="muted">
            XLM-R тренувалась у Colab на всіх подіях, крім цієї, тому чесно порівнювати її з іншими можна лише тут.
          </p>
          <table className="table">
            <thead><tr><th>Модель</th><th>Precision</th><th>Recall</th><th>F1</th><th>Accuracy</th></tr></thead>
            <tbody>
              {data.heldOut.models.map((m) => (
                <tr key={m.name}>
                  <td>{label(m.name)}</td>
                  <td>{m.precision.toFixed(3)}</td>
                  <td>{m.recall.toFixed(3)}</td>
                  <td><b>{m.f1.toFixed(3)}</b></td>
                  <td>{m.accuracy.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="grid-3">
            {Object.entries(data.heldOut.confusion).map(([name, m]) => (
              <ConfusionMatrix key={name} title={label(name)} matrix={m} />
            ))}
          </div>
        </div>
      )}

      <div className="card">
        <h3>F1 за подіями (leave-one-event-out)</h3>
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={data.perEvent}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="event" />
            <YAxis domain={[0, 1]} />
            <Tooltip />
            <Legend formatter={label} />
            {modelNames.map((n, i) => <Bar key={n} dataKey={n} name={n} fill={COLORS[i % COLORS.length]} />)}
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="grid-3">
        {Object.entries(data.confusion).map(([name, m]) => (
          <ConfusionMatrix key={name} title={label(name)} matrix={m} />
        ))}
      </div>

      <div className="grid-2">
        <div className="card">
          <h3>Слова — ознаки чутки</h3>
          <ul className="tokens">{data.topTokens.rumor.map((t) => <li key={t.token} className="pos">{t.token}</li>)}</ul>
        </div>
        <div className="card">
          <h3>Слова — ознаки новини</h3>
          <ul className="tokens">{data.topTokens.nonRumor.map((t) => <li key={t.token} className="neg">{t.token}</li>)}</ul>
        </div>
      </div>
    </section>
  )
}
