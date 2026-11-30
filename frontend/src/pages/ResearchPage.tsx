import { useQuery } from '@tanstack/react-query'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api/client'
import { MODEL_LABELS } from '../api/models'
import type { ModelName } from '../api/types'
import { ConfusionMatrix } from '../components/ConfusionMatrix'
import { ErrorBox } from '../components/ErrorBox'
import { HonestEvaluation } from '../components/HonestEvaluation'
import { ReviewResults } from '../components/ReviewResults'

// Палітра «Світла шавлія»: сірий, темно-зелений, шавлієвий / "Light sage" palette: gray, dark green, sage
const COLORS = ['#b9c0b7', '#1f3a26', '#7fa487']
const label = (name: string) => MODEL_LABELS[name as ModelName] ?? name

// Підписи варіантів і ознак з train_reactions.py / Labels for train_reactions.py variants and features
const VARIANT_LABELS: Record<string, string> = {
  text: 'Тільки текст',
  reactions: 'Тільки реакції',
  combined: 'Текст + реакції',
}
const FEATURE_LABELS: Record<string, string> = {
  reply_count_log: 'Кількість відповідей (log)',
  question_share: 'Частка відповідей з «?»',
  doubt_share: 'Частка відповідей із сумнівом',
  deny_share: 'Частка відповідей із запереченням',
  first_reply_min_log: 'Хвилин до першої відповіді (log)',
  replies_first_hour: 'Частка відповідей у першу годину',
  author_followers_log: 'Підписники автора (log)',
  author_verified: 'Верифікований автор',
  source_has_url: 'Є посилання в пості',
}
const variantLabel = (v: string) => VARIANT_LABELS[v] ?? v

// Підписи варіантів абляції / Ablation variant labels
const ABLATION_LABELS: Record<string, string> = {
  rules: 'Правила (ручні ваги)',
  tfidf_raw: 'TF-IDF, сирий текст',
  tfidf_norm: '+ нормалізація',
  tfidf_mask: '+ маскування теми',
  tfidf_mask_style: '+ стильові ознаки',
  style_only: 'Лише стильові ознаки (навчені ваги)',
}
const ablationLabel = (v: string) => ABLATION_LABELS[v] ?? v
const pct = (x: number) => `${Math.round(x * 100)}%`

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

      <HonestEvaluation data={data} />
      <ReviewResults data={data} />

      {data.comparison && <h2>Попередні результати (поріг 0,5, без вкладеного підбору)</h2>}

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
              <ConfusionMatrix key={name} title={name === 'ensemble' ? 'Ансамбль TF-IDF + XLM-R' : label(name)} matrix={m} />
            ))}
          </div>
          {data.heldOut.complementarity && (() => {
            const c = data.heldOut.complementarity
            return (
              <>
                <h4>H2: чи помиляються TF-IDF і XLM-R на різних постах?</h4>
                <table className="table">
                  <tbody>
                    <tr><td>Пости, де моделі не погодились</td><td><b>{c.disagreements}</b> ({pct(c.disagreementRate)})</td></tr>
                    <tr><td>З них права TF-IDF / XLM-R</td><td>{c.tfidfRightOnDisagreement} / {c.xlmrRightOnDisagreement}</td></tr>
                    <tr><td>Узгодженість прогнозів (κ Коена)</td><td>{c.cohenKappa.toFixed(3)}</td></tr>
                    <tr><td>F1 ансамблю (середнє ймовірностей)</td><td><b>{c.ensemble.f1.toFixed(3)}</b></td></tr>
                    <tr><td>F1 «оракула» (права хоч одна модель) — стеля для ансамблю</td><td>{c.oracle.f1.toFixed(3)}</td></tr>
                  </tbody>
                </table>
              </>
            )
          })()}
        </div>
      )}

      {data.ablation && (
        <div className="card">
          <h3>Абляція: що дає кожен крок підготовки тексту</h3>
          <p className="muted">Оцінка: {data.ablation.evaluation}. Сітка C: {data.ablation.cGrid.join(', ')}.</p>
          <table className="table">
            <thead><tr><th>Варіант</th><th>Precision</th><th>Recall</th><th>F1</th><th>Accuracy</th><th>C (медіана)</th></tr></thead>
            <tbody>
              {data.ablation.variants.map((v) => (
                <tr key={v.name}>
                  <td>{ablationLabel(v.name)}</td>
                  <td>{v.precision.toFixed(3)}</td>
                  <td>{v.recall.toFixed(3)}</td>
                  <td><b>{v.f1.toFixed(3)}</b></td>
                  <td>{v.accuracy.toFixed(3)}</td>
                  <td>{v.C ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>

          <h4>H1: залежність від теми</h4>
          <table className="table">
            <thead><tr><th>Варіант</th><th>F1, випадковий поділ</th><th>F1, нові події (LOEO)</th><th>Розрив</th></tr></thead>
            <tbody>
              {data.ablation.generalizationGap.map((g) => (
                <tr key={g.name}>
                  <td>{ablationLabel(g.name)}</td>
                  <td>{g.randomF1.toFixed(3)}</td>
                  <td>{g.loeoF1.toFixed(3)}</td>
                  <td className={g.gap > 0 ? 'text-rumor' : 'text-news'}>{g.gap > 0 ? '+' : ''}{g.gap.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p>
            Частка «тематичних» ознак серед найсильніших ({data.ablation.topicSpecificity.raw.topK} на клас, ≥{pct(data.ablation.topicSpecificity.raw.threshold)} входжень з однієї події):
            сирий текст — <b>{pct(data.ablation.topicSpecificity.raw.shareTopicSpecific)}</b>,
            з маскуванням — <b>{pct(data.ablation.topicSpecificity.mask.shareTopicSpecific)}</b>.
          </p>
          <table className="table">
            <thead><tr><th>Ознака (сирий текст)</th><th>Клас</th><th>Вага</th><th>Найчастіша подія</th><th>Частка</th></tr></thead>
            <tbody>
              {data.ablation.topicSpecificity.raw.features.slice(0, 10).map((f) => (
                <tr key={f.token}>
                  <td>{f.token}</td>
                  <td>{f.class === 'rumor' ? 'чутка' : 'не чутка'}</td>
                  <td>{f.weight.toFixed(2)}</td>
                  <td>{f.topEvent}</td>
                  <td className={f.eventShare >= data.ablation!.topicSpecificity.raw.threshold ? 'text-rumor' : ''}>{pct(f.eventShare)}</td>
                </tr>
              ))}
            </tbody>
          </table>

          {data.ablation.lexicalSimilarity.length > 0 && (
            <>
              <h4>H3: лексична близькість події і перевага тексту над реакціями</h4>
              {data.ablation.h3 && (
                <p>Кореляція Спірмена ρ = <b>{data.ablation.h3.spearman.toFixed(3)}</b> (p = {data.ablation.h3.pValue.toFixed(3)}, n = {data.ablation.h3.n}).</p>
              )}
              <table className="table">
                <thead><tr><th>Подія</th><th>Близькість до інших подій</th><th>F1 текст − F1 реакції</th></tr></thead>
                <tbody>
                  {[...data.ablation.lexicalSimilarity].sort((a, b) => a.similarity - b.similarity).map((r) => (
                    <tr key={r.event}>
                      <td>{r.event}</td>
                      <td>{r.similarity.toFixed(3)}</td>
                      <td className={r.textMinusReactions > 0 ? 'text-news' : 'text-rumor'}>{r.textMinusReactions > 0 ? '+' : ''}{r.textMinusReactions.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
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

      {data.reactions && (
        <div className="card">
          <h3>Текст чи реакції?</h3>
          <p className="muted">
            Логістична регресія на трьох наборах ознак, оцінка {data.reactions.evaluation}.
          </p>
          <table className="table">
            <thead><tr><th>Ознаки</th><th>Precision</th><th>Recall</th><th>F1</th><th>Accuracy</th></tr></thead>
            <tbody>
              {data.reactions.models.map((m) => (
                <tr key={m.name}>
                  <td>{variantLabel(m.name)}</td>
                  <td>{m.precision.toFixed(3)}</td>
                  <td>{m.recall.toFixed(3)}</td>
                  <td><b>{m.f1.toFixed(3)}</b></td>
                  <td>{m.accuracy.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={data.reactions.perEvent}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="event" />
              <YAxis domain={[0, 1]} />
              <Tooltip />
              <Legend formatter={variantLabel} />
              {data.reactions.models.map((m, i) => (
                <Bar key={m.name} dataKey={m.name} name={m.name} fill={COLORS[i % COLORS.length]} />
              ))}
            </BarChart>
          </ResponsiveContainer>
          <h4>Вплив ознак реакцій (+ → чутка, − → новина)</h4>
          <table className="table">
            <thead><tr><th>Ознака</th><th>Вага</th><th>Середнє: чутки</th><th>Середнє: не чутки</th></tr></thead>
            <tbody>
              {data.reactions.featureWeights.map((w) => {
                const mean = data.reactions!.featureMeans.find((m) => m.feature === w.feature)
                return (
                  <tr key={w.feature}>
                    <td>{FEATURE_LABELS[w.feature] ?? w.feature}</td>
                    <td className={w.weight > 0 ? 'text-rumor' : 'text-news'}>{w.weight > 0 ? '+' : ''}{w.weight.toFixed(3)}</td>
                    <td>{mean?.rumor.toFixed(3)}</td>
                    <td>{mean?.nonRumor.toFixed(3)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}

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
