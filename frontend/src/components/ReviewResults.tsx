import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { Experiments } from '../api/types'

const f3 = (x: number | null | undefined) => (x === null || x === undefined ? '—' : x.toFixed(3))
const signed = (x: number) => (x >= 0 ? '+' : '') + x.toFixed(3)
const pct = (x: number) => `${Math.round(x * 100)}%`
const NAMES: Record<string, string> = {
  dummy: 'Dummy', rules: 'Правила', tfidf_lr: 'TF-IDF + LR', emb_lr: 'Ембедінги + LR', xlmr: 'XLM-R',
}
const yes = <span className="text-news">підтверджено</span>
const no = <span className="muted">не підтверджено</span>

/**
 * Результати після рецензії 30.11: калібрування, гіпотези H1/H2, вибір фінальної моделі,
 * аналіз помилок, узгодженість розмітки.
 * Results after the 30.11 review: calibration, H1/H2, final model choice, error analysis, label agreement.
 */
export function ReviewResults({ data }: { data: Experiments }) {
  const { calibration: cal, hypotheses: hyp, finalModel: fm, errors: err, ukrainianAgreement: agr } = data
  if (!cal && !hyp && !fm && !err) return null

  // Діаграма надійності: «до» і «після» на одній осі / reliability diagram: before and after on one axis
  const relData = cal
    ? [
        ...cal.reliabilityBefore.map((r) => ({ x: r.meanPred, before: r.fracRumour })),
        ...cal.reliabilityAfter.map((r) => ({ x: r.meanPred, after: r.fracRumour })),
        { x: 0, ideal: 0 }, { x: 1, ideal: 1 },
      ].sort((a, b) => a.x - b.x)
    : []

  return (
    <>
      {fm && (
        <div className="card">
          <h3>Вибір фінальної моделі</h3>
          <table className="table">
            <thead>
              <tr><th>Модель</th><th>F1 англ. (± std)</th><th>F1 укр. [95% ДІ]</th><th>Час, мс/пост</th><th>Розмір, МБ</th><th>Пояснюваність</th></tr>
            </thead>
            <tbody>
              {fm.table.map((r) => (
                <tr key={r.name}>
                  <td>{NAMES[r.name] ?? r.name}</td>
                  <td>
                    <b>{f3(r.enMeanF1)}</b>{r.enStd !== null && <span className="muted"> ± {f3(r.enStd)}</span>}
                    {r.enSeeds && <div className="muted" style={{ fontSize: 12 }}>{r.enSeeds.n} seed-и: {f3(r.enSeeds.meanF1)} ± {f3(r.enSeeds.std)}</div>}
                  </td>
                  <td>{f3(r.ukF1)}{r.ukCi && <span className="muted"> [{f3(r.ukCi[0])}; {f3(r.ukCi[1])}]</span>}</td>
                  <td>{r.msPerPost !== null ? r.msPerPost.toFixed(2) : '—'}</td>
                  <td>{r.sizeMb !== null ? r.sizeMb.toFixed(1) : '—'}</td>
                  <td className="muted">{r.explainability}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p><b>Висновок:</b> XLM-R — основна модель: англійською вона на рівні TF-IDF (за трьома seed-ами), але єдина, що працює українською;
            TF-IDF + LR — прозора опорна модель, ваги якої показують, які слова роблять пост схожим на чутку.</p>
          <p className="muted">
            Обмеження: TF-IDF пояснює задачу, а не рішення XLM-R. Сурогат (TF-IDF, навчена на рішеннях XLM-R)
            збігається з XLM-R на невідомих подіях у {pct(fm.surrogate.fidelity)} випадків
            {fm.surrogate.usableAsExplanation ? ' — достатньо, щоб подавати його ваги як пояснення XLM-R.'
              : ' — менше за 85%, тож подавати ваги TF-IDF як пояснення XLM-R не можна.'} Українською TF-IDF нічого не пояснює.
          </p>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 24 }}>
            <div>
              <h4>Топ-20 слів «чутка»</h4>
              <p className="muted" style={{ lineHeight: 1.9 }}>
                {fm.topWords.rumour.map((t) => <span key={t.token} className="chip" style={{ marginRight: 6 }}>{t.token}</span>)}
              </p>
            </div>
            <div>
              <h4>Топ-20 слів «не чутка»</h4>
              <p className="muted" style={{ lineHeight: 1.9 }}>
                {fm.topWords.nonRumour.map((t) => <span key={t.token} className="chip" style={{ marginRight: 6 }}>{t.token}</span>)}
              </p>
            </div>
          </div>
        </div>
      )}

      {cal && (
        <div className="card">
          <h3>Калібрування XLM-R</h3>
          <p className="muted">
            Temperature scaling: логіт ділиться на T = {cal.temperatureFinal.toFixed(2)}. Для кожної тестової події T
            підібрано на інших подіях. Рішення моделі не змінюються, змінюється лише число: тепер його можна читати як ймовірність.
          </p>
          <table className="table">
            <thead><tr><th></th><th>До</th><th>Після</th></tr></thead>
            <tbody>
              <tr><td>Brier (менше — краще)</td><td>{f3(cal.brierBefore)}</td><td><b>{f3(cal.brierAfter)}</b></td></tr>
              <tr><td>ECE (менше — краще)</td><td>{f3(cal.eceBefore)}</td><td><b>{f3(cal.eceAfter)}</b></td></tr>
              <tr><td>Прогнози, впевненіші за 95%</td><td>{pct(cal.shareAbove95Before)}</td><td><b>{pct(cal.shareAbove95After)}</b></td></tr>
              <tr><td>Поріг на сайті</td><td>{cal.serviceThreshold.raw.toFixed(2)}</td><td><b>{cal.serviceThreshold.calibrated.toFixed(3)}</b></td></tr>
            </tbody>
          </table>
          <h4>Діаграма надійності</h4>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={relData} margin={{ top: 8, right: 16, bottom: 8, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="x" type="number" domain={[0, 1]} tickFormatter={(v) => v.toFixed(1)} />
              <YAxis domain={[0, 1]} tickFormatter={(v) => v.toFixed(1)} />
              <Tooltip formatter={(v: number) => v.toFixed(3)} labelFormatter={(v: number) => `передбачено ${v.toFixed(2)}`} />
              <Legend />
              <Line dataKey="ideal" name="ідеальне" stroke="#b9c0b7" strokeDasharray="5 5" dot={false} connectNulls />
              <Line dataKey="before" name="до калібрування" stroke="#8a3a22" connectNulls />
              <Line dataKey="after" name="після калібрування" stroke="#1f3a26" connectNulls />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {hyp && (
        <div className="card">
          <h3>Гіпотези H1 і H2</h3>
          <table className="table">
            <thead><tr><th>Гіпотеза</th><th>Результат</th><th>Висновок</th></tr></thead>
            <tbody>
              <tr>
                <td>H1: текстова модель вчить тему події, тож на нових подіях гірша</td>
                <td>
                  Після прибирання {hyp.H1.dedup.retweets} ретвітів і {hyp.H1.dedup.exactDuplicates + hyp.H1.dedup.nearDuplicates} дублікатів:
                  випадковий поділ {f3(hyp.H1.randomPooledF1)}, LOEO {f3(hyp.H1.loeoPooledF1)};
                  розрив {signed(hyp.H1.gapPooled.diff)} [{signed(hyp.H1.gapPooled.ciLow)}; {signed(hyp.H1.gapPooled.ciHigh)}]
                </td>
                <td>{hyp.H1.confirmed ? yes : no}</td>
              </tr>
              <tr>
                <td>H2: стекінг TF-IDF + XLM-R кращий за кожну окремо</td>
                <td>
                  Стекінг {f3(hyp.H2.meanF1.stacking)} проти XLM-R {f3(hyp.H2.meanF1.xlmr)}: за середнім по подіях{' '}
                  {signed(hyp.H2.stackVsBest.diff)} [{signed(hyp.H2.stackVsBest.ciLow)}; {signed(hyp.H2.stackVsBest.ciHigh)}],
                  за pooled {signed(hyp.H2.stackVsBestPooled.diff)} [{signed(hyp.H2.stackVsBestPooled.ciLow)}; {signed(hyp.H2.stackVsBestPooled.ciHigh)}].
                  κ між моделями {hyp.H2.kappa.toFixed(2)}
                </td>
                <td>{hyp.H2.confirmed ? yes : <span className="muted">не підтверджено (метрики суперечать одна одній)</span>}</td>
              </tr>
            </tbody>
          </table>
        </div>
      )}

      {err && (
        <div className="card">
          <h3>Аналіз помилок XLM-R</h3>
          <p className="muted">
            PHEME: {err.pheme.errors} помилок з {err.pheme.n} (хибних тривог {err.pheme.fp}, пропущених чуток {err.pheme.fn}).
            Українські пости: {err.ukrainian.errors} з {err.ukrainian.n} (хибних тривог {err.ukrainian.fp}, пропусків {err.ukrainian.fn}).
          </p>
          <table className="table">
            <thead><tr><th>Зріз</th><th>Постів</th><th>Частка помилок</th><th>Хибні тривоги</th><th>Пропуски</th></tr></thead>
            <tbody>
              {(err.pheme.slices.veracity ?? []).map((r) => (
                <tr key={`v-${r.value}`}><td>PHEME, правдивість: {r.value}</td><td>{r.n}</td><td>{pct(r.errorRate)}</td><td>{r.fp}</td><td>{r.fn}</td></tr>
              ))}
              <tr>
                <td>PHEME, putinmissing</td><td>{err.pheme.putinmissing.n}</td>
                <td>{pct(err.pheme.putinmissing.errors / err.pheme.putinmissing.n)}</td>
                <td>{err.pheme.putinmissing.fp}</td><td>{err.pheme.putinmissing.fn}</td>
              </tr>
              {(err.ukrainian.slices.source ?? []).map((r) => (
                <tr key={`s-${r.value}`}><td>Укр., {r.value}</td><td>{r.n}</td><td>{pct(r.errorRate)}</td><td>{r.fp}</td><td>{r.fn}</td></tr>
              ))}
              {(err.ukrainian.slices.casualties ?? []).filter((r) => r.value === 'True').map((r) => (
                <tr key="cas"><td>Укр., пости про загиблих / поранених</td><td>{r.n}</td><td>{pct(r.errorRate)}</td><td>{r.fp}</td><td>{r.fn}</td></tr>
              ))}
            </tbody>
          </table>
          {agr && (
            <p className="muted">
              Узгодженість розмітки українського набору: κ Коена = {agr.kappa.toFixed(2)} ({agr.level}),
              збіг {pct(agr.agreement)} на {agr.n} постах.
            </p>
          )}
        </div>
      )}
    </>
  )
}
