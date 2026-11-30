import type { BootstrapTest, Experiments } from '../api/types'

// Короткі назви моделей і варіантів / Short model and variant names
const NAMES: Record<string, string> = {
  dummy: 'Dummy',
  rules: 'Правила',
  style_lr: 'Стиль + LR',
  tfidf_lr: 'TF-IDF + LR',
  tfidf: 'TF-IDF + LR',
  emb_lr: 'Ембедінги + LR',
  xlmr: 'XLM-R',
  text: 'Тільки текст',
  'text+all_reactions': 'Текст + усі реакції (як раніше)',
  'text+feats_k10': 'Текст + ознаки перших 10 відповідей',
  'text+feats+replies_k10': 'Текст + ознаки + текст перших 10 відповідей',
  'text+feats_t30': 'Текст + ознаки за перші 30 хв',
  'text+feats+replies_t30': 'Текст + ознаки + текст відповідей за 30 хв',
  'text+replies_k10': 'Текст + текст перших 10 відповідей',
}
const name = (n: string) => NAMES[n] ?? n
const f3 = (x: number) => x.toFixed(3)
const signed = (x: number) => (x >= 0 ? '+' : '') + x.toFixed(3)

function Verdict({ t }: { t: BootstrapTest }) {
  return t.significant
    ? <span className="text-news">значуща</span>
    : <span className="muted">випадкова</span>
}

function BootstrapTable({ tests }: { tests: BootstrapTest[] }) {
  const withPooled = tests.some((t) => t.pooled)
  return (
    <table className="table">
      <thead>
        <tr>
          <th>Порівняння</th><th>Різниця F1</th><th>95% інтервал</th><th>p</th><th>Висновок</th>
          {withPooled && <><th>Pooled різниця</th><th>95% інтервал</th><th>Висновок</th></>}
        </tr>
      </thead>
      <tbody>
        {tests.map((t) => (
          <tr key={`${t.a}-${t.b}`}>
            <td>{name(t.a)} − {name(t.b)}</td>
            <td><b>{signed(t.diff)}</b></td>
            <td>[{signed(t.ciLow)}; {signed(t.ciHigh)}]</td>
            <td>{t.p < 0.001 ? '<0.001' : t.p.toFixed(3)}</td>
            <td><Verdict t={t} /></td>
            {withPooled && t.pooled && (
              <>
                <td>{signed(t.pooled.diff)}</td>
                <td>[{signed(t.pooled.ciLow)}; {signed(t.pooled.ciHigh)}]</td>
                <td>{t.pooled.significant ? <span className="text-news">значуща</span> : <span className="muted">випадкова</span>}</td>
              </>
            )}
          </tr>
        ))}
      </tbody>
    </table>
  )
}

/**
 * Чесна оцінка (compare_models.py), ранні реакції (train_early.py), українські пости (eval_ukrainian.py).
 * Honest evaluation, early reactions and Ukrainian posts.
 */
export function HonestEvaluation({ data }: { data: Experiments }) {
  const { comparison: cmp, early, ukrainian: uk } = data
  if (!cmp && !early && !uk) return null
  const events = cmp ? cmp.protocol.testEvents : []

  return (
    <>
      {cmp && (
        <div className="card">
          <h3>Чесне порівняння моделей</h3>
          <p className="muted">
            Leave-one-event-out на {events.length} подіях (без {cmp.protocol.excludedTestEvents.join(' і ')} — там майже самі чутки).
            Параметр C і поріг підбираються лише на навчальних подіях. Метрика — macro-F1 для кожної події, усереднений;
            ± std — розкид між подіями. ROC-AUC не залежить від порогу.
          </p>
          <table className="table">
            <thead>
              <tr><th>Сходинка</th><th>Модель</th><th>Середній F1 ± std</th><th>ROC-AUC</th><th>При порозі 0,5</th><th>Pooled F1</th><th>Precision</th><th>Recall</th></tr>
            </thead>
            <tbody>
              {cmp.models.map((m) => (
                <tr key={m.name}>
                  <td>{m.step}</td>
                  <td>{m.title}</td>
                  <td>
                    <b>{f3(m.meanF1)}</b>{m.stdEvents !== undefined && <span className="muted"> ± {f3(m.stdEvents)}</span>}
                    {m.seeds && <div className="muted" style={{ fontSize: 12 }}>{m.seeds.n} seed-и: {f3(m.seeds.meanF1)} ± {f3(m.seeds.std)}</div>}
                  </td>
                  <td>{m.meanAuc !== undefined ? f3(m.meanAuc) : '—'}</td>
                  <td className="muted">{f3(m.meanF1At05)}</td>
                  <td>{f3(m.pooled.f1)}</td>
                  <td>{f3(m.pooled.precision)}</td>
                  <td>{f3(m.pooled.recall)}</td>
                </tr>
              ))}
            </tbody>
          </table>

          <h3 style={{ marginTop: 28 }}>F1 по подіях</h3>
          <table className="table">
            <thead><tr><th>Модель</th>{events.map((e) => <th key={e}>{e}</th>)}</tr></thead>
            <tbody>
              {cmp.models.map((m) => (
                <tr key={m.name}>
                  <td>{name(m.name)}</td>
                  {events.map((e) => <td key={e}>{m.perEvent[e] !== undefined ? f3(m.perEvent[e]) : '—'}</td>)}
                </tr>
              ))}
            </tbody>
          </table>

          <h3 style={{ marginTop: 28 }}>Чи різниця не випадкова (bootstrap, {cmp.protocol.bootstrap} повторів)</h3>
          <p className="muted">Основна метрика — середнє по подіях (кожна подія важить однаково). Pooled — усі гілки разом, тож великі події важать більше.</p>
          <BootstrapTable tests={cmp.bootstrap} />
        </div>
      )}

      {early && early.primary && (
        <div className="card">
          <h3>Чи допомагають реакції рано</h3>
          <p className="muted">
            Основний варіант оголошено заздалегідь: «текст поста + текст перших 10 відповідей» — відповіді людей
            містять сумніви й спростування. Решта варіантів — аналіз чутливості з поправкою Holm.
            У середньому в перших 10 відповідях {early.windowStats.k10?.meanReplies} відповіді, за весь час {early.windowStats.all?.meanReplies}.
          </p>
          <table className="table">
            <thead><tr><th>Основний результат</th><th>Середній F1</th><th>Різниця</th><th>95% інтервал</th><th>p</th><th>Висновок</th></tr></thead>
            <tbody>
              <tr><td>Тільки текст</td><td>{f3(early.primary.textF1)}</td><td>—</td><td>—</td><td>—</td><td className="muted">основа</td></tr>
              <tr>
                <td><b>Текст + текст перших 10 відповідей</b></td><td><b>{f3(early.primary.meanF1)}</b></td>
                <td><b>{signed(early.primary.vsText.diff)}</b></td>
                <td>[{signed(early.primary.vsText.ciLow)}; {signed(early.primary.vsText.ciHigh)}]</td>
                <td>{early.primary.vsText.p.toFixed(3)}</td><td><Verdict t={early.primary.vsText} /></td>
              </tr>
            </tbody>
          </table>

          <h3 style={{ marginTop: 28 }}>Де реакції допомагають (по подіях)</h3>
          <table className="table">
            <thead><tr><th>Подія</th><th>Тільки текст</th><th>+ відповіді</th><th>Різниця</th></tr></thead>
            <tbody>
              {Object.entries(early.primary.perEvent).sort((a, b) => b[1].diff - a[1].diff).map(([ev, d]) => (
                <tr key={ev}><td>{ev}</td><td>{f3(d.text)}</td><td>{f3(d.withReplies)}</td><td><b>{signed(d.diff)}</b></td></tr>
              ))}
            </tbody>
          </table>

          <h3 style={{ marginTop: 28 }}>Скільки чекати: приріст від кількості відповідей</h3>
          <table className="table">
            <thead><tr><th>Перших N відповідей</th><th>Середній F1</th><th>Різниця з текстом</th><th>95% інтервал</th><th>Висновок</th></tr></thead>
            <tbody>
              {early.curve.map((c) => (
                <tr key={c.n}>
                  <td>{c.n}</td><td>{f3(c.meanF1)}</td><td><b>{signed(c.diff)}</b></td>
                  <td>[{signed(c.ciLow)}; {signed(c.ciHigh)}]</td>
                  <td>{c.significant ? <span className="text-news">значуща</span> : <span className="muted">випадкова</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>

          <h3 style={{ marginTop: 28 }}>Аналіз чутливості (поправка Holm)</h3>
          <table className="table">
            <thead><tr><th>Варіант</th><th>Середній F1</th><th>Різниця з текстом</th><th>p</th><th>p після Holm</th><th>Висновок</th></tr></thead>
            <tbody>
              {early.sensitivity.map((v) => (
                <tr key={v.name}>
                  <td>{name(v.name)}</td><td>{f3(v.meanF1)}</td><td>{signed(v.vsText.diff)}</td>
                  <td>{v.vsText.p.toFixed(3)}</td><td>{v.pHolm.toFixed(3)}</td>
                  <td>{v.significantHolm ? <span className="text-news">значуща</span> : <span className="muted">випадкова</span>}</td>
                </tr>
              ))}
              <tr className="muted">
                <td>{name(early.reference.name)} (довідково, не ранні)</td><td>{f3(early.reference.meanF1)}</td>
                <td>{signed(early.reference.vsText.diff)}</td><td>{early.reference.vsText.p.toFixed(3)}</td><td>—</td><td>—</td>
              </tr>
            </tbody>
          </table>
          <p className="muted">
            Ознака «0 відповідей»: F1 {f3(early.noReply.noReplyFlag.meanF1)}. Лише гілки, де відповіді є
            ({Math.round(early.noReply.threadsWithReplies.share * 100)}%): приріст {signed(early.noReply.threadsWithReplies.vsText.diff)}{' '}
            [{signed(early.noReply.threadsWithReplies.vsText.ciLow)}; {signed(early.noReply.threadsWithReplies.vsText.ciHigh)}].
            {early.xlmrReplies && <> XLM-R з першими 10 відповідями: {f3(early.xlmrReplies.meanF1)} проти {f3(early.xlmrReplies.baseF1)}{' '}
              ({signed(early.xlmrReplies.vsText.diff)}, [{signed(early.xlmrReplies.vsText.ciLow)}; {signed(early.xlmrReplies.vsText.ciHigh)}]).</>}
          </p>
        </div>
      )}

      {uk && (
        <div className="card">
          <h3>Перевірка на українських постах з Telegram</h3>
          <p className="muted">
            {uk.size} постів ({uk.source.split(' / ')[0]}), чуток {Math.round(uk.rumourShare * 100)}%.
            Моделі навчені лише на англійському PHEME, поріг підібрано на PHEME.
          </p>
          <table className="table">
            <thead><tr><th>Модель</th><th>F1</th><th>95% інтервал</th><th>Precision</th><th>Recall</th><th>Поріг</th></tr></thead>
            <tbody>
              {uk.models.map((m) => (
                <tr key={m.name}>
                  <td>{name(m.name)}</td>
                  <td><b>{f3(m.f1)}</b></td>
                  <td>[{f3(m.ciLow)}; {f3(m.ciHigh)}]</td>
                  <td>{f3(m.precision)}</td>
                  <td>{f3(m.recall)}</td>
                  <td>{m.threshold.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <h3 style={{ marginTop: 28 }}>Чи різниця не випадкова</h3>
          <BootstrapTable tests={uk.bootstrap} />
        </div>
      )}
    </>
  )
}
