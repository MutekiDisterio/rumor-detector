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
            Параметр C і поріг підбираються лише на навчальних подіях. Метрика — macro-F1 для кожної події, усереднений.
          </p>
          <table className="table">
            <thead>
              <tr><th>Сходинка</th><th>Модель</th><th>Середній F1</th><th>При порозі 0,5</th><th>Pooled F1</th><th>Precision</th><th>Recall</th></tr>
            </thead>
            <tbody>
              {cmp.models.map((m) => (
                <tr key={m.name}>
                  <td>{m.step}</td>
                  <td>{m.title}</td>
                  <td><b>{f3(m.meanF1)}</b></td>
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

      {early && (
        <div className="card">
          <h3>Чи допомагають реакції рано</h3>
          <p className="muted">
            Беруться лише ранні відповіді: перші 10 або ті, що з'явилися за 30 хвилин
            (у середньому {early.windowStats.k10?.meanReplies} і {early.windowStats.t30?.meanReplies} відповіді
            проти {early.windowStats.all?.meanReplies} за весь час). Кожен варіант порівнюється з «тільки текст».
          </p>
          <table className="table">
            <thead><tr><th>Варіант</th><th>Середній F1</th><th>Різниця з «тільки текст»</th><th>95% інтервал</th><th>Висновок</th></tr></thead>
            <tbody>
              {early.variants.map((v) => (
                <tr key={v.name}>
                  <td>{name(v.name)}</td>
                  <td><b>{f3(v.meanF1)}</b></td>
                  <td>{v.vsText ? signed(v.vsText.diff) : '—'}</td>
                  <td>{v.vsText ? `[${signed(v.vsText.ciLow)}; ${signed(v.vsText.ciHigh)}]` : '—'}</td>
                  <td>{v.vsText ? <Verdict t={v.vsText} /> : <span className="muted">основа</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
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
