interface Props {
  title: string
  matrix: number[][] // [[TN, FP], [FN, TP]]
}

/** Матриця помилок 2×2 / 2×2 confusion matrix */
export function ConfusionMatrix({ title, matrix }: Props) {
  const max = Math.max(...matrix.flat(), 1)
  const labels = ['Новина', 'Чутка']
  return (
    <div className="card">
      <h4>{title}</h4>
      <table className="confusion">
        <thead>
          <tr>
            <th>факт \ прогноз</th>
            {labels.map((l) => <th key={l}>{l}</th>)}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={i}>
              <th>{labels[i]}</th>
              {row.map((v, j) => (
                <td key={j} style={{ background: `rgba(59,130,246,${(v / max) * 0.8})` }}>{v}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
