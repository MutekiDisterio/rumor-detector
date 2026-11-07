interface Props {
  probability: number
}

/** Горизонтальна шкала ймовірності чутки / Horizontal rumor probability bar */
export function ProbabilityGauge({ probability }: Props) {
  const pct = Math.round(probability * 100)
  const level = pct >= 70 ? 'high' : pct >= 40 ? 'mid' : 'low'
  return (
    <div className="gauge">
      <div className="gauge-track">
        <div className={`gauge-fill ${level}`} style={{ width: `${pct}%` }} />
      </div>
      <span className="gauge-value">{pct}%</span>
    </div>
  )
}
