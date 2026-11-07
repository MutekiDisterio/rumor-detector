import type { ReactNode } from 'react'
import type { TokenWeight } from '../api/types'

interface Props {
  text: string
  explanation: TokenWeight[]
}

const escapeRegExp = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

/**
 * Підсвічує слова, які вплинули на рішення моделі.
 * Червоне — «за чутку», зелене — «проти».
 * Highlights tokens that influenced the model. Red — towards rumor, green — against.
 */
export function HighlightedText({ text, explanation }: Props) {
  const tokens = explanation.filter((t) => /\w/.test(t.token) && !t.token.startsWith('['))
  if (tokens.length === 0) return <p className="analyzed-text">{text}</p>

  const weights = new Map(tokens.map((t) => [t.token.toLowerCase(), t.weight]))
  // Довші фрази першими, щоб «sources say» не розбилось на «sources» / Longer phrases first
  const pattern = new RegExp(
    `(${[...weights.keys()].sort((a, b) => b.length - a.length).map(escapeRegExp).join('|')})`,
    'gi',
  )

  const parts: ReactNode[] = text.split(pattern).map((part, i) => {
    const w = weights.get(part.toLowerCase())
    if (w === undefined) return part
    return (
      <mark key={i} className={w > 0 ? 'mark-rumor' : 'mark-news'} title={`вага / weight: ${w.toFixed(3)}`}>
        {part}
      </mark>
    )
  })

  return <p className="analyzed-text">{parts}</p>
}
