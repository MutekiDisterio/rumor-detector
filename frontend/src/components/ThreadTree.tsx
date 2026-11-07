import type { DatasetReply } from '../api/types'

interface Props {
  rootId: string
  replies: DatasetReply[]
}

/** Дерево відповідей у гілці PHEME / Reply tree of a PHEME thread */
export function ThreadTree({ rootId, replies }: Props) {
  // Якщо батька немає в датасеті — чіпляємо до кореня / Unknown parent → attach to root
  const ids = new Set(replies.map((r) => r.id))
  const parentOf = (r: DatasetReply) => (r.parentId && ids.has(r.parentId) ? r.parentId : rootId)
  const children = (parentId: string) => replies.filter((r) => parentOf(r) === parentId)

  const render = (parentId: string, depth: number) =>
    children(parentId).map((r) => (
      <div key={r.id} className="reply" style={{ marginLeft: depth * 20 }}>
        {r.stance && <span className={`stance stance-${r.stance}`}>{r.stance}</span>}
        <span>{r.text}</span>
        {render(r.id, depth + 1)}
      </div>
    ))

  if (replies.length === 0) return <p className="muted">Відповідей немає</p>
  return <div className="thread-tree">{render(rootId, 0)}</div>
}
