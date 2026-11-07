import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { api } from '../api/client'
import { ErrorBox } from '../components/ErrorBox'
import { ResultCard } from '../components/ResultCard'

export function ComparePage() {
  const [text, setText] = useState('')
  const mutation = useMutation({ mutationFn: () => api.compare(text) })

  return (
    <section>
      <h1>Порівняння моделей</h1>
      <p className="muted">Один і той самий текст проходить через усі моделі — видно, де вони погоджуються, а де ні.</p>
      <textarea rows={5} value={text} onChange={(e) => setText(e.target.value)} placeholder="Текст поста…" />
      <button disabled={text.trim().length < 10 || mutation.isPending} onClick={() => mutation.mutate()}>
        {mutation.isPending ? 'Порівнюю…' : 'Порівняти'}
      </button>

      <ErrorBox error={mutation.error} />

      {mutation.data && (
        <div className="grid-3">
          {mutation.data.results.map((r) => <ResultCard key={r.model} result={r} />)}
        </div>
      )}
    </section>
  )
}
