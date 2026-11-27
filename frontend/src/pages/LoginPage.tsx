import { useState, type FormEvent } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import { useAuth } from '../auth/AuthContext'

export function LoginPage() {
  const { login } = useAuth()
  const navigate = useNavigate()
  const location = useLocation()
  // Сторінка, з якої прийшли (наприклад, /history), або повідомлення після реєстрації
  // The page we came from (e.g. /history) or a message after registration
  const state = (location.state ?? {}) as { from?: string; registered?: string }

  const [email, setEmail] = useState(state.registered ?? '')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [pending, setPending] = useState(false)

  const onSubmit = async (e: FormEvent) => {
    e.preventDefault()
    if (!email.trim() || !password) {
      setError('Введіть email і пароль')
      return
    }
    setPending(true)
    setError(null)
    try {
      await login(email.trim(), password)
      navigate(state.from ?? '/history', { replace: true })
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setPending(false)
    }
  }

  return (
    <section className="auth-wrap">
      <div className="auth-side">
        <h1>Вхід</h1>
        <p className="lead">Увійдіть, щоб бачити історію своїх перевірок.</p>
        <p className="muted">Немає акаунта? <Link to="/register">Зареєструйтеся</Link></p>
      </div>
      <form className="auth-form" onSubmit={onSubmit} noValidate>
        {state.registered && <div className="success">Акаунт створено. Тепер увійдіть.</div>}
        <label>
          Email
          <input type="email" autoComplete="email" value={email}
            onChange={(e) => { setEmail(e.target.value); setError(null) }} placeholder="name@example.com" />
        </label>
        <label>
          Пароль
          <input type="password" autoComplete="current-password" value={password}
            onChange={(e) => { setPassword(e.target.value); setError(null) }} />
        </label>
        {error && <div className="error">{error}</div>}
        <button type="submit" disabled={pending}>{pending ? 'Входимо…' : 'Увійти'}</button>
      </form>
    </section>
  )
}
