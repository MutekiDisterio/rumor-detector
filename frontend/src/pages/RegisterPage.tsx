import { useState, type FormEvent } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api } from '../api/client'

const MIN_PASSWORD = 8

export function RegisterPage() {
  const navigate = useNavigate()
  const [displayName, setDisplayName] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [confirm, setConfirm] = useState('')
  const [errors, setErrors] = useState<Record<string, string>>({})
  const [serverError, setServerError] = useState<string | null>(null)
  const [pending, setPending] = useState(false)

  // Перевірка на клієнті; сервер усе одно перевіряє ще раз / Client-side check; the server validates again
  const validate = () => {
    const e: Record<string, string> = {}
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim())) e.email = 'Введіть коректний email'
    if (password.length < MIN_PASSWORD) e.password = `Щонайменше ${MIN_PASSWORD} символів`
    if (confirm !== password) e.confirm = 'Паролі не збігаються'
    setErrors(e)
    return Object.keys(e).length === 0
  }

  const clear = (field: string) => {
    setErrors((prev) => ({ ...prev, [field]: '' }))
    setServerError(null)
  }

  const onSubmit = async (ev: FormEvent) => {
    ev.preventDefault()
    if (!validate()) return
    setPending(true)
    try {
      await api.register(email.trim(), password, displayName.trim())
      // Після реєстрації — на сторінку входу з підставленим email / After registration — to login with the email prefilled
      navigate('/login', { state: { registered: email.trim() } })
    } catch (err) {
      setServerError(err instanceof Error ? err.message : String(err))
    } finally {
      setPending(false)
    }
  }

  return (
    <section className="auth-wrap">
      <div className="auth-side">
        <h1>Реєстрація</h1>
        <p className="lead">Акаунт потрібен лише для особистої історії перевірок. Аналіз доступний і без нього.</p>
        <p className="muted">Уже є акаунт? <Link to="/login">Увійдіть</Link></p>
      </div>
      <form className="auth-form" onSubmit={onSubmit} noValidate>
        <label>
          Ім'я (необов'язково)
          <input type="text" autoComplete="nickname" value={displayName} maxLength={64}
            onChange={(e) => setDisplayName(e.target.value)} placeholder="Олена" />
        </label>
        <label>
          Email
          <input type="email" autoComplete="email" value={email}
            onChange={(e) => { setEmail(e.target.value); clear('email') }} placeholder="name@example.com" />
          {errors.email && <span className="field-error">{errors.email}</span>}
        </label>
        <label>
          Пароль
          <input type="password" autoComplete="new-password" value={password}
            onChange={(e) => { setPassword(e.target.value); clear('password') }} />
          {errors.password && <span className="field-error">{errors.password}</span>}
        </label>
        <label>
          Повторіть пароль
          <input type="password" autoComplete="new-password" value={confirm}
            onChange={(e) => { setConfirm(e.target.value); clear('confirm') }} />
          {errors.confirm && <span className="field-error">{errors.confirm}</span>}
        </label>
        {serverError && <div className="error">{serverError}</div>}
        <button type="submit" disabled={pending}>{pending ? 'Створюємо…' : 'Створити акаунт'}</button>
      </form>
    </section>
  )
}
