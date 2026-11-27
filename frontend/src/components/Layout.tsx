import { Link, NavLink, Outlet, useNavigate } from 'react-router-dom'
import { useAuth } from '../auth/AuthContext'

export function Layout() {
  const { user, logout } = useAuth()
  const navigate = useNavigate()

  const links = [
    { to: '/', label: 'Аналіз' },
    { to: '/compare', label: 'Порівняння' },
    { to: '/research', label: 'Дослідження' },
    { to: '/dataset', label: 'Датасет' },
    { to: '/batch', label: 'Пакетний аналіз' },
    // Історія — лише після входу / History — only when signed in
    ...(user ? [{ to: '/history', label: 'Історія' }] : []),
  ]

  const onLogout = async () => {
    await logout()
    navigate('/')
  }

  return (
    <div className="app">
      <header className="header">
        <div className="header-top">
          <div className="left">
            <NavLink to="/about">Про нас</NavLink>
            <NavLink to="/research">Модель</NavLink>
            <NavLink to="/dataset">Дані</NavLink>
          </div>
          <Link to="/" className="logo">Rumor Lab</Link>
          <div className="right">
            {user ? (
              <>
                <span className="user-chip">{user.displayName}</span>
                <button className="secondary small" onClick={onLogout}>Вийти</button>
              </>
            ) : (
              <>
                <Link to="/register">Реєстрація</Link>
                <button className="small" onClick={() => navigate('/login')}>Увійти</button>
              </>
            )}
          </div>
        </div>
        <nav className="nav">
          {links.map((l) => (
            <NavLink key={l.to} to={l.to} end={l.to === '/'}>
              {l.label}
            </NavLink>
          ))}
        </nav>
      </header>
      <main className="container">
        <Outlet />
      </main>
      <footer className="footer">Rumor Lab · курсова робота · виявлення чуток методами машинного навчання</footer>
    </div>
  )
}
