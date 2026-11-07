import { NavLink, Outlet } from 'react-router-dom'

const links = [
  { to: '/', label: 'Аналіз' },
  { to: '/compare', label: 'Порівняння' },
  { to: '/research', label: 'Дослідження' },
  { to: '/dataset', label: 'Датасет' },
  { to: '/history', label: 'Історія' },
  { to: '/batch', label: 'Пакетний аналіз' },
]

export function Layout() {
  return (
    <div className="app">
      <header className="navbar">
        <span className="logo">🔎 Детектор чуток</span>
        <nav>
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
    </div>
  )
}
