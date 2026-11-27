import { BrowserRouter, Route, Routes } from 'react-router-dom'
import { RequireAuth } from './auth/RequireAuth'
import { Layout } from './components/Layout'
import { AboutPage } from './pages/AboutPage'
import { AnalyzePage } from './pages/AnalyzePage'
import { BatchPage } from './pages/BatchPage'
import { ComparePage } from './pages/ComparePage'
import { DatasetPage } from './pages/DatasetPage'
import { HistoryPage } from './pages/HistoryPage'
import { LoginPage } from './pages/LoginPage'
import { RegisterPage } from './pages/RegisterPage'
import { ResearchPage } from './pages/ResearchPage'

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<AnalyzePage />} />
          <Route path="compare" element={<ComparePage />} />
          <Route path="research" element={<ResearchPage />} />
          <Route path="dataset" element={<DatasetPage />} />
          <Route path="batch" element={<BatchPage />} />
          <Route path="about" element={<AboutPage />} />
          <Route path="login" element={<LoginPage />} />
          <Route path="register" element={<RegisterPage />} />
          {/* Історія — лише для авторизованих / History — signed-in users only */}
          <Route path="history" element={<RequireAuth><HistoryPage /></RequireAuth>} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}
