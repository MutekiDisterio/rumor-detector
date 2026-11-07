import { BrowserRouter, Route, Routes } from 'react-router-dom'
import { Layout } from './components/Layout'
import { AnalyzePage } from './pages/AnalyzePage'
import { BatchPage } from './pages/BatchPage'
import { ComparePage } from './pages/ComparePage'
import { DatasetPage } from './pages/DatasetPage'
import { HistoryPage } from './pages/HistoryPage'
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
          <Route path="history" element={<HistoryPage />} />
          <Route path="batch" element={<BatchPage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}
