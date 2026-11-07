import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // Проксі на C# API, щоб не морочитись з CORS у dev / Proxy to the C# API to avoid CORS in dev
    proxy: {
      '/api': 'http://localhost:5000',
    },
  },
})
