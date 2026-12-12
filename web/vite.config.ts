import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  resolve: { alias: { '@': '/src' } },
  server: {
    port: 5173,
    // The Help pages import ../docs/guides/*.md (outside web/); the dev server only serves
    // files under its root unless told otherwise.
    fs: { allow: ['.', '../docs/guides'] },
    proxy: {
      '/api': { target: 'http://localhost:8000', changeOrigin: true },
    },
  },
})
