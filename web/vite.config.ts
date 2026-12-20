import { fileURLToPath, URL } from 'node:url'
import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  resolve: { alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) } },
  test: { environment: 'jsdom', setupFiles: ['./src/test/setup.ts'], css: false },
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
