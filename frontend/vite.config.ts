import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

const backend = 'http://127.0.0.1:8000'
const local = {
  host: '127.0.0.1',
  port: 5173,
  strictPort: true,
  proxy: { '/api': backend, '/readyz': backend },
}

export default defineConfig({
  plugins: [vue()],
  server: local,
  preview: local,
})
