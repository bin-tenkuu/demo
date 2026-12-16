import vue from '@vitejs/plugin-vue'
import {defineConfig} from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [vue()],
  server: {
    proxy: {
      '/file': 'http://localhost:9999',
      '/FormulaTask': 'http://localhost:9999',
      '/api': 'http://localhost:9999',
    },
  },
})
