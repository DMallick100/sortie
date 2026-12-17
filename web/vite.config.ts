import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// Cesium loads workers and assets at runtime from here; scripts/copy-cesium-assets.mjs
// puts them in public/cesium on install.
const CESIUM_BASE_URL = '/cesium'

export default defineConfig({
  plugins: [react()],
  define: {
    CESIUM_BASE_URL: JSON.stringify(CESIUM_BASE_URL),
  },
  test: {
    environment: 'node',
    include: ['src/**/*.test.ts'],
  },
})
