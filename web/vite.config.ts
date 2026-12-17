import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'
import { viteStaticCopy } from 'vite-plugin-static-copy'

const CESIUM_SOURCE = 'node_modules/cesium/Build/Cesium'
const CESIUM_BASE_URL = '/cesium'

// Cesium loads its workers, assets, and widgets at runtime from CESIUM_BASE_URL.
export default defineConfig({
  plugins: [
    react(),
    viteStaticCopy({
      targets: ['Workers', 'ThirdParty', 'Assets', 'Widgets'].map((dir) => ({
        src: `${CESIUM_SOURCE}/${dir}`,
        dest: CESIUM_BASE_URL.slice(1),
      })),
    }),
  ],
  define: {
    CESIUM_BASE_URL: JSON.stringify(CESIUM_BASE_URL),
  },
  test: {
    environment: 'node',
    include: ['src/**/*.test.ts'],
  },
})
