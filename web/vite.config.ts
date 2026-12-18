import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// Cesium loads workers and assets at runtime from here; scripts/copy-cesium-assets.mjs
// puts them in public/cesium on install.
const CESIUM_BASE_URL = '/cesium'
// The Python rehearsal server (make sim-server). The browser connects same-origin and Vite
// forwards the WebSocket and /api requests, so there is no CORS to configure. Override with
// SIM_SERVER_URL. If the sim is down, Vite answers /api requests with 502, which the app shows
// as "Start the simulator".
const SIM_SERVER_URL = process.env.SIM_SERVER_URL ?? 'http://localhost:8000'

export default defineConfig({
  plugins: [react()],
  define: {
    CESIUM_BASE_URL: JSON.stringify(CESIUM_BASE_URL),
  },
  server: {
    proxy: {
      '/api': SIM_SERVER_URL,
      '/ws/rehearse': {
        target: SIM_SERVER_URL,
        ws: true,
        // If the sim isn't running, hang up on the browser right away. Otherwise its socket
        // waits forever and the app can't tell the user to start the server.
        configure: (proxy) => {
          proxy.on('error', (_error, _request, socket) => socket.destroy())
        },
      },
    },
  },
  test: {
    environment: 'node',
    include: ['src/**/*.test.ts'],
  },
})
