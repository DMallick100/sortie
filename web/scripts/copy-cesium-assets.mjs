// Copies Cesium's runtime files (workers, assets, widgets) into public/cesium,
// where CESIUM_BASE_URL points, so they are served in both dev and build.
import { cpSync, existsSync, rmSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = join(dirname(fileURLToPath(import.meta.url)), '..')
const source = join(root, 'node_modules', 'cesium', 'Build', 'Cesium')
const target = join(root, 'public', 'cesium')

if (!existsSync(source)) {
  console.error(`Cesium build not found at ${source}; run npm install first.`)
  process.exit(1)
}

rmSync(target, { recursive: true, force: true })
for (const dir of ['Workers', 'ThirdParty', 'Assets', 'Widgets']) {
  cpSync(join(source, dir), join(target, dir), { recursive: true })
}
console.log(`Copied Cesium assets to ${target}`)
