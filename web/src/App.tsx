import { MissionMap } from './map/MissionMap'
import type { Mission } from './domain/mission'

// Placeholder mission near Purdue's airport (KLAF) until KML import lands (day 2).
const DEMO_MISSION: Mission = {
  name: 'demo',
  keepOutZones: [],
  routes: [
    {
      assetId: 'uas-1',
      waypoints: [
        { latDeg: 40.4123, lonDeg: -86.9369, altM: 120, tSec: 0 },
        { latDeg: 40.4300, lonDeg: -86.9100, altM: 150, tSec: 120 },
        { latDeg: 40.4450, lonDeg: -86.9300, altM: 150, tSec: 240 },
      ],
    },
  ],
}

export default function App() {
  return <MissionMap mission={DEMO_MISSION} />
}
