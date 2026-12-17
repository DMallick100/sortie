import { useEffect, useRef, useState } from 'react'
import {
  Cartesian3,
  Color,
  Ion,
  OpenStreetMapImageryProvider,
  ImageryLayer,
  Viewer,
} from 'cesium'
import 'cesium/Build/Cesium/Widgets/widgets.css'
import type { Mission } from '../domain/mission'

const ROUTE_WIDTH_PX = 3
const WAYPOINT_SIZE_PX = 8

interface MissionMapProps {
  readonly mission: Mission
}

/** 3D globe showing a mission's routes. Uses OpenStreetMap unless a Cesium ion token is set. */
export function MissionMap({ mission }: MissionMapProps) {
  const containerRef = useRef<HTMLDivElement>(null)
  const [mapError, setMapError] = useState<string | null>(null)

  useEffect(() => {
    if (!containerRef.current) return
    const ionToken = import.meta.env.VITE_CESIUM_ION_TOKEN
    if (ionToken) Ion.defaultAccessToken = ionToken

    let viewer: Viewer
    try {
      viewer = createViewer(containerRef.current, ionToken)
    } catch (error) {
      console.error('Failed to create the 3D map', error)
      setMapError('The 3D map could not start. This browser may not support WebGL.')
      return
    }

    mission.routes.forEach((route) => {
      const positions = route.waypoints.map((wp) =>
        Cartesian3.fromDegrees(wp.lonDeg, wp.latDeg, wp.altM),
      )
      viewer.entities.add({
        name: route.assetId,
        polyline: { positions, width: ROUTE_WIDTH_PX, material: Color.CYAN },
      })
      positions.forEach((position, i) =>
        viewer.entities.add({
          name: `${route.assetId} WP${i}`,
          position,
          point: { pixelSize: WAYPOINT_SIZE_PX, color: Color.YELLOW },
        }),
      )
    })
    void viewer.zoomTo(viewer.entities)

    return () => viewer.destroy()
  }, [mission])

  if (mapError) return <p role="alert" style={{ color: '#fff', padding: 24 }}>{mapError}</p>
  return <div ref={containerRef} style={{ position: 'absolute', inset: 0 }} />
}

function createViewer(container: HTMLElement, ionToken: string | undefined): Viewer {
  return new Viewer(container, {
    baseLayer: ionToken
      ? undefined
      : new ImageryLayer(new OpenStreetMapImageryProvider({ url: 'https://tile.openstreetmap.org/' })),
    baseLayerPicker: false,
    geocoder: false,
    timeline: false,
    animation: false,
  })
}
