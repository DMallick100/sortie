import { useEffect, useRef } from 'react'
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

  useEffect(() => {
    if (!containerRef.current) return
    const ionToken = import.meta.env.VITE_CESIUM_ION_TOKEN
    if (ionToken) Ion.defaultAccessToken = ionToken

    const viewer = new Viewer(containerRef.current, {
      baseLayer: ionToken
        ? undefined
        : new ImageryLayer(new OpenStreetMapImageryProvider({ url: 'https://tile.openstreetmap.org/' })),
      baseLayerPicker: false,
      geocoder: false,
      timeline: false,
      animation: false,
    })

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

  return <div ref={containerRef} style={{ position: 'absolute', inset: 0 }} />
}
