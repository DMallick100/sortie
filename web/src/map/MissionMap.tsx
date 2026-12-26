import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import {
  Cartesian2,
  Cartesian3,
  Color,
  ImageryLayer,
  Ion,
  Math as CesiumMath,
  OpenStreetMapImageryProvider,
  ScreenSpaceEventHandler,
  ScreenSpaceEventType,
  Viewer,
  type CustomDataSource,
  type Entity,
} from 'cesium'
import 'cesium/Build/Cesium/Widgets/widgets.css'
import type { Mission } from '../domain/mission'
import type { FailurePoint } from '../analysis/report'
import type { Conflict } from '../airspace/report'
import type { Aircraft } from '../airspace/traffic'
import type { ViewRect } from '../airspace/viewport'
import type { FrameMessage } from '../sim/messages'
import { createAircraftLayer, showAircraft } from './aircraft'
import { createConflictLayer, showConflicts } from './conflicts'
import { parseDevView } from './devView'
import { createDroneLayer, showFrame } from './drones'
import { createFailureLayer, showFailures } from './failures'
import { watchView } from './viewWatch'

const ROUTE_WIDTH_PX = 3
const WAYPOINT_SIZE_PX = 10
const SELECTED_ROUTE_COLOR = Color.CYAN
const OTHER_ROUTE_COLOR = Color.CYAN.withAlpha(0.4)
const ZONE_FILL = Color.RED.withAlpha(0.3)
const WAYPOINT_ID_PREFIX = 'wp|'
/** Right-click hit area around the cursor, so small waypoint dots are easy to hit. */
const PICK_TOLERANCE_PX = 12
const METERS_PER_KM = 1000
const MAP_UNAVAILABLE_MESSAGE = 'The 3D map could not start. This browser may not support WebGL.'

interface MissionMapProps {
  readonly mission: Mission
  readonly selectedAssetId: string | null
  /** Latest rehearsal frame; its drones are drawn on top of the routes. Null hides them. */
  readonly frame: FrameMessage | null
  /** Monte Carlo failure locations, drawn as small dots by cause. Empty hides them. */
  readonly failurePoints: readonly FailurePoint[]
  /** Manned traffic in view, drawn as arrows along each track. Empty hides it. */
  readonly aircraft: readonly Aircraft[]
  /** Conflicts from the latest check, ringed at their closest approach. Empty hides them. */
  readonly conflicts: readonly Conflict[]
  readonly onAddWaypoint: (latDeg: number, lonDeg: number) => void
  readonly onRemoveWaypoint: (assetId: string, index: number) => void
  /** What the camera shows, reported once it settles; null when it sees no ground. */
  readonly onViewChange: (rect: ViewRect | null) => void
}

/**
 * 3D globe: draws routes, keep-out zones, rehearsal drones, Monte Carlo failure points, air
 * traffic, and airspace conflicts (each overlay in its own layer).
 * Left-click adds a waypoint, right-click deletes one.
 */
export function MissionMap(props: MissionMapProps) {
  const viewerRef = useRef<Viewer | null>(null)
  const dronesRef = useRef<CustomDataSource | null>(null)
  const failuresRef = useRef<CustomDataSource | null>(null)
  const aircraftRef = useRef<CustomDataSource | null>(null)
  const conflictsRef = useRef<CustomDataSource | null>(null)
  const [mapError, setMapError] = useState<string | null>(null)
  // Click handlers are set up once; this ref lets them always call the latest props.
  const propsRef = useRef(props)
  useLayoutEffect(() => {
    propsRef.current = props
  })

  // 1. The viewer lives exactly as long as its container element: a ref callback creates it
  // when the div is attached (before the effects below run) and its cleanup destroys it.
  // If WebGL is unavailable, creation throws and the map is replaced by a readable message.
  const attachViewer = useCallback((container: HTMLDivElement | null) => {
    if (!container) return
    let viewer: Viewer
    try {
      viewer = createViewer(container)
    } catch (error) {
      console.error('Failed to create the 3D map', error)
      setMapError(MAP_UNAVAILABLE_MESSAGE)
      return
    }
    viewerRef.current = viewer
    dronesRef.current = createDroneLayer(viewer)
    failuresRef.current = createFailureLayer(viewer)
    aircraftRef.current = createAircraftLayer(viewer)
    conflictsRef.current = createConflictLayer(viewer)
    const handler = attachClickHandlers(viewer, propsRef)
    applyDevView(viewer, window.location.search)
    const stopWatchingView = watchView(viewer, (rect) => propsRef.current.onViewChange(rect))
    return () => {
      stopWatchingView()
      handler.destroy()
      viewer.destroy()
      viewerRef.current = null
      dronesRef.current = null
      failuresRef.current = null
      aircraftRef.current = null
      conflictsRef.current = null
    }
  }, [])

  // 2. Redraw everything whenever the mission or selection changes.
  const { mission, selectedAssetId } = props
  useEffect(() => {
    const viewer = viewerRef.current
    if (!viewer) return
    drawMission(viewer, mission, selectedAssetId)
  }, [mission, selectedAssetId])

  // 3. Fly to a mission when a new one is loaded (not on every edit).
  useEffect(() => {
    const viewer = viewerRef.current
    if (viewer && viewer.entities.values.length > 0) void viewer.zoomTo(viewer.entities)
  }, [mission.name])

  // 4. Move the drones to the latest rehearsal frame. Routes above are left alone.
  const { frame } = props
  useEffect(() => {
    if (dronesRef.current) showFrame(dronesRef.current, frame)
  }, [frame])

  // 5. Show the latest analysis's failure locations; an empty list clears them.
  const { failurePoints } = props
  useEffect(() => {
    if (failuresRef.current) showFailures(failuresRef.current, failurePoints)
  }, [failurePoints])

  // 6. Air traffic (updated in place) and conflict highlights (replaced wholesale).
  const { aircraft, conflicts } = props
  useEffect(() => {
    if (aircraftRef.current) showAircraft(aircraftRef.current, aircraft)
  }, [aircraft])
  useEffect(() => {
    if (conflictsRef.current) showConflicts(conflictsRef.current, conflicts)
  }, [conflicts])

  if (mapError) return <p role="alert" style={{ color: '#fff', padding: 24 }}>{mapError}</p>
  return <div ref={attachViewer} style={{ position: 'absolute', inset: 0 }} />
}

/** Dev builds only: `?view=lat,lon,heightKm` starts the camera there (see devView.ts). */
function applyDevView(viewer: Viewer, search: string): void {
  const view = import.meta.env.DEV ? parseDevView(search) : null
  if (!view) return
  viewer.camera.setView({
    destination: Cartesian3.fromDegrees(view.lonDeg, view.latDeg, view.heightKm * METERS_PER_KM),
  })
}

function createViewer(container: HTMLElement): Viewer {
  const ionToken = import.meta.env.VITE_CESIUM_ION_TOKEN
  if (ionToken) Ion.defaultAccessToken = ionToken
  const viewer = new Viewer(container, {
    baseLayer: ionToken
      ? undefined
      : new ImageryLayer(new OpenStreetMapImageryProvider({ url: 'https://tile.openstreetmap.org/' })),
    baseLayerPicker: false,
    geocoder: false,
    timeline: false,
    animation: false,
    selectionIndicator: false,
    infoBox: false,
  })
  // Cesium zooms on double-click by default; that fights with click-to-add.
  viewer.screenSpaceEventHandler.removeInputAction(ScreenSpaceEventType.LEFT_DOUBLE_CLICK)
  return viewer
}

function attachClickHandlers(
  viewer: Viewer,
  propsRef: React.RefObject<MissionMapProps>,
): ScreenSpaceEventHandler {
  const handler = new ScreenSpaceEventHandler(viewer.scene.canvas)

  handler.setInputAction(({ position }: { position: Cartesian2 }) => {
    // Turn the screen pixel into a point on the globe's surface.
    const point = viewer.camera.pickEllipsoid(position, viewer.scene.globe.ellipsoid)
    if (!point) return
    const carto = viewer.scene.globe.ellipsoid.cartesianToCartographic(point)
    propsRef.current.onAddWaypoint(
      CesiumMath.toDegrees(carto.latitude),
      CesiumMath.toDegrees(carto.longitude),
    )
  }, ScreenSpaceEventType.LEFT_CLICK)

  handler.setInputAction(({ position }: { position: Cartesian2 }) => {
    const picked = viewer.scene.pick(position, PICK_TOLERANCE_PX, PICK_TOLERANCE_PX) as
      | { id?: Entity }
      | undefined
    const id = picked?.id?.id
    if (!id?.startsWith(WAYPOINT_ID_PREFIX)) return
    const [, assetId, index] = id.split('|')
    propsRef.current.onRemoveWaypoint(assetId, Number(index))
  }, ScreenSpaceEventType.RIGHT_CLICK)

  return handler
}

/** Clears the map and draws the mission from scratch. Simple, and fast enough for dozens of routes. */
function drawMission(viewer: Viewer, mission: Mission, selectedAssetId: string | null): void {
  viewer.entities.removeAll()

  mission.keepOutZones.forEach((zone) =>
    viewer.entities.add({
      name: zone.id,
      polygon: {
        hierarchy: Cartesian3.fromDegreesArray(zone.polygon.flatMap(([lat, lon]) => [lon, lat])),
        height: zone.floorM,
        extrudedHeight: zone.ceilingM,
        material: ZONE_FILL,
        outline: true,
        outlineColor: Color.RED,
      },
    }),
  )

  mission.routes.forEach((route) => {
    const isSelected = route.assetId === selectedAssetId
    const positions = route.waypoints.map((wp) => Cartesian3.fromDegrees(wp.lonDeg, wp.latDeg, wp.altM))
    if (positions.length >= 2) {
      viewer.entities.add({
        name: route.assetId,
        polyline: {
          positions,
          width: ROUTE_WIDTH_PX,
          material: isSelected ? SELECTED_ROUTE_COLOR : OTHER_ROUTE_COLOR,
        },
      })
    }
    positions.forEach((position, i) =>
      viewer.entities.add({
        id: `${WAYPOINT_ID_PREFIX}${route.assetId}|${i}`,
        position,
        point: { pixelSize: WAYPOINT_SIZE_PX, color: isSelected ? Color.YELLOW : Color.GRAY },
      }),
    )
  })
}
