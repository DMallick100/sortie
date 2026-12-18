/**
 * Manned aircraft in their own CustomDataSource: a small arrow pointing along each aircraft's
 * track, labeled with callsign and altitude. Drawn at ground level, like a radar scope: airliners
 * at 11 km would otherwise sit above the camera and vanish. The label carries the altitude.
 */
import {
  Cartesian2,
  Cartesian3,
  Color,
  ConstantPositionProperty,
  ConstantProperty,
  CustomDataSource,
  LabelStyle,
  Math as CesiumMath,
  VerticalOrigin,
  type Entity,
  type Viewer,
} from 'cesium'
import { aircraftLabel } from '../airspace/format'
import type { Aircraft } from '../airspace/traffic'

const ICON_SIZE_PX = 22
const ICON_COLOR = '#f5f5f5'
const ICON_OUTLINE = '#111111'
const ON_GROUND_COLOR = Color.GRAY
const LABEL_FONT = '12px system-ui, sans-serif'
const LABEL_OFFSET_PX = new Cartesian2(0, -14)
const LABEL_OUTLINE_PX = 3
const ALWAYS_ON_TOP = Number.POSITIVE_INFINITY

export function createAircraftLayer(viewer: Viewer): CustomDataSource {
  const layer = new CustomDataSource('aircraft')
  void viewer.dataSources.add(layer)
  return layer
}

/**
 * Makes the layer show exactly `aircraft` (an empty list clears it). Aircraft already drawn are
 * moved in place rather than re-created, so a 15 s refresh doesn't rebuild hundreds of entities.
 */
export function showAircraft(layer: CustomDataSource, aircraft: readonly Aircraft[]): void {
  const wanted = new Map(aircraft.map((plane) => [aircraftId(plane), plane]))
  const { entities } = layer
  entities.suspendEvents() // one redraw for the whole batch
  entities.values.filter((entity) => !wanted.has(entity.id)).forEach((entity) => entities.remove(entity))
  wanted.forEach((plane, id) => {
    const existing = entities.getById(id)
    if (existing) moveAircraft(existing, plane)
    else entities.add(newAircraft(id, plane))
  })
  entities.resumeEvents()
}

function aircraftId(plane: Aircraft): string {
  return `aircraft|${plane.icao24}`
}

function moveAircraft(entity: Entity, plane: Aircraft): void {
  entity.position = new ConstantPositionProperty(Cartesian3.fromDegrees(plane.lonDeg, plane.latDeg))
  if (entity.billboard) {
    entity.billboard.color = new ConstantProperty(iconColor(plane))
    entity.billboard.rotation = new ConstantProperty(trackRotation(plane))
  }
  if (entity.label) entity.label.text = new ConstantProperty(aircraftLabel(plane))
}

function newAircraft(id: string, plane: Aircraft): Entity.ConstructorOptions {
  return {
    id,
    position: Cartesian3.fromDegrees(plane.lonDeg, plane.latDeg),
    billboard: {
      image: arrowIcon(),
      width: ICON_SIZE_PX,
      height: ICON_SIZE_PX,
      color: iconColor(plane),
      // Rotate against true north (not the screen), so the arrow shows the real track.
      alignedAxis: Cartesian3.UNIT_Z,
      rotation: trackRotation(plane),
      disableDepthTestDistance: ALWAYS_ON_TOP,
    },
    label: {
      text: aircraftLabel(plane),
      font: LABEL_FONT,
      fillColor: Color.WHITE,
      outlineColor: Color.BLACK,
      outlineWidth: LABEL_OUTLINE_PX,
      style: LabelStyle.FILL_AND_OUTLINE,
      verticalOrigin: VerticalOrigin.BOTTOM,
      pixelOffset: LABEL_OFFSET_PX,
      disableDepthTestDistance: ALWAYS_ON_TOP,
    },
  }
}

function iconColor(plane: Aircraft): Color {
  return plane.onGround ? ON_GROUND_COLOR : Color.WHITE
}

function trackRotation(plane: Aircraft): number {
  return -CesiumMath.toRadians(plane.trackDeg ?? 0)
}

let cachedIcon: HTMLCanvasElement | null = null

/** A north-pointing arrowhead, drawn once and shared by every aircraft. */
function arrowIcon(): HTMLCanvasElement {
  if (cachedIcon) return cachedIcon
  const canvas = document.createElement('canvas')
  canvas.width = ICON_SIZE_PX
  canvas.height = ICON_SIZE_PX
  const ctx = canvas.getContext('2d')
  if (ctx) {
    const s = ICON_SIZE_PX
    ctx.beginPath()
    ctx.moveTo(s / 2, 1)
    ctx.lineTo(s - 3, s - 2)
    ctx.lineTo(s / 2, s * 0.7)
    ctx.lineTo(3, s - 2)
    ctx.closePath()
    ctx.fillStyle = ICON_COLOR
    ctx.strokeStyle = ICON_OUTLINE
    ctx.lineWidth = 2
    ctx.fill()
    ctx.stroke()
  }
  cachedIcon = canvas
  return canvas
}
