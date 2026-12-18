/**
 * Manned aircraft in their own CustomDataSource: a small arrow pointing along each aircraft's
 * track, labeled with callsign and altitude. Drawn at ground level, like a radar scope: airliners
 * at 11 km would otherwise sit above the camera and vanish. The label carries the altitude.
 */
import {
  Cartesian2,
  Cartesian3,
  Color,
  CustomDataSource,
  LabelStyle,
  Math as CesiumMath,
  VerticalOrigin,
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

/** Replaces the layer's aircraft with `aircraft` (an empty list clears it). */
export function showAircraft(layer: CustomDataSource, aircraft: readonly Aircraft[]): void {
  layer.entities.suspendEvents() // one redraw for the whole batch
  layer.entities.removeAll()
  const icon = arrowIcon()
  aircraft.forEach((plane) =>
    layer.entities.add({
      id: `aircraft|${plane.icao24}`,
      position: Cartesian3.fromDegrees(plane.lonDeg, plane.latDeg),
      billboard: {
        image: icon,
        width: ICON_SIZE_PX,
        height: ICON_SIZE_PX,
        color: plane.onGround ? ON_GROUND_COLOR : Color.WHITE,
        // Rotate against true north (not the screen), so the arrow shows the real track.
        alignedAxis: Cartesian3.UNIT_Z,
        rotation: -CesiumMath.toRadians(plane.trackDeg ?? 0),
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
    }),
  )
  layer.entities.resumeEvents()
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
