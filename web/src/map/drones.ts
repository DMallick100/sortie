/**
 * Drone markers live in their own CustomDataSource, separate from viewer.entities where routes
 * and zones are drawn. Each frame moves the existing markers in place instead of redrawing,
 * so routes are never wiped and the map doesn't flicker at 20 updates a second.
 */
import {
  Cartesian2,
  Cartesian3,
  Color,
  ConstantPositionProperty,
  ConstantProperty,
  CustomDataSource,
  LabelStyle,
  VerticalOrigin,
  type Entity,
  type Viewer,
} from 'cesium'
import type { FrameMessage, VehicleSnapshot, VehicleStatus } from '../sim/messages'

const DRONE_SIZE_PX = 16
const DRONE_OUTLINE_PX = 2
const LABEL_FONT = '13px system-ui, sans-serif'
const LABEL_OFFSET_PX = new Cartesian2(0, -14)
const LABEL_OUTLINE_PX = 3
/** Draw drones on top of terrain and buildings so they never vanish behind the globe surface. */
const ALWAYS_ON_TOP = Number.POSITIVE_INFINITY

export const STATUS_COLORS: Readonly<Record<VehicleStatus, Color>> = {
  waiting: Color.WHITE,
  flying: Color.LIME,
  returning: Color.GOLD,
  complete: Color.DODGERBLUE,
  battery_depleted: Color.ORANGERED,
  returned: Color.GOLDENROD,
  lost: Color.DARKGRAY,
}

const droneId = (assetId: string) => `drone|${assetId}`

export function createDroneLayer(viewer: Viewer): CustomDataSource {
  const layer = new CustomDataSource('drones')
  void viewer.dataSources.add(layer)
  return layer
}

/** Moves, recolors, adds, or removes markers so the layer matches the frame (null = no drones). */
export function showFrame(layer: CustomDataSource, frame: FrameMessage | null): void {
  const vehicles = frame?.vehicles ?? []
  const wanted = new Set(vehicles.map((v) => droneId(v.assetId)))
  layer.entities.values
    .filter((entity) => !wanted.has(entity.id))
    .forEach((entity) => layer.entities.remove(entity))
  vehicles.forEach((vehicle) => {
    const existing = layer.entities.getById(droneId(vehicle.assetId))
    if (existing) moveDrone(existing, vehicle)
    else layer.entities.add(newDrone(vehicle))
  })
}

function position(vehicle: VehicleSnapshot): Cartesian3 {
  return Cartesian3.fromDegrees(vehicle.lonDeg, vehicle.latDeg, vehicle.altM)
}

function moveDrone(entity: Entity, vehicle: VehicleSnapshot): void {
  ;(entity.position as ConstantPositionProperty).setValue(position(vehicle))
  ;(entity.point?.color as ConstantProperty | undefined)?.setValue(STATUS_COLORS[vehicle.status])
}

function newDrone(vehicle: VehicleSnapshot): Entity.ConstructorOptions {
  return {
    id: droneId(vehicle.assetId),
    position: new ConstantPositionProperty(position(vehicle)),
    point: {
      pixelSize: DRONE_SIZE_PX,
      color: new ConstantProperty(STATUS_COLORS[vehicle.status]),
      outlineColor: Color.WHITE,
      outlineWidth: DRONE_OUTLINE_PX,
      disableDepthTestDistance: ALWAYS_ON_TOP,
    },
    label: {
      text: vehicle.assetId,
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
