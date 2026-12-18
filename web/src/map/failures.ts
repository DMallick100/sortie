/**
 * Monte Carlo failure locations, one small dot per failure, colored by cause. They live in their
 * own CustomDataSource, so drawing or clearing them never touches routes, zones, or drones.
 */
import { Cartesian3, Color, CustomDataSource, type Viewer } from 'cesium'
import type { FailureCause, FailurePoint } from '../analysis/report'
import { formatClock } from '../sim/format'
import { CAUSE_LABELS } from '../analysis/format'

const POINT_SIZE_PX = 8
const RING_PX = 2
const RING_COLOR = Color.fromCssColorString('#191919')
const ALWAYS_ON_TOP = Number.POSITIVE_INFINITY

/** Dark-mode categorical slots 1-5 (validated for CVD); keep in sync with .cause-* in App.css. */
export const CAUSE_COLORS: Readonly<Record<FailureCause, Color>> = {
  lost: Color.fromCssColorString('#338ced'),
  returned: Color.fromCssColorString('#e76624'),
  battery: Color.fromCssColorString('#00a888'),
  zone_violation: Color.fromCssColorString('#d28e05'),
  incomplete: Color.fromCssColorString('#e24d8b'),
}

export function createFailureLayer(viewer: Viewer): CustomDataSource {
  const layer = new CustomDataSource('failures')
  void viewer.dataSources.add(layer)
  return layer
}

/** Replaces whatever the layer showed with `points` (an empty list clears it). */
export function showFailures(layer: CustomDataSource, points: readonly FailurePoint[]): void {
  layer.entities.suspendEvents() // one redraw for the whole batch, not one per point
  layer.entities.removeAll()
  points.forEach((point) =>
    layer.entities.add({
      name: `${CAUSE_LABELS[point.cause]}: ${point.assetId} at ${formatClock(point.tSec)}`,
      // On the ground: a failure location is a map position; altitude would hide it in 2D views.
      position: Cartesian3.fromDegrees(point.lonDeg, point.latDeg),
      point: {
        pixelSize: POINT_SIZE_PX,
        color: CAUSE_COLORS[point.cause],
        outlineColor: RING_COLOR,
        outlineWidth: RING_PX,
        disableDepthTestDistance: ALWAYS_ON_TOP,
      },
    }),
  )
  layer.entities.resumeEvents()
}
