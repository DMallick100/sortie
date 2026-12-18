/**
 * Conflict highlights in their own CustomDataSource: a ring at each conflict's closest approach
 * (zone entry point for zones), labeled with who and when. Cleared when results go stale.
 */
import { Cartesian2, Cartesian3, Color, CustomDataSource, LabelStyle, VerticalOrigin, type Viewer } from 'cesium'
import type { Conflict, ConflictKind } from '../airspace/report'
import { formatClock } from '../sim/format'

const RING_SIZE_PX = 18
const RING_WIDTH_PX = 3
const LABEL_FONT = '12px system-ui, sans-serif'
const LABEL_OFFSET_PX = new Cartesian2(0, -16)
const LABEL_OUTLINE_PX = 3
const ALWAYS_ON_TOP = Number.POSITIVE_INFINITY

/** Keep in sync with .conflict-* in App.css. */
export const CONFLICT_COLORS: Readonly<Record<ConflictKind, Color>> = {
  aircraft: Color.fromCssColorString('#ff5a5f'),
  drone: Color.fromCssColorString('#ffb020'),
  zone: Color.fromCssColorString('#d94cff'),
}

export function createConflictLayer(viewer: Viewer): CustomDataSource {
  const layer = new CustomDataSource('conflicts')
  void viewer.dataSources.add(layer)
  return layer
}

/** Replaces the layer's highlights with `conflicts` (an empty list clears it). */
export function showConflicts(layer: CustomDataSource, conflicts: readonly Conflict[]): void {
  layer.entities.suspendEvents()
  layer.entities.removeAll()
  conflicts.forEach((conflict) =>
    layer.entities.add({
      id: `conflict|${conflict.id}`,
      position: Cartesian3.fromDegrees(conflict.closest.lonDeg, conflict.closest.latDeg, conflict.closest.altM),
      point: {
        pixelSize: RING_SIZE_PX,
        color: Color.TRANSPARENT,
        outlineColor: CONFLICT_COLORS[conflict.kind],
        outlineWidth: RING_WIDTH_PX,
        disableDepthTestDistance: ALWAYS_ON_TOP,
      },
      label: {
        text: `${conflict.assetId} × ${conflict.other} ${formatClock(conflict.closest.tSec)}`,
        font: LABEL_FONT,
        fillColor: CONFLICT_COLORS[conflict.kind],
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
