# Day 2: KML/KMZ import and editing

<sub>[README](../README.md) · next: [day-04](day-04.md)</sub>

Goal: a planner can drop a `.kml` or `.kmz` file on the map and see its routes and keep-out
zones, then add or delete waypoints by clicking. This is how LEAP ingests mission data
("open GIS formats, including KML and KMZ"), so it is worth knowing cold.

## Part A: the parser (`web/src/import/kml.ts`), test-driven

Run the tests in watch mode and make them go green one at a time:

```bash
cd web && npx vitest src/import
```

### What you need to know about KML

- It's XML. The parts you care about are `<Placemark>` elements, which can sit anywhere:
  directly under `<Document>` or nested inside any number of `<Folder>`s.
- A Placemark holds one geometry. `<LineString>` is a path (your route), `<Polygon>` is an
  area (your keep-out zone), `<Point>` is a pin (ignore it today).
- `<coordinates>` is whitespace-separated tuples, **`lon,lat[,alt]`. Longitude comes first.**
  This is the most common KML bug there is; the tests check it.
- A Polygon's ring repeats its first point at the end to close it. Your zone format doesn't.
- KML has no timing, so you compute `tSec` yourself: distance along the route ÷ cruise speed.
- A `.kmz` is just a zip file with a `doc.kml` inside (plus icons and so on).

### Rules (each one has a test)

1. Every `LineString` placemark becomes a `Route`; its `assetId` is the placemark's `<name>`,
   or `route-N` (N counts routes, starting at 1) when there is none.
2. Missing altitude is 0. `tSec` is 0 at the first waypoint, then cumulative
   `haversineM` distance ÷ `cruiseSpeedMps` (default 15).
3. Every `Polygon` placemark becomes a `KeepOutZone`: `id` from `<name>` or `zone-N`, the
   outer ring as `[lat, lon]` pairs without the closing duplicate, `floorM`/`ceilingM` from
   `<ExtendedData><Data name="floorM">`, defaulting to 0 and `DEFAULT_CEILING_M`.
4. Mission name is the `<Document>`'s `<name>`, or `"Imported mission"`.
5. Throw `KmlParseError` for: malformed XML, a non-numeric coordinate, no routes and no
   zones (`no routes or zones`), or a route that fails `validateRoute` (include its message).
6. `parseKmz` unzips (use `unzipSync` and `strFromU8` from `fflate`), reads `doc.kml` or else
   the first `.kml` file, and throws `KmlParseError` if there's none or it isn't a zip.

### Hints (try without them first)

- `new DOMParser().parseFromString(text, 'application/xml')`. A malformed document doesn't
  throw: it returns a document containing a `<parsererror>` element.
- `doc.getElementsByTagName('Placemark')` finds them at any depth, so folders come for free.
- A placemark's own `<name>` is a direct child. `getElementsByTagName('name')` would also find
  names deeper down, so check `children` instead.
- Keep it immutable: build arrays with `map`/`reduce` rather than pushing into shared state.

## Part B: the UI (no tests; check it by hand)

1. Drag a `.kml`/`.kmz` file onto the map (or use a file picker) and call your parser.
   Show `KmlParseError` messages to the user; don't swallow them.
2. Draw keep-out zones as translucent red extruded polygons from `floorM` to `ceilingM`
   (Cesium `polygon` with `height` and `extrudedHeight`).
3. Click the globe to append a waypoint to the selected route; right-click a waypoint to
   delete it. Use `ScreenSpaceEventHandler` and `viewer.scene.pickPosition`/`camera.pickEllipsoid`.
4. Keep the mission in React state, replaced (never mutated) on every edit.

Done when: the tests are green, `fixtures/sample-mission.kml` loads and looks right on the
map, and you can explain why longitude comes first and how `tSec` is computed.

## Questions to be ready for (interview prep)

- Why compute `tSec` at import instead of storing speed per route? What breaks when
  routes have different speeds?
- What should happen with a 10,000-point route someone exports from Google Earth?
- KML is a mapping format, not a mission format. What would you lose converting to it and back?
