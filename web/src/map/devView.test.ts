import { describe, expect, it } from 'vitest'
import { parseDevView } from './devView'

describe('parseDevView', () => {
  it('reads lat,lon,heightKm', () => {
    expect(parseDevView('?view=37.33,-121.89,60')).toEqual({ latDeg: 37.33, lonDeg: -121.89, heightKm: 60 })
  })

  it.each(['', '?view=', '?view=1,2', '?view=a,b,c', '?view=95,0,10', '?view=0,190,10', '?view=0,0,0'])(
    'ignores %s',
    (search) => {
      expect(parseDevView(search)).toBeNull()
    },
  )
})
