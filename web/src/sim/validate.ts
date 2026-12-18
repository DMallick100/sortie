/**
 * Shape checks for JSON from the simulator. Everything from the network is `unknown` until one
 * of these has looked at it; a bad shape throws ServerMessageError with a readable message.
 */

export class ServerMessageError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'ServerMessageError'
  }
}

export type Json = Readonly<Record<string, unknown>>

export function asObject(value: unknown, what: string): Json {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    throw new ServerMessageError(`Expected ${what} to be an object`)
  }
  return value as Json
}

export function num(obj: Json, key: string): number {
  const value = obj[key]
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new ServerMessageError(`Expected ${key} to be a number`)
  }
  return value
}

/** A number, or null when the server says the value is unknown. */
export function optNum(obj: Json, key: string): number | null {
  return obj[key] === null ? null : num(obj, key)
}

export function optStr(obj: Json, key: string): string | null {
  return obj[key] === null ? null : str(obj, key)
}

export function bool(obj: Json, key: string): boolean {
  const value = obj[key]
  if (typeof value !== 'boolean') throw new ServerMessageError(`Expected ${key} to be true or false`)
  return value
}

export function str(obj: Json, key: string): string {
  const value = obj[key]
  if (typeof value !== 'string') throw new ServerMessageError(`Expected ${key} to be a string`)
  return value
}

export function list<T>(obj: Json, key: string, parse: (value: unknown) => T): readonly T[] {
  const value = obj[key]
  if (!Array.isArray(value)) throw new ServerMessageError(`Expected ${key} to be a list`)
  return value.map(parse)
}

/** One of a fixed set of string values, e.g. a status or a cause. */
export function oneOf<T extends string>(
  obj: Json,
  key: string,
  allowed: readonly T[],
  what: string = key,
): T {
  const value = obj[key]
  const known = allowed.find((option) => option === value)
  if (!known) throw new ServerMessageError(`Unknown ${what}: ${String(value)}`)
  return known
}
