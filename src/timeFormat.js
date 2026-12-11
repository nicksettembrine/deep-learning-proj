// One way to write time across the app.
// A point in a recording is clock time from the start (6:04). A length is seconds under
// a minute (12 s) and decimal minutes from a minute up (3.7 min), like the activity summary.
export function clock(seconds) {
  const value = Math.round(Math.abs(seconds))
  return `${seconds < 0 ? '−' : ''}${Math.floor(value / 60)}:${String(value % 60).padStart(2, '0')}`
}

export function duration(seconds) {
  return seconds < 60 ? `${Math.round(seconds)} s` : `${(seconds / 60).toFixed(1)} min`
}
