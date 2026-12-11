// Turns the model's window predictions into the numbers a patient or therapist reads.
// Each window is 4 seconds. A walk is at least 3 windows in a row (12 s) predicted as
// walking, so one stray window does not split or create a walk.
export function summarize(windows) {
  const minutesOf = (code) => (windows.filter((w) => w.pred === code).length * 4) / 60
  const walks = []
  let run = 0
  for (const w of [...windows, { pred: null }]) {
    if (w.pred === 1) { run += 1; continue }
    if (run >= 3) walks.push((run * 4) / 60)
    run = 0
  }
  return {
    walking: minutesOf(1),
    stairs: minutesOf(2) + minutesOf(3),
    driving: minutesOf(4),
    walks: walks.length,
    longestWalk: walks.length ? Math.max(...walks) : 0,
    recorded: (windows.length * 4) / 60,
  }
}

// The same numbers as a small CSV, one measure per row, so they can go into a study
// spreadsheet. Each row says how the number was computed.
export function summaryCsv(windows, recording, model, accuracy) {
  const t = summarize(windows)
  const rows = [
    ['recording', 'model', 'measure', 'value', 'unit', 'definition'],
    [recording, model, 'Recorded time', t.recorded.toFixed(1), 'min', 'Number of 4-s windows x 4 s'],
    [recording, model, 'Walking', t.walking.toFixed(1), 'min', 'Windows predicted as walking'],
    [recording, model, 'Stairs (up + down)', t.stairs.toFixed(1), 'min', 'Windows predicted as descending or ascending stairs'],
    [recording, model, 'Driving', t.driving.toFixed(1), 'min', 'Windows predicted as driving'],
    [recording, model, 'Walking bouts', String(t.walks), 'count', '3 or more walking windows in a row (12 s or more)'],
    [recording, model, 'Longest bout', t.walks ? t.longestWalk.toFixed(1) : '', 'min', 'Longest walking bout'],
  ]
  if (accuracy !== null && accuracy !== undefined) {
    rows.push([recording, model, 'Agreement with labels', (accuracy * 100).toFixed(1), '%', 'Labeled windows where the prediction matches the label'])
  }
  const cell = (v) => (/[",\n]/.test(v) ? `"${v.replaceAll('"', '""')}"` : v)
  return rows.map((r) => r.map(cell).join(',')).join('\n') + '\n'
}
