import { useMemo, useState } from 'react'
import { WALK_PATH } from './walkPath'

// How much of a 4-second window one output of the last block can see. Starting from that one
// output, each block (kernel 7) reaches 3 taps to each side, spaced `d` samples apart, so the
// tree is traced down to the input samples. The rows draw in from the top when a model is picked.
const MODELS = [
  { id: 'cnn', label: 'CNN', dilations: [1, 1, 1, 1] },
  { id: 'tcn1', label: 'TCN 0.91 s', dilations: [1, 2, 4, 8] },
  { id: 'tcn2', label: 'TCN 1.81 s', dilations: [2, 4, 8, 16] },
]
const SAMPLES = 400, FS = 100
const LEFT = 130, WIDTH = 850                  // x of sample 0, and width of the 400 samples
const ROW_Y = [36, 80, 124, 168, 212]          // block 4, 3, 2, 1 outputs, then the input
const SIGNAL_TOP = 226, SIGNAL_H = 84
const STRIDE_S = 1.05                          // median 1.90 steps per second in the training walking windows

const xOf = (sample) => LEFT + (sample / SAMPLES) * WIDTH

// Positions (relative to the output) at every row, and the lines between neighboring rows.
function traceBack(dilations) {
  const rows = [[0]], links = []
  for (const d of [...dilations].reverse()) {
    const next = new Set()
    for (const p of rows.at(-1)) for (let j = -3; j <= 3; j++) {
      next.add(p + j * d)
      links.push([rows.length - 1, p, p + j * d])
    }
    rows.push([...next].sort((a, b) => a - b))
  }
  return { rows, links }
}

export default function DilationDiagram() {
  const [modelId, setModelId] = useState('tcn2')
  const [run, setRun] = useState(0)
  const model = MODELS.find((m) => m.id === modelId)
  const { rows, links } = useMemo(() => traceBack(model.dilations), [model])
  const center = SAMPLES / 2
  const reach = rows.at(-1).at(-1)                       // samples to each side of the output
  const seen = (2 * reach + 1) / FS                      // seconds
  const [x0, x1] = [xOf(center - reach), xOf(center + reach + 1)]
  const reversed = [...model.dilations].reverse()
  // Row i is the output of block 4 - i; the bottom row is the input window.
  const rowLabel = (i) => i === rows.length - 1 ? 'Input' : `Block ${4 - i}${i === 0 ? ' output' : ''}`
  const pick = (id) => { setModelId(id); setRun((r) => r + 1) }

  return (
    <div className="dilation">
      <div className="dilation-controls">
        <div className="view-toggle" role="group" aria-label="Model shown">
          {MODELS.map((m) => <button key={m.id} aria-pressed={m.id === modelId} onClick={() => pick(m.id)}>{m.label}</button>)}
        </div>
        <button className="link-button" onClick={() => setRun((r) => r + 1)}>Replay</button>
      </div>
      <svg key={`${modelId}-${run}`} className="dilation-svg" viewBox="0 0 1000 340" role="img"
        aria-label={`${model.label}: one output sees ${2 * reach + 1} samples, ${seen.toFixed(2)} seconds of the 4-second window`}>
        <defs>
          <clipPath id="dilation-seen"><rect x={x0} y={SIGNAL_TOP - 4} width={x1 - x0} height={SIGNAL_H + 8} /></clipPath>
        </defs>

        {/* Row labels: which block, and how far apart its 7 taps are. */}
        {rows.map((_, i) => (
          <g key={i} className="dilation-row" style={{ animationDelay: `${i * 0.35}s` }}>
            <text x={LEFT - 14} y={ROW_Y[i] - 2} textAnchor="end" className="dilation-label">{rowLabel(i)}</text>
            {i < rows.length - 1 && <text x={LEFT - 14} y={ROW_Y[i] + 13} textAnchor="end" className="dilation-sub">taps {reversed[i]} apart</text>}
            <line x1={LEFT} x2={LEFT + WIDTH} y1={ROW_Y[i]} y2={ROW_Y[i]} className="dilation-axis" />
          </g>
        ))}

        {/* Lines from each point to the 7 points it reads in the row below. */}
        {links.map(([row, from, to], i) => (
          <line key={i} className="dilation-link" style={{ animationDelay: `${row * 0.35 + 0.15}s` }}
            x1={xOf(center + from)} y1={ROW_Y[row]} x2={xOf(center + to)} y2={ROW_Y[row + 1]} />
        ))}
        {rows.map((points, i) => points.map((p) => (
          <circle key={`${i}-${p}`} className="dilation-dot" style={{ animationDelay: `${i * 0.35}s` }}
            cx={xOf(center + p)} cy={ROW_Y[i]} r={i === 0 ? 5 : 2.6} />
        )))}

        {/* The real walking signal, in color only where this output can see it. */}
        <g transform={`translate(${LEFT} ${SIGNAL_TOP}) scale(${WIDTH / 1000} ${SIGNAL_H / 240})`}>
          <path d={WALK_PATH} className="dilation-signal" />
        </g>
        <g className="dilation-seen" style={{ animationDelay: `${(rows.length - 1) * 0.35 + 0.2}s` }}>
          <rect x={x0} y={SIGNAL_TOP - 4} width={x1 - x0} height={SIGNAL_H + 8} rx="4" className="dilation-window" />
          <g clipPath="url(#dilation-seen)">
            <g transform={`translate(${LEFT} ${SIGNAL_TOP}) scale(${WIDTH / 1000} ${SIGNAL_H / 240})`}>
              <path d={WALK_PATH} className="dilation-signal is-seen" />
            </g>
          </g>
        </g>

        {/* Scale: what the output sees, next to one stride. */}
        <g className="dilation-seen" style={{ animationDelay: `${(rows.length - 1) * 0.35 + 0.2}s` }}>
          <line x1={x0} x2={x1} y1={322} y2={322} className="dilation-bracket" />
          <text x={(x0 + x1) / 2} y={337} textAnchor="middle" className="dilation-label is-accent">sees {seen.toFixed(2)} s</text>
        </g>
        <text x={LEFT - 14} y={SIGNAL_TOP + SIGNAL_H / 2} textAnchor="end" className="dilation-label">Wrist signal</text>
        <line x1={LEFT + WIDTH - xOf(STRIDE_S * FS) + LEFT} x2={LEFT + WIDTH} y1={322} y2={322} className="dilation-stride" />
        <text x={LEFT + WIDTH} y={337} textAnchor="end" className="dilation-sub">one stride, about 1 s</text>
      </svg>
    </div>
  )
}
