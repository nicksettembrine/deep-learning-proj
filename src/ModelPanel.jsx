import { useEffect, useState } from 'react'
import Plot from 'react-plotly.js'

import ArchitectureDiagram from './ArchitectureDiagram'
import DilationDiagram from './DilationDiagram'
import { pct, PLOT_LAYOUT } from './chartStyle'

// Training report written by training/train.py and served by GET /api/model.
export default function ModelPanel({ active }) {
  const [report, setReport] = useState(null)
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)
  const [section, setSection] = useState('hw4')

  useEffect(() => {
    if (!active || report) return
    const controller = new AbortController()
    fetch('/api/model', { signal: controller.signal })
      .then(async (response) => {
        const body = await response.json().catch(() => ({}))
        if (!response.ok) throw new Error(body.detail ?? 'Model service unavailable. Start the backend and retry.')
        setReport(body); setError('')
      })
      .catch((failure) => { if (failure.name !== 'AbortError') setError(failure.message) })
    return () => controller.abort()
  }, [active, report, retry])

  if (error) return (
    <div className="viewer-message" role="alert"><p>{error}</p>
      <button onClick={() => { setError(''); setRetry((v) => v + 1) }}>Retry</button></div>
  )
  if (!report) return <div className="skeleton skeleton-card" role="status" aria-label="Loading model report" />

  const { mlp, baseline, classes, split } = report
  const cfg = mlp.config
  const models = [
    ['MLP', `${cfg.n_inputs.toLocaleString()} → ${cfg.hidden.join(' → ')} → ${cfg.n_classes}`, mlp],
    ['Logistic regression', `${baseline.config.n_inputs.toLocaleString()} → ${baseline.config.n_classes}`, baseline],
  ]
  return (
    <>
      <div className="view-toggle model-sections" role="group" aria-label="Model sections">
        {SECTIONS.map(([id, label]) => (
          <button key={id} aria-pressed={section === id} onClick={() => setSection(id)}>{label}</button>
        ))}
      </div>

      {section === 'hw4' && <Hw4Comparison />}
      {section === 'hw3' && <Hw3Experiment />}
      {section === 'hw2' && <>
        <section className="chart-panel model-card" aria-label="HW2 baseline">
          <h2>HW2 baseline: MLP</h2>
          <ArchitectureDiagram inputs={cfg.n_inputs} hidden={cfg.hidden} dropout={cfg.dropout} />
          <div className="table-scroll">
            <table className="metrics-table">
              <thead><tr><th>Model</th><th>Train acc.</th><th>Val acc.</th><th>Test acc.</th><th>Test macro-F1</th></tr></thead>
              <tbody>{models.map(([name, , m]) => (
                <tr key={name}><td>{name}</td><td>{pct(m.scores.train.accuracy)}</td>
                  <td>{pct(m.scores.val.accuracy)}</td><td>{pct(m.scores.test.accuracy)}</td>
                  <td><strong>{m.scores.test.macro_f1.toFixed(3)}</strong></td></tr>
              ))}</tbody>
            </table>
          </div>
          <p className="model-note">The input is the raw window ({cfg.n_inputs.toLocaleString()} values). Participants are split {split.train.length} / {split.val.length} / {split.test.length} for training, validation and test.</p>
        </section>

        <section className="chart-panel model-card" aria-label="HW2 confusion matrix">
          <h2>Test confusion matrix (MLP)</h2>
          <ConfusionMatrix confusion={mlp.scores.test.confusion} classes={classes} />
          <p className="model-note">Rows are the true activity and columns the prediction. Percentages are per row.</p>
        </section>
      </>}
    </>
  )
}

const SECTIONS = [['hw4', 'Final model'], ['hw3', 'HW3 experiment'], ['hw2', 'HW2 baseline']]
const HW3_MODELS = ['HW2 model', 'Shift only', 'Shift + penalty']

// HW3: the HW2 network trained three ways, three seeds each (training/hw3_experiment.py).
function Hw3Experiment() {
  const [runs, setRuns] = useState(null)
  const [error, setError] = useState('')
  useEffect(() => {
    fetch('/api/hw3')
      .then(async (response) => {
        const body = await response.json().catch(() => ({}))
        if (!response.ok) throw new Error(body.detail ?? 'HW3 results unavailable. Start the backend and retry.')
        setRuns(body)
      })
      .catch((failure) => setError(failure.message))
  }, [])
  if (error) return <div className="viewer-message" role="alert"><p>{error}</p></div>
  if (!runs) return <div className="skeleton skeleton-card" role="status" aria-label="Loading HW3 results" />

  // Mean and standard deviation over the three seeds.
  const stat = (name, value) => {
    const values = runs.filter((r) => r.model === name).map(value)
    const mean = values.reduce((a, b) => a + b, 0) / values.length
    const sd = Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / values.length)
    return { mean, sd }
  }
  const flips = HW3_MODELS.map((name) => stat(name, (r) => r.flip_rate))

  return (
    <>
      <section className="chart-panel model-card" aria-label="HW3 experiment">
        <h2>HW3 experiment</h2>
        <p className="model-lead">HW3 trained the MLP on randomly time-shifted copies of each window, with a penalty whenever the
          prediction changed after the shift. The penalty lowered the share of test windows whose prediction changed from
          {' '}{(flips[0].mean * 100).toFixed(1)}% to {(flips[2].mean * 100).toFixed(1)}%. Test accuracy and overfitting stayed about the same,
          which led to the convolutional models in HW4.</p>
        <Plot
          data={[{
            type: 'bar', x: HW3_MODELS, y: flips.map((f) => f.mean * 100),
            error_y: { type: 'data', array: flips.map((f) => f.sd * 100), color: '#8E8E93', thickness: 1.2, width: 6 },
            marker: { color: ['#8E8E93', '#A7BED6', '#4477AA'] }, hovertemplate: '%{x}: %{y:.1f}%<extra></extra>',
          }]}
          layout={{
            ...PLOT_LAYOUT,
            title: { text: 'Test windows whose prediction changed after a shift', font: { size: 14, color: '#1D1D1F' } },
            yaxis: { title: { text: 'Predictions that change (%)' }, gridcolor: '#F0F0F2', zeroline: false, rangemode: 'tozero' },
            margin: { l: 60, r: 16, t: 40, b: 50 }, bargap: 0.5,
          }}
          useResizeHandler className="model-plot hw3-bars" config={{ displaylogo: false, responsive: true }}
        />
        <p className="model-note">Mean over 3 training runs. Error bars show one standard deviation.</p>
      </section>
    </>
  )
}

const HW4_MODELS = [
  // name in results.json, label shown in the table
  ['HW2 MLP', 'MLP (baseline)'],
  ['CNN, sees 0.25 s', 'CNN 0.25 s'],
  ['TCN, sees 0.91 s', 'TCN 0.91 s'],
  ['TCN, sees 1.81 s', 'TCN 1.81 s'],
  ['TCN 1.81 s, magnitude', 'TCN 1.81 s, magnitude (final)'],
]
// The app uses the seed-7400 weights of the final model (training/hw4_experiment.py).
const FINAL = 'TCN 1.81 s, magnitude'
const CROSSVAL_MODELS = [
  // name in crossval.json, label, whether the model has an "Other" class for non-study time
  ['HW2 MLP', 'MLP (baseline)', false],
  ['CNN, sees 0.25 s', 'CNN 0.25 s', false],
  ['TCN, sees 0.91 s', 'TCN 0.91 s', false],
  ['TCN, sees 1.81 s', 'TCN 1.81 s', false],
  ['TCN 1.81 s, centered', 'TCN 1.81 s, centered', false],
  ['TCN 1.81 s, + Other', 'TCN 1.81 s + Other', true],
  ['TCN 1.81 s, centered + Other', 'TCN 1.81 s, centered + Other', true],
  ['TCN 1.81 s, magnitude', 'TCN 1.81 s, magnitude (final)', false],
]
const ACTIVITY_NAMES = ['Walking', 'Descending stairs', 'Ascending stairs', 'Driving']

// HW4: the HW2 MLP against three 1D CNNs that differ only in dilation (training/hw4_experiment.py).
function Hw4Comparison() {
  const [runs, setRuns] = useState(null)
  const [examples, setExamples] = useState(null)
  const [folds, setFolds] = useState(null)
  const [error, setError] = useState('')
  useEffect(() => {
    const get = (url) => fetch(url).then(async (response) => {
      const body = await response.json().catch(() => ({}))
      if (!response.ok) throw new Error(body.detail ?? 'HW4 results unavailable. Start the backend and retry.')
      return body
    })
    get('/api/hw4').then(setRuns).catch((failure) => setError(failure.message))
    get('/api/hw4/examples').then(setExamples).catch(() => {})
    get('/api/hw4/crossval').then(setFolds).catch(() => {})
  }, [])
  if (error) return <div className="viewer-message" role="alert"><p>{error}</p></div>
  if (!runs) return <div className="skeleton skeleton-card" role="status" aria-label="Loading HW4 results" />

  const of = (name) => runs.filter((r) => r.model === name)
  const finalRun = runs.find((r) => r.model === FINAL && r.seed === 7400)
  const stat = (name, value, rows = runs) => {
    const values = rows.filter((r) => r.model === name).map(value)
    const mean = values.reduce((a, b) => a + b, 0) / values.length
    return { mean, sd: Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / values.length) }
  }
  const fmt = ({ mean, sd }, percent = true) => percent
    ? `${(mean * 100).toFixed(1)} ± ${(sd * 100).toFixed(1)}%` : `${mean.toFixed(2)} ± ${sd.toFixed(2)}`

  return (
    <>
      <section className="chart-panel model-card" aria-label="Final model">
        <h2>Final model: TCN</h2>
        <p className="model-lead">In this dataset a step takes about 0.5 s and a stride about 1 s. The question was whether the network needs to see a full stride to separate walking from stair climbing. The convolutional models share the same layers and about 29,000 weights. Only the dilation differs, which sets how much time each model sees. The final model reads the magnitude of the acceleration (the length of x, y, z) at each sample instead of the three axes, so its input does not depend on how the watch sits on the wrist.</p>
        <h3 className="train-subheading">What each model sees</h3>
        <DilationDiagram />
        <p className="model-note">One output of the final block, traced back to the input. Each block reads 7 points from the row below, spaced by its dilation.</p>
      </section>

      <section className="chart-panel model-card" aria-label="HW4 results">
        <h2>Test results</h2>
        <div className="table-scroll">
          <table className="metrics-table">
            <thead><tr><th>Model</th><th>Weights</th><th>Test accuracy</th><th>Test macro-F1</th>
              <th>Overfitting (train − val)</th></tr></thead>
            <tbody>{HW4_MODELS.map(([name, label]) => of(name).length > 0 && (
              <tr key={name} className={name === FINAL ? 'is-final' : undefined}><td>{label}</td>
                <td>{of(name)[0].parameters.toLocaleString()}</td>
                <td>{fmt(stat(name, (r) => r.test_acc))}</td>
                <td>{fmt(stat(name, (r) => r.test_macro_f1), false)}</td>
                <td>{fmt(stat(name, (r) => r.train_acc - r.val_acc))}</td></tr>
            ))}</tbody>
          </table>
        </div>
        <p className="model-note">Mean ± SD over 3 training runs, on five held-out test participants (4,970 windows). Macro-F1 averages the F1 score across the four activities, so stair climbing is weighted equally with driving.</p>
      </section>

      {folds && (
        <section className="chart-panel model-card" aria-label="Cross-validation results">
          <h2>Cross-validation across all 32 participants</h2>
          <div className="table-scroll">
            <table className="metrics-table">
              <thead><tr><th>Model</th><th>Test accuracy</th><th>Test macro-F1</th>
                <th>Non-study time called Other</th></tr></thead>
              <tbody>{CROSSVAL_MODELS.map(([name, label, other]) => folds.some((r) => r.model === name) && (
                <tr key={name} className={name === FINAL ? 'is-final' : undefined}><td>{label}</td>
                  <td>{fmt(stat(name, (r) => r.accuracy, folds))}</td>
                  <td>{fmt(stat(name, (r) => r.macro_f1, folds), false)}</td>
                  <td>{other ? fmt(stat(name, (r) => r.nonstudy_called_other, folds)) : 'n/a'}</td></tr>
              ))}</tbody>
            </table>
          </div>
          <p className="model-note">Mean ± SD over 8 folds. Each fold tests on 4 participants, validates on 4 others and trains on the remaining 24, so every participant is tested once. Accuracy and macro-F1 are on the four activities. The Other models add a fifth class trained on non-study time.</p>
        </section>
      )}

      <section className="chart-panel model-card" aria-label="Final model confusion matrix">
        <h2>Test confusion matrix (TCN, final)</h2>
        <ConfusionMatrix confusion={finalRun.test_confusion} classes={ACTIVITY_NAMES} />
        <p className="model-note">The weights used in the app. Rows are the true activity and columns the prediction. Percentages are per row.</p>
      </section>

      {examples && (
        <section className="chart-panel model-card" aria-label="Example predictions">
          <h2>Example test windows (TCN, final)</h2>
          <p className="model-note">4-second windows from test participants. The incorrect examples are the four most common errors.</p>
          <h3 className="train-subheading">Correct</h3>
          <div className="example-grid">{examples.right.map((e, i) => <ExampleWindow key={i} example={e} />)}</div>
          <h3 className="train-subheading">Incorrect</h3>
          <div className="example-grid">{examples.wrong.map((e, i) => <ExampleWindow key={i} example={e} />)}</div>
        </section>
      )}
    </>
  )
}

function ExampleWindow({ example }) {
  const right = example.true === example.pred
  return (
    <figure className="example">
      <Plot
        data={[{ x: example.vm.map((_, i) => i / 50), y: example.vm, mode: 'lines', line: { color: '#48484A', width: 1 },
          hovertemplate: '%{x:.2f} s: %{y:.2f} g<extra></extra>' }]}
        layout={{ ...PLOT_LAYOUT, margin: { l: 34, r: 8, t: 6, b: 28 },
          xaxis: { gridcolor: '#F0F0F2', zeroline: false, ticksuffix: ' s' }, yaxis: { gridcolor: '#F0F0F2', zeroline: false } }}
        useResizeHandler className="example-plot" config={{ displayModeBar: false, responsive: true }}
      />
      <figcaption>
        <strong>{right ? example.true : `${example.true}, predicted as ${example.pred.toLowerCase()}`}</strong>
        <span>Predicted {example.pred.toLowerCase()} ({Math.round(Math.max(...example.probs) * 100)}%)</span>
        {example.count && <span>{example.count.toLocaleString()} test windows had this error</span>}
      </figcaption>
    </figure>
  )
}


// Rows = true activity, columns = predicted; colored by row percentage.
export function ConfusionMatrix({ confusion, classes }) {
  const normalized = confusion.map((row) => {
    const total = row.reduce((a, b) => a + b, 0) || 1
    return row.map((v) => v / total)
  })
  return (
    <Plot
      data={[{
        type: 'heatmap', z: normalized, x: classes, y: classes, zmin: 0, zmax: 1, showscale: false,
        colorscale: [[0, '#F5F5F7'], [1, '#4477AA']],
        text: confusion.map((row, i) => row.map((v, j) => `${v.toLocaleString()}<br>${pct(normalized[i][j])}`)),
        texttemplate: '%{text}', hovertemplate: 'True: %{y}<br>Predicted: %{x}<br>%{text}<extra></extra>',
      }]}
      layout={{
        ...PLOT_LAYOUT,
        xaxis: { title: { text: 'Predicted' }, side: 'bottom' },
        yaxis: { title: { text: 'True' }, autorange: 'reversed', automargin: true },
        margin: { l: 130, r: 20, t: 10, b: 70 },
      }}
      useResizeHandler className="model-plot confusion-plot" config={{ displaylogo: false, responsive: true }}
    />
  )
}
