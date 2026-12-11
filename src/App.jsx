import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import Plot from 'react-plotly.js'
import './App.css'
import useAnnotations from './useAnnotations'
import AnnotationPanel, { AnnotationForm } from './AnnotationPanel'
import ModelPanel from './ModelPanel'
import TrainPanel from './TrainPanel'
import Intro from './Intro'
import { summarize, summaryCsv } from './activitySummary'
import { clock, duration } from './timeFormat'
import { WALK_PATH } from './walkPath'
import Guide from './Guide'

// HW2 model features (Run model button, predicted band and Model tab).
const SHOW_MODEL = true

// Colors come from the Okabe-Ito and Paul Tol palettes, which are designed for color-blind
// viewers. The sets were chosen so every pair stays distinguishable under protanopia,
// deuteranopia and tritanopia. Sensor and axis colors differ from the activity colors,
// so a signal color is never mistaken for an activity label.
// The dataset has four sensors, but every model uses only the left wrist (where a smartwatch
// is worn), so only the wrist is shown. The key matches the CSV prefix.
const SENSORS = [{ id: 'lw', label: 'Left wrist' }]
const AXIS_COLORS = { x: '#FF3B30', y: '#32ADE6', z: '#1D1D1F' }  // red, cyan, graphite
// Activity codes from the dataset. Order defines the colors in the label band.
const ACTIVITIES = [
  { code: 1, label: 'Walking', color: '#4477AA' },            // slate blue
  { code: 2, label: 'Descending stairs', color: '#E69F00' },  // ochre
  { code: 3, label: 'Ascending stairs', color: '#882255' },   // wine
  { code: 4, label: 'Driving', color: '#332288' },            // indigo
  { code: 77, label: 'Clapping', color: '#CC3311' },          // brick
  { code: 99, label: 'Non-study', color: '#E5E5EA' },         // light gray
]
const GRID = '#F0F0F2'
// Plot layout sizes in pixels.
const BAND_PX = 22, BAND_GAP = 4, PANEL_PX = 150, PANEL_GAP = 20
const FONT = '-apple-system, BlinkMacSystemFont, "SF Pro Text", "Helvetica Neue", sans-serif'
const ACTIVITY_INDEX =Object.fromEntries(ACTIVITIES.map((a, i) => [a.code, i]))

// Display files store integer milli-g; convert every channel to g once after loading.
function toG(file) {
  const convert = (values) => Float32Array.from(values, (v) => v / 1000)
  const sensors = Object.fromEntries(Object.entries(file.sensors).map(([id, channel]) => [id,
    Array.isArray(channel) ? convert(channel)
      : Object.fromEntries(Object.entries(channel).map(([axis, values]) => [axis, convert(values)]))]))
  return { ...file, sensors }
}

// Treat HTTP failures as errors instead of attempting to plot an error page.
async function readJson(path, signal) {
  const response = await fetch(`${import.meta.env.BASE_URL}${path}`, { signal })
  if (!response.ok) throw new Error(`Could not load ${path} (${response.status}).`)
  // Development servers may return the app's HTML for a missing file with a
  // successful HTTP status. Explain that case instead of exposing a JSON error.
  if (!response.headers.get('content-type')?.includes('application/json')) {
    throw new Error('Recording file not found.')
  }
  return response.json()
}

function App() {
  const [activeTab, setActiveTab] = useState('viewer')
  const tabs = [{ id: 'overview', label: 'Overview' }, { id: 'viewer', label: 'Data Viewer' },
    ...(SHOW_MODEL ? [{ id: 'model', label: 'Model' }, { id: 'train', label: 'Train' }] : [])]

  // Keep the viewer mounted to preserve drafts and zoom. Resize Plotly only
  // after its panel becomes visible again (including a changed window width).
  useEffect(() => {
    if (activeTab !== 'viewer') return
    const frame = requestAnimationFrame(() => window.dispatchEvent(new Event('resize')))
    return () => cancelAnimationFrame(frame)
  }, [activeTab])

  const [catalog, setCatalog] = useState([])
  const [selectedId, setSelectedId] = useState('')
  const [catalogError, setCatalogError] = useState('')
  const [retry, setRetry] = useState(0)

  // The catalog written by scripts/preprocess.py controls which participants appear.
  useEffect(() => {
    const controller = new AbortController()
    readJson('data/recordings.json', controller.signal)
      .then((recordings) => {
        if (!recordings.length) throw new Error('No recordings are available.')
        setCatalog(recordings)
        setSelectedId(recordings[0].id)
        setCatalogError('')
      })
      .catch((error) => {
        if (error.name !== 'AbortError') setCatalogError(error.message)
      })
    return () => controller.abort()
  }, [retry])

  const selected = catalog.find((recording) => recording.id === selectedId)
  // Magnitude or x/y/z, and which model Run model uses. Kept here so they carry across participants.
  const [viewPrefs, setViewPrefs] = useState({ signalMode: 'vm', model: 'tcn' })
  // Data Viewer source: a test participant or an uploaded file.
  const [source, setSource] = useState('participants')
  const [introDone, setIntroDone] = useState(false)
  // Parts of the app report when they are working (Run model, training); the logo loops meanwhile.
  const [busyFlags, setBusyFlags] = useState({})
  const markBusy = useCallback((key, value) =>
    setBusyFlags((flags) => (Boolean(flags[key]) === value ? flags : { ...flags, [key]: value })), [])
  const busy = Object.values(busyFlags).some(Boolean)
  const handleIntroDone = useCallback(() => setIntroDone(true), [])

  return (
    <>
      <Intro onDone={handleIntroDone} />
      <header className="app-bar">
        <div className="app-bar-inner">
          <div className="brand">
            {/* The same walking signal as the opening animation. It draws itself when the intro ends
                and again on every tab change (a new key restarts the animation). */}
            <svg key={activeTab} viewBox="0 0 1000 240" className={`brand-trace${introDone ? ' brand-trace-draw' : ''}${busy ? ' brand-trace-busy' : ''}`} aria-hidden="true">
              <path d={WALK_PATH} pathLength="1" />
            </svg>
            Accelerometry Activity Viewer
          </div>
          <nav className="app-tabs" role="tablist" aria-label="Project sections">
            {tabs.map((tab, index) => (
              <button key={tab.id} id={`tab-${tab.id}`} role="tab"
                aria-selected={activeTab === tab.id} aria-controls={`panel-${tab.id}`}
                tabIndex={activeTab === tab.id ? 0 : -1}
                onClick={() => setActiveTab(tab.id)}
                onKeyDown={(event) => {
                  // Standard tab keyboard navigation: arrows wrap; Home/End jump.
                  const next = event.key === 'ArrowRight' ? (index + 1) % tabs.length
                    : event.key === 'ArrowLeft' ? (index + tabs.length - 1) % tabs.length
                    : event.key === 'Home' ? 0 : event.key === 'End' ? tabs.length - 1 : null
                  if (next === null) return
                  event.preventDefault()
                  setActiveTab(tabs[next].id)
                  document.getElementById(`tab-${tabs[next].id}`)?.focus()
                }}>{tab.label}</button>
            ))}
          </nav>
        </div>
      </header>
      <main>
      <section id="panel-overview" role="tabpanel" aria-labelledby="tab-overview" hidden={activeTab !== 'overview'} tabIndex={0}>
        <header className="viewer-header">
          <h1>Overview</h1>
        </header>
        <div className="overview-introduction">
          <p>This application identifies walking, stair climbing and driving in raw wrist accelerometry. A neural network classifies each 4-second window, and the predictions are displayed alongside the reference labels for direct comparison.</p>
          <p>It is intended for physical therapists, physicians and researchers who need to quantify walking during daily life. This version is a research prototype trained on 32 healthy adults and has not been validated in patients.</p>
          <figure className="overview-figure">
            <img src="/overview_viewer.jpg" alt="Data Viewer for participant 1 showing the reference label band, the TCN prediction band, the activity summary and the wrist acceleration trace" />
            <figcaption>Participant 1, a test participant not used in training. The upper band shows the reference labels and the lower band shows the TCN predictions.</figcaption>
          </figure>
          <h2 className="overview-subhead">How to use the viewer</h2>
          <ol className="overview-steps">
            <li>Select a test participant, or upload a wrist recording as a CSV file.</li>
            <li>Select a model and choose Run model. Each 4-second window is classified and the predicted band appears below the reference labels.</li>
            <li>Review the estimated time in walking, stairs and driving, and step through disagreements with Previous and Next error.</li>
          </ol>
          <p className="overview-source">Data: <a href="https://physionet.org/content/accelerometry-walk-climb-drive/1.0.0/">Karas et al. (2021), PhysioNet</a>, under the <a href="https://physionet.org/content/accelerometry-walk-climb-drive/view-license/1.0.0/">Open Database License v1.0</a></p>
          <button className="file-button overview-start" onClick={() => setActiveTab('viewer')}>Open the Data Viewer</button>
          <p className="overview-hint">Open the Quick start guide in the Data Viewer for a step-by-step introduction.</p>
        </div>
      </section>
      {SHOW_MODEL && (
        <section id="panel-model" role="tabpanel" aria-labelledby="tab-model" hidden={activeTab !== 'model'} tabIndex={0}>
          <header className="viewer-header"><h1>Model</h1></header>
          <ModelPanel active={activeTab === 'model'} />
        </section>
      )}
      {SHOW_MODEL && (
        <section id="panel-train" role="tabpanel" aria-labelledby="tab-train" hidden={activeTab !== 'train'} tabIndex={0}>
          <header className="viewer-header"><h1>Train</h1></header>
          <TrainPanel active={activeTab === 'train'} onBusy={markBusy} />
        </section>
      )}
      {/* Hiding instead of unmounting preserves the complete viewer session. */}
      <section id="panel-viewer" role="tabpanel" aria-labelledby="tab-viewer" hidden={activeTab !== 'viewer'} tabIndex={0}>
      <header className="viewer-header"><h1>Data Viewer</h1></header>
      <div className="view-toggle source-toggle" role="group" aria-label="Data source">
        {[['participants', 'Test participants'], ['upload', 'Upload a file']].map(([id, label]) => (
          <button key={id} aria-pressed={source === id} onClick={() => setSource(id)}>{label}</button>
        ))}
      </div>
      {source === 'upload' ? (
        <UploadViewer model={viewPrefs.model} setModel={(model) => setViewPrefs((p) => ({ ...p, model }))} onBusy={markBusy} />
      ) : catalogError ? (
        <div className="viewer-message" role="alert">
          <p>{catalogError}</p>
          <button onClick={() => setRetry((value) => value + 1)}>Retry</button>
        </div>
      ) : selected ? (
        // A new key clears the previous signals, zoom and prediction immediately.
        // View choices live here, so they carry over when moving between participants.
        <RecordingViewer key={selected.id} recording={selected} catalog={catalog} onBusy={markBusy}
          onSelect={setSelectedId} prefs={viewPrefs} setPrefs={setViewPrefs} />
      ) : <p className="viewer-message" role="status">Loading recordings…</p>}
      </section>
      </main>
    </>
  )
}

function RecordingViewer({ recording, catalog, onSelect, prefs, setPrefs, onBusy }) {
  const annotations = useAnnotations(recording.id)
  const [focus, setFocus] = useState(null)
  const [highlightedId, setHighlightedId] = useState(null)
  // The plot reports its visible time range here, so a zoom can start from where the view is now.
  const visibleRangeRef = useRef(null)
  const animation = useRef(null)
  // Glide the visible time range (minutes) to `target` over 0.45 s instead of jumping.
  const animateTo = useCallback((target) => {
    cancelAnimationFrame(animation.current)
    const revision = Date.now()
    const from = visibleRangeRef.current
    if (!from || window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      setFocus({ range: target, revision }); return
    }
    const startTime = performance.now()
    const step = (now) => {
      const t = Math.min((now - startTime) / 450, 1)
      const ease = 1 - (1 - t) ** 3                       // fast start, gentle stop
      setFocus({ range: [from[0] + (target[0] - from[0]) * ease, from[1] + (target[1] - from[1]) * ease], revision })
      if (t < 1) animation.current = requestAnimationFrame(step)
    }
    animation.current = requestAnimationFrame(step)
  }, [])
  useEffect(() => () => cancelAnimationFrame(animation.current), [])
  const resetView = useCallback(() => animateTo([0, recording.duration_s / 60]), [animateTo, recording.duration_s])
  // The mini-map glides on a click and follows the pointer exactly while its box is dragged.
  const panTo = useCallback((range, smooth) => {
    if (smooth) { animateTo(range); return }
    cancelAnimationFrame(animation.current)
    setFocus({ range, revision: 'mini-map' })
  }, [animateTo])
  const zoomSeconds = useCallback((start, end) => {
    const padding = Math.max((end - start) * 0.1, 5)
    animateTo([(start - padding) / 60, (end + padding) / 60])
  }, [animateTo])

  function focusAnnotation(item) {
    setHighlightedId(item.id)
    zoomSeconds(item.start_seconds, item.end_seconds)
    document.querySelector('.chart-panel')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  const { signalMode } = prefs
  const setPref = (key, value) => setPrefs((current) => ({ ...current, [key]: value }))
  const showAxes = signalMode === 'xyz'
  const [data, setData] = useState(null)
  const [xyz, setXyz] = useState(null)
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)
  const [prediction, setPrediction] = useState(null)
  const [predicting, setPredicting] = useState(false)
  useEffect(() => { onBusy('predict', predicting) }, [predicting, onBusy])
  useEffect(() => () => onBusy('predict', false), [onBusy])
  const [predictError, setPredictError] = useState('')
  const [guideOpen, setGuideOpen] = useState(false)
  // The Quick start guide: one step per part of the viewer, in the order you would use them.
  const guideSteps = [
    { target: '[data-guide="participant"]', title: 'Select a participant',
      text: 'The five test participants were held out from training. Select one from the list or use the arrows.' },
    { target: '.signal-plot', title: 'Signal and reference labels',
      text: 'The trace shows wrist acceleration, and the colored band above it shows the reference activity labels. Gray marks time outside the study activities and red marks clapping. The models were not trained on either. Drag across the plot to zoom in. Double-click to reset the view.' },
    { target: '.model-strip', title: 'Select a model',
      text: 'The TCN is the final model and the MLP is the HW2 baseline. Compare both displays the two together. Next runs the selected model.' },
    { target: '[data-guide="predicted"]', title: 'Model predictions', onEnter: () => { if (!prediction && !predicting) runModel() },
      text: 'The band below the reference labels shows the predicted activity for each 4-second window. Hover over it to see the class probabilities, or click a stretch to see its times, average probabilities and agreement with the labels. Agreement is computed for this participant only, on windows labeled with one of the four activities. The Model tab reports accuracy over all five test participants.' },
    { target: '.mistake-nav', title: 'Review errors',
      text: 'Previous and Next (or the left and right arrow keys) step through each stretch where the prediction differs from the reference label, and show its details below the plot. The strip below the plot shows the current position within the full recording.' },
    { target: '[data-guide="annotate"]', title: 'Annotations',
      text: 'Mark any interval with a label. Annotations are saved and listed below the plot.' },
    { target: '.source-toggle', title: 'Upload a recording',
      text: 'Upload a file accepts a CSV with x, y and z columns from a wrist-worn sensor. Two example files are provided on that page.' },
  ]
  // Previous / Next walks through the stretches the model got wrong (or where the two models differ).
  const mistakes = useMemo(() => (prediction ? findMistakes(prediction) : []), [prediction])
  const [mistakeIndex, setMistakeIndex] = useState(-1)
  useEffect(() => { setMistakeIndex(-1) }, [prediction])
  function jumpToMistake(i) {
    setMistakeIndex(i)
    // Half a minute either side, so the activity before and after stays in view.
    animateTo([(mistakes[i].start - 30) / 60, (mistakes[i].end + 30) / 60])
  }
  // Left and right arrow keys step through the same stretches as Previous and Next, as in
  // sleep-scoring software. Ignored while typing, in the tab bar, on the mini-map, or in the guide.
  const stepMistake = useRef(null)
  stepMistake.current = (direction) => {
    if (!mistakes.length) return
    const i = direction > 0
      ? (mistakeIndex >= mistakes.length - 1 ? 0 : mistakeIndex + 1)
      : (mistakeIndex <= 0 ? mistakes.length - 1 : mistakeIndex - 1)
    jumpToMistake(i)
  }
  useEffect(() => {
    function onKey(event) {
      const direction = { ArrowLeft: -1, ArrowRight: 1 }[event.key]
      if (!direction || event.defaultPrevented || guideOpen) return
      if (event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return
      if (document.getElementById('panel-viewer')?.hidden) return
      if (event.target.closest?.('input, select, textarea, [contenteditable], [role="tablist"], .mini-map')) return
      event.preventDefault()
      stepMistake.current(direction)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [guideOpen])

  // Send the recording to the backend, which runs the trained MLP on every 4-s wrist window.
  async function runModel() {
    setPredicting(true); setPredictError('')
    const fetchModel = async (model) => {
      const response = await fetch(`/api/recordings/${encodeURIComponent(recording.id)}/predict?model=${model}`, { method: 'POST' })
      const body = await response.json().catch(() => ({}))
      if (!response.ok) throw new Error(body.detail ?? 'Model service unavailable. Start the backend and retry.')
      return body
    }
    try {
      // "Compare both" runs the TCN and the HW2 MLP; the MLP rides along as a second band.
      if (prefs.model === 'both') {
        const [tcn, mlp] = await Promise.all([fetchModel('tcn'), fetchModel('mlp')])
        setPrediction({ ...tcn, compare: mlp, runId: Date.now() })
      } else setPrediction({ ...(await fetchModel(prefs.model)), runId: Date.now() })
    } catch (failure) { setPredictError(failure.message) }
    finally { setPredicting(false) }
  }

  // Magnitude and labels load together; the larger x/y/z file loads only when requested.
  useEffect(() => {
    const controller = new AbortController()
    Promise.all(['vm.json', 'activity.json'].map((filename) =>
      readJson(`${recording.path}/${filename}`, controller.signal)))
      .then(([vm, activity]) => setData({ vm: toG(vm), activity }))
      .catch((failure) => { if (failure.name !== 'AbortError') setError(failure.message) })
    return () => controller.abort()
  }, [recording.path, retry])

  useEffect(() => {
    if (!showAxes || xyz) return
    const controller = new AbortController()
    readJson(`${recording.path}/xyz.json`, controller.signal)
      .then((file) => setXyz(toG(file)))
      .catch((failure) => { if (failure.name !== 'AbortError') setError(failure.message) })
    return () => controller.abort()
  }, [showAxes, xyz, recording.path])

  const index = catalog.findIndex((r) => r.id === recording.id)

  let body
  if (error) body = (
    <div className="viewer-message" role="alert">
      <p>Unable to load {recording.participant}. {error}</p>
      <button onClick={() => { setError(''); setRetry((value) => value + 1) }}>Retry</button>
    </div>
  )
  else if (!data) body = <div className="skeleton skeleton-plot" role="status" aria-label={`Loading ${recording.participant}`} />
  else body = (
    <>
      <AnnotationForm annotations={annotations} />
      <div className="stage-legend" aria-label="Activity colors">
        {ACTIVITIES.map((a) => <span key={a.code}><i style={{ background: a.color }} />{a.label}</span>)}
      </div>
      {showAxes && !xyz ? <p className="viewer-message" role="status">Loading x/y/z axes…</p> : (
        <SignalPlot data={data} xyz={showAxes ? xyz : null} prediction={prediction}
          recordingId={recording.id} focus={focus} visibleRangeRef={visibleRangeRef}
          highlightedId={highlightedId} items={annotations.items} editingId={annotations.editingId}
          hasDraft={Boolean(annotations.draft)} draftStart={annotations.draft?.start_seconds}
          draftEnd={annotations.draft?.end_seconds} onSelected={annotations.select} onReset={resetView} onPan={panTo}
          marked={mistakes[mistakeIndex]} />
      )}
    </>
  )

  return (
    <>
      <section className="chart-panel" aria-label="Accelerometry recording signals">
        {/* Row 1: which participant, and how the signals are arranged. */}
        <div className="chart-header">
          <div className="participant-nav" data-guide="participant">
            <button className="icon-button" aria-label="Previous participant" disabled={index <= 0}
              onClick={() => onSelect(catalog[index - 1].id)}>‹</button>
            <select aria-label="Participant" value={recording.id} onChange={(event) => onSelect(event.target.value)}>
              {catalog.map((r, i) => <option key={r.id} value={r.id}>Participant {i + 1}</option>)}
            </select>
            <button className="icon-button" aria-label="Next participant" disabled={index >= catalog.length - 1}
              onClick={() => onSelect(catalog[index + 1].id)}>›</button>
            <span className="recording-duration">
              {recording.participant}, {duration(recording.duration_s)} recorded
              <span className="recording-device">Left wrist, ActiGraph GT3X+, 100 Hz</span>
            </span>
          </div>
          <div className="header-toggles">
            <button className="guide-button" onClick={() => setGuideOpen(true)}>Quick start guide</button>
            <div className="view-toggle" role="group" aria-label="Signal shown">
              {[['vm', 'Magnitude'], ['xyz', 'x / y / z']].map(([mode, label]) => (
                <button key={mode} aria-pressed={signalMode === mode} onClick={() => setPref('signalMode', mode)}>{label}</button>
              ))}
            </div>
            <div className="annotation-actions">
              {annotations.draft && <span>Drag across the plot to mark an interval</span>}
              <button data-guide="annotate" onClick={annotations.add} disabled={Boolean(annotations.draft) || annotations.saving}>Add annotation</button>
            </div>
          </div>
        </div>

        {/* Row 3: the HW2 model, kept separate from navigation. */}
        {SHOW_MODEL && (
          <div className="model-strip">
            <div className="model-choice">
              <strong>Activity model</strong>
              <ModelPicker choices={[...MODEL_CHOICES, ['both', 'Compare both']]} value={prefs.model} onChange={(model) => { setPref('model', model); setPrediction(null) }} />
            </div>
            <div className="annotation-actions">
              {prediction?.model === 'experiment' && <span>New model (Train tab)</span>}
              {prediction && prediction.accuracy !== null && !prediction.compare && (
                <span className="model-result">Agreement with true labels: <strong>{(prediction.accuracy * 100).toFixed(1)}%</strong> ({prediction.scored_windows} labeled windows, this participant)</span>
              )}
              {prediction?.compare && <CompareResult tcn={prediction} mlp={prediction.compare} />}
              {predictError && <span role="alert">{predictError}</span>}
              <button className="primary-button" onClick={runModel} disabled={predicting || !data}>
                {predicting ? 'Running…' : prediction ? 'Re-run model' : 'Run model'}</button>
            </div>
          </div>
        )}
        {SHOW_MODEL && prediction && <ActivitySummary prediction={prediction} recording={recording.participant} />}
        {SHOW_MODEL && prediction && (prediction.compare || prediction.accuracy !== null) && (
          <MistakeNav mistakes={mistakes} index={mistakeIndex} onJump={jumpToMistake} comparing={Boolean(prediction.compare)} />
        )}
        {body}
      </section>
      <AnnotationPanel annotations={annotations} onFocus={focusAnnotation} highlightedId={highlightedId} onHighlight={setHighlightedId} />
      {guideOpen && <Guide steps={guideSteps} onClose={() => setGuideOpen(false)} />}
    </>
  )
}

// Text edits stay in the lightweight form. Only signal, interval, or chart
// changes cross this memo boundary, avoiding Plotly redraws on each keystroke.
const SignalPlot = memo(function SignalPlot({ data, xyz, prediction,
  recordingId, focus, visibleRangeRef, highlightedId, items, editingId, hasDraft, draftStart, marked,
  draftEnd, onSelected, onReset, onPan }) {
  const { vm, activity } = data
  // Plotly reports where it drew the plot area; the Predicted-band reveal is placed from it.
  const [plotArea, setPlotArea] = useState(null)
  // The visible time range, kept as state too so the mini-map box follows every zoom.
  const [view, setView] = useState(null)
  const trackPlotArea = useCallback((figure, graphDiv) => {
    visibleRangeRef.current = graphDiv._fullLayout.xaxis.range.slice()
    const [a, b] = visibleRangeRef.current
    setView((old) => old && old[0] === a && old[1] === b ? old : [a, b])
    const { l, t, w, h } = graphDiv._fullLayout._size
    setPlotArea((old) => old && old.l === l && old.t === t && old.w === w && old.h === h ? old : { l, t, w, h })
  }, [visibleRangeRef])
  // A thin vertical line follows the cursor through every band and panel. It is moved directly
  // (no React re-render), so it stays smooth over the large plots.
  const hoverLine = useRef(null)
  // A click on a predicted band opens the details of that stretch (same predicted activity in a row).
  const [picked, setPicked] = useState(null)
  const runId = prediction?.runId
  useEffect(() => setPicked(null), [runId])
  function pickStretch(event) {
    const point = event.points?.[0]
    const bands = [prediction, prediction?.compare].filter(Boolean)
    const which = point ? point.curveNumber - 1 : -1
    if (!bands[which]) return
    const windows = bands[which].windows
    const i = Array.isArray(point.pointIndex) ? point.pointIndex[1] : point.pointIndex
    if (!windows[i]) return
    let first = i, last = i
    while (first > 0 && windows[first - 1].pred === windows[i].pred) first -= 1
    while (last < windows.length - 1 && windows[last + 1].pred === windows[i].pred) last += 1
    setPicked({ outline: true, parts: [{ model: bands.length > 1 ? ['TCN', 'MLP'][which] : null,
      classes: bands[which].classes, windows: windows.slice(first, last + 1) }] })
  }
  // Stepping to an error with Previous / Next (or the arrow keys) opens the same details,
  // for both models when comparing. The error already has its own outline.
  useEffect(() => {
    if (!marked || !prediction) return
    const bands = [prediction, prediction.compare].filter(Boolean)
    setPicked({ outline: false, parts: bands.map((band, k) => ({
      model: bands.length > 1 ? ['TCN', 'MLP'][k] : null, classes: band.classes,
      windows: band.windows.filter((w) => w.start >= marked.start && w.end <= marked.end),
    })).filter((part) => part.windows.length) })
  }, [marked, prediction])
  function moveHoverLine(event) {
    const line = hoverLine.current
    if (!line || !plotArea) return
    const x = event.clientX - event.currentTarget.getBoundingClientRect().left
    const inside = x >= plotArea.l && x <= plotArea.l + plotArea.w
    line.style.opacity = inside ? 1 : 0
    if (inside) line.style.transform = `translateX(${x}px)`
  }
  // Time is implicit in the files (sample i at i / fs seconds); build it once, in minutes.
  const length = vm.sensors.lw.length
  const time = useMemo(() => Float64Array.from({ length }, (_, i) => i / vm.fs / 60), [length, vm.fs])
  const timeRange = focus?.range ? { range: focus.range, autorange: false } : { autorange: true }
  const mode = hasDraft ? 'lines+markers' : 'lines'
  // Invisible markers make line traces selectable for box-selection annotations.
  const marker = { opacity: 0, size: 2 }

  // Activity labels as a one-row heatmap; x holds segment edges so each bar spans its interval.
  const band = {
    type: 'heatmap', x: [...activity.map((s) => s.start / 60), activity.at(-1).end / 60], y: [0],
    z: [activity.map((s) => ACTIVITY_INDEX[s.code] ?? 5)],
    customdata: [activity.map((s) => `${s.label}, ${clock(s.start)} to ${clock(s.end)} (${duration(s.end - s.start)})`)],
    zmin: -0.5, zmax: ACTIVITIES.length - 0.5, showscale: false,
    colorscale: ACTIVITIES.flatMap((a, i) => [[i / ACTIVITIES.length, a.color], [(i + 1) / ACTIVITIES.length, a.color]]),
    hovertemplate: '%{customdata}<extra></extra>', xaxis: 'x', yaxis: 'y',
  }

  const traces = [band]
  // Band labels are horizontal annotations: rotated axis titles would overlap on the thin bands.
  const bandLabels = []
  const bandAxis = (domain, text) => {
    bandLabels.push({ text, xref: 'paper', yref: 'paper', x: 0, xanchor: 'right', xshift: -8,
      y: (domain[0] + domain[1]) / 2, yanchor: 'middle', showarrow: false, font: { size: 12, color: '#6E6E73' } })
    return { domain, showticklabels: false, ticks: '', showgrid: false, zeroline: false, fixedrange: true }
  }
  // Layout in pixels, so bands and panels keep their size however many sensors are shown.
  // Plotly wants fractions of the plot area (1 = top), so `domain` converts.
  const shown = SENSORS
  const showLegend = Boolean(xyz)
  const compare = prediction?.compare
  const bandsPx = prediction ? (compare ? 3 : 2) * BAND_PX + (compare ? 2 : 1) * BAND_GAP : BAND_PX
  const signalTop = bandsPx + 16
  const area = signalTop + shown.length * PANEL_PX + (shown.length - 1) * PANEL_GAP
  const margin = { l: 85, r: 24, t: showLegend ? 36 : 12, b: 56 }
  const domain = (fromTop, size) => [Math.max(0, 1 - (fromTop + size) / area), Math.min(1, 1 - fromTop / area)]
  // With predictions, a second band sits directly under the true labels for comparison.
  const layoutAxes = { yaxis: bandAxis(domain(0, BAND_PX), prediction ? 'True' : 'Activity') }
  // One predicted band per model, each directly under the one above it.
  const predictedBand = (pred, axis, row, label) => {
    const w = pred.windows
    traces.push({
      type: 'heatmap', x: [...w.map((d) => d.start / 60), w.at(-1).end / 60], y: [0],
      z: [w.map((d) => ACTIVITY_INDEX[d.pred])], zmin: -0.5, zmax: ACTIVITIES.length - 0.5, showscale: false,
      colorscale: band.colorscale, xaxis: 'x', yaxis: axis,
      customdata: [w.map((d) => `Predicted: ${ACTIVITIES[ACTIVITY_INDEX[d.pred]].label}`
        + (d.true ? ` (true: ${ACTIVITIES[ACTIVITY_INDEX[d.true]].label})` : '') + '<br>'
        + pred.classes.map((c, i) => `${c}: ${(d.probs[i] * 100).toFixed(0)}%`).join('<br>'))],
      hovertemplate: '%{customdata}<extra></extra>',
    })
    layoutAxes[`yaxis${axis.slice(1)}`] = bandAxis(domain(row * (BAND_PX + BAND_GAP), BAND_PX), label)
  }
  if (prediction) predictedBand(prediction, 'y7', 1, compare ? 'TCN' : 'Predicted')
  if (compare) predictedBand(compare, 'y8', 2, 'MLP')
    // Stacked: one panel per shown sensor, all sharing the single time axis.
    shown.forEach((sensor, index) => {
      const axis = `y${index + 2}`
      layoutAxes[`yaxis${index + 2}`] = {
        domain: domain(signalTop + index * (PANEL_PX + PANEL_GAP), PANEL_PX), title: { text: `${sensor.label} (g)`, standoff: 10, font: { size: 12 } },
        automargin: true, gridcolor: GRID, zeroline: false, tickformat: '.1f',
      }
      if (xyz) {
        // Every panel uses the same three axis colors, so the legend lists x, y and z once.
        ['x', 'y', 'z'].forEach((ax) => traces.push({
          type: 'scattergl', mode, marker, x: time, y: xyz.sensors[sensor.id][ax], name: `${ax} axis`,
          legendgroup: ax, showlegend: index === 0,
          line: { color: AXIS_COLORS[ax], width: 0.9 }, xaxis: 'x', yaxis: axis,
          hovertemplate: `${sensor.label} ${ax}: %{y:.3f} g<br>%{x:.2f} min<extra></extra>`,
        }))
      } else {
        // One calm graphite line; the activity bands carry the color.
        traces.push({
          type: 'scattergl', mode, marker, x: time, y: vm.sensors[sensor.id], name: sensor.label,
          line: { color: '#48484A', width: 0.8 }, xaxis: 'x', yaxis: axis,
          hovertemplate: `${sensor.label}: %{y:.3f} g<br>%{x:.2f} min<extra></extra>`,
        })
      }
    })

  return (
    <div className="signal-plot" data-guide={prediction ? 'predicted' : undefined} onMouseMove={moveHoverLine}
      onMouseLeave={() => { if (hoverLine.current) hoverLine.current.style.opacity = 0 }}>
    <Plot
      // Remount when changing arrangement to clear obsolete axes.
      key={xyz ? 'xyz' : 'vm'}
      data={traces}
      layout={{
        autosize: true,
        dragmode: hasDraft ? 'select' : 'zoom',
        selectdirection: 'h',
        // Keep a user's zoom while labels change; focusing an interval changes uirevision.
        uirevision: focus?.revision ?? recordingId,
        selections: [],
        shapes: [
          ...items.filter((item) => item.id !== editingId),
          ...(hasDraft && draftStart !== '' && draftEnd !== '' && Number(draftEnd) > Number(draftStart)
            ? [{ start_seconds: draftStart, end_seconds: draftEnd }] : []),
        ].map((item) => ({
          type: 'rect', xref: 'x', yref: 'paper',
          x0: Number(item.start_seconds) / 60, x1: Number(item.end_seconds) / 60, y0: 0, y1: 1,
          // Neutral gray so annotations never read as an activity color.
          fillcolor: item.id === highlightedId ? 'rgba(29,29,31,0.14)' : 'rgba(29,29,31,0.06)',
          line: { color: 'rgba(29,29,31,0.35)', width: item.id === highlightedId ? 2 : 1 }, layer: 'below',
        })).concat(marked ? [{
          // The mistake picked with Previous / Next, outlined across every band and panel.
          type: 'rect', xref: 'x', yref: 'paper', x0: marked.start / 60, x1: marked.end / 60, y0: 0, y1: 1,
          fillcolor: 'rgba(68,119,170,0.08)', line: { color: '#4477AA', width: 2 }, layer: 'above' }] : [])
          .concat(picked?.outline ? [{
          // The stretch clicked on a predicted band, outlined while its details are open.
          type: 'rect', xref: 'x', yref: 'paper', x0: picked.parts[0].windows[0].start / 60, x1: picked.parts[0].windows.at(-1).end / 60,
          y0: 0, y1: 1, fillcolor: 'rgba(29,29,31,0.05)', line: { color: '#1D1D1F', width: 1.5, dash: 'dot' }, layer: 'above' }] : []),
        showlegend: showLegend,
        legend: { orientation: 'h', x: 1, xanchor: 'right', y: 1, yanchor: 'bottom', font: { size: 12 } },
        paper_bgcolor: '#ffffff',
        plot_bgcolor: '#ffffff',
        font: { family: FONT, size: 12, color: '#6E6E73' },
        xaxis: { title: { text: 'Minutes since recording start', standoff: 16 }, automargin: true,
          anchor: `y${shown.length + 1}`, ...timeRange },
        ...layoutAxes,
        annotations: bandLabels,
        height: area + margin.t + margin.b,
        margin,
      }}
      onSelected={onSelected}
      onClick={pickStretch}
      onDoubleClick={onReset}
      onInitialized={trackPlotArea}
      onUpdate={trackPlotArea}
      useResizeHandler
      className="signal-chart"
      style={{ height: area + margin.t + margin.b }}
      config={{
        responsive: true, displaylogo: false,
        // Only the buttons a reader needs: zoom in and out, reset, and save as an image.
        modeBarButtons: [['zoomIn2d', 'zoomOut2d', { name: 'Reset axes',
          icon: { width: 24, height: 24, path: 'M12 3 2 12h3v9h5v-6h4v6h5v-9h3L12 3z' },
          click: onReset,
        }, 'toImage']],
      }}
    />
    {/* Under the time axis, so the plot and its overlays never move when it opens. */}
    {plotArea && view && onPan && (
      <MiniMap activity={activity} total={length / vm.fs / 60} view={view} onPan={onPan}
        style={{ marginLeft: plotArea.l, width: plotArea.w }} />
    )}
    {plotArea && <div ref={hoverLine} className="hover-line" aria-hidden="true" style={{ top: plotArea.t, height: plotArea.h }} />}
    {/* A white cover that slides away left to right, so new predictions read as being drawn in. */}
    {prediction && plotArea && (
      <div key={prediction.runId} className="band-reveal" aria-hidden="true" style={{
        left: plotArea.l, width: plotArea.w,
        top: plotArea.t + ((BAND_PX + BAND_GAP) / area) * plotArea.h, height: ((bandsPx - BAND_PX - BAND_GAP) / area) * plotArea.h,
      }} />
    )}
    {picked?.parts.map((part) => (
      <StretchDetails key={part.model ?? 'model'} stretch={part} onClose={() => setPicked(null)} />
    ))}
    </div>
  )
})

// Details of one clicked stretch of the predicted band: when it was, how long, how sure the
// model was on average, and how many of its windows match the reference labels.
function StretchDetails({ stretch, onClose }) {
  const { windows, classes, model } = stretch
  const start = windows[0].start
  const end = windows.at(-1).end
  const label = ACTIVITIES[ACTIVITY_INDEX[windows[0].pred]].label
  const meanProb = classes.map((_, k) => windows.reduce((sum, w) => sum + w.probs[k], 0) / windows.length)
  const labeled = windows.filter((w) => w.true)
  const matching = labeled.filter((w) => w.true === w.pred).length
  return (
    <div className="stretch-details" role="region" aria-label="Selected stretch">
      <div className="stretch-details-head">
        <strong>{model ? `${model}: ` : ''}{label}</strong>
        <span>{clock(start)} to {clock(end)} ({windows.length} window{windows.length === 1 ? '' : 's'}, {duration(end - start)})</span>
        <button onClick={onClose} aria-label="Close stretch details">Close</button>
      </div>
      <p>Average probability across these windows: {classes.map((c, k) => `${c} ${Math.round(meanProb[k] * 100)}%`).join(', ')}.</p>
      <p>{labeled.length > 0
        ? `Reference labels agree for ${matching} of ${labeled.length} labeled windows.`
        : 'No reference labels in this stretch (non-study time), so agreement cannot be checked.'}</p>
    </div>
  )
}

// What a physical therapist reads from one recording, computed from the model's predictions.
const MODEL_NAMES = { tcn: 'TCN', mlp: 'MLP', experiment: 'new model' }
function ActivitySummary({ prediction, recording }) {
  const t = summarize(prediction.windows)
  const modelName = MODEL_NAMES[prediction.model] ?? 'model'
  const download = () => {
    const csv = summaryCsv(prediction.windows, recording, modelName, prediction.accuracy)
    const link = document.createElement('a')
    link.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }))
    link.download = `${recording.replace(/\.csv$/i, '').replace(/[^\w-]+/g, '_')}_${modelName}_summary.csv`
    link.click()
    setTimeout(() => URL.revokeObjectURL(link.href), 1000)
  }
  const stats = [
    ['Walking', `${t.walking.toFixed(1)} min`],
    ['Stairs (up + down)', `${t.stairs.toFixed(1)} min`],
    ['Driving', `${t.driving.toFixed(1)} min`],
    ['Walking bouts (12 s or more)', String(t.walks)],
    ['Longest bout', t.walks ? `${t.longestWalk.toFixed(1)} min` : '–'],
  ]
  return (
    <div className="activity-summary" aria-label="Activity summary from the model">
      {stats.map(([label, value]) => <div key={label}><span>{label}</span><strong>{value}</strong></div>)}
      <p className="summary-source">Estimated by the {modelName}
        <button className="summary-download" onClick={download}>Download CSV</button></p>
    </div>
  )
}

// The whole recording as one thin strip of activity colors, with a box over the part the plot
// shows. Drag the box to move along the recording, or click anywhere on the strip to jump there.
function MiniMap({ activity, total, view, onPan, style }) {
  const strip = useRef(null)
  const drag = useRef(null)
  const span = Math.min(view[1] - view[0], total)
  const clamp = (start) => Math.min(Math.max(start, 0), total - span)
  const minutesAt = (event) => {
    const r = strip.current.getBoundingClientRect()
    return ((event.clientX - r.left) / r.width) * total
  }
  const pct = (minutes) => `${(minutes / total) * 100}%`
  const zoomedIn = span < total * 0.98

  function onPointerDown(event) {
    const at = minutesAt(event)
    if (zoomedIn && at >= view[0] && at <= view[1]) {
      drag.current = { offset: at - view[0] }
      event.currentTarget.setPointerCapture(event.pointerId)
    } else {
      const start = clamp(at - span / 2)
      onPan([start, start + span], true)
    }
  }
  function onPointerMove(event) {
    if (!drag.current) return
    const start = clamp(minutesAt(event) - drag.current.offset)
    onPan([start, start + span], false)
  }
  function onKeyDown(event) {
    const step = { ArrowLeft: -0.25, ArrowRight: 0.25 }[event.key]
    if (!step) return
    event.preventDefault()
    const start = clamp(view[0] + step * span)
    onPan([start, start + span], true)
  }

  return (
    // Only opens once the plot is zoomed in; zoomed out it would repeat the Activity band.
    <div className={`mini-map${zoomedIn ? ' is-open' : ''}`} style={style} aria-hidden={!zoomedIn}>
      <span className="mini-map-label">All {Math.round(total)} min</span>
      <div ref={strip} className={`mini-map-strip${drag.current ? ' is-dragging' : ''}`}
        onPointerDown={onPointerDown} onPointerMove={onPointerMove}
        onPointerUp={() => { drag.current = null }} onPointerCancel={() => { drag.current = null }}>
        {activity.map((s, i) => (
          <i key={i} style={{ left: pct(s.start / 60), width: pct((s.end - s.start) / 60),
            background: ACTIVITIES[ACTIVITY_INDEX[s.code] ?? 5].color }} />
        ))}
        {<>
          <b className="mini-map-shade" style={{ left: 0, width: pct(Math.max(view[0], 0)) }} />
          <b className="mini-map-shade" style={{ left: pct(Math.min(view[1], total)), right: 0 }} />
          <span className="mini-map-window" role="slider"
            aria-label="Part of the recording shown" aria-valuemin={0} aria-valuemax={Math.round(total)}
            aria-valuenow={Math.round(view[0])} aria-valuetext={`${view[0].toFixed(1)} to ${view[1].toFixed(1)} minutes`}
            onKeyDown={onKeyDown} tabIndex={zoomedIn ? 0 : -1}
            style={{ left: pct(Math.max(view[0], 0)), width: pct(span) }} />
        </>}
      </div>
    </div>
  )
}

// Back-to-back windows the model got wrong, merged into stretches. When comparing,
// a "mistake" is a window where the TCN and the MLP give different answers.
const activityName = (code) => ACTIVITIES[ACTIVITY_INDEX[code]].label.toLowerCase()
function findMistakes(prediction) {
  const other = prediction.compare?.windows
  const stretches = []
  prediction.windows.forEach((w, i) => {
    const wrong = other ? w.pred !== other[i]?.pred : w.true !== null && w.pred !== w.true
    if (!wrong) return
    const text = other ? `TCN said ${activityName(w.pred)}, MLP said ${activityName(other[i].pred)}`
      : `${activityName(w.true)} predicted as ${activityName(w.pred)}`
    const last = stretches.at(-1)
    if (last && last.end === w.start && last.text === text) last.end = w.end
    else stretches.push({ start: w.start, end: w.end, text })
  })
  return stretches
}

function MistakeNav({ mistakes, index, onJump, comparing }) {
  const noun = comparing ? 'disagreement' : 'error'
  const current = mistakes[index]
  if (!mistakes.length) return <div className="mistake-nav"><span>No {noun}s in this recording.</span></div>
  return (
    <div className="mistake-nav" aria-label={`Step through ${noun}s`}>
      <button onClick={() => onJump(index <= 0 ? mistakes.length - 1 : index - 1)}>‹ Previous</button>
      <button onClick={() => onJump(index >= mistakes.length - 1 ? 0 : index + 1)}>Next {noun} ›</button>
      <span aria-live="polite">
        {current
          ? <><b>{index + 1} of {mistakes.length}:</b> {current.text[0].toUpperCase() + current.text.slice(1)}, {duration(current.end - current.start)} at {clock(current.start)}</>
          : `${mistakes.length} stretches of ${noun}s`}
      </span>
    </div>
  )
}

// Which network Run model uses. The MLP is the HW2 baseline, the TCN the HW4 model.
// Side-by-side numbers for "Compare both": each model's agreement, and where they disagree.
function CompareResult({ tcn, mlp }) {
  const differ = tcn.windows.filter((w, i) => w.pred !== mlp.windows[i]?.pred).length
  return (
    <span className="model-result">
      {tcn.accuracy !== null ? <>Agreement with true labels: TCN <b>{(tcn.accuracy * 100).toFixed(1)}%</b>, MLP <b>{(mlp.accuracy * 100).toFixed(1)}%</b> ({tcn.scored_windows} labeled windows, this participant)</>
        : <>The models disagree on {differ} of {tcn.windows.length} windows</>}
    </span>
  )
}

const MODEL_CHOICES = [['tcn', 'TCN (final)'], ['mlp', 'MLP (baseline)']]
function ModelPicker({ value, onChange, choices = MODEL_CHOICES }) {
  return (
    <div className="view-toggle" role="group" aria-label="Model">
      {choices.map(([id, label]) => (
        <button key={id} aria-pressed={value === id} onClick={() => onChange(id)}>{label}</button>
      ))}
    </div>
  )
}

// HW4: upload a left-wrist CSV (x, y, z in g at 100 Hz, optional activity column) and run a model on it.
function UploadViewer({ model: savedModel, setModel, onBusy }) {
  // Uploads run one model at a time; "Compare both" from the Data Viewer falls back to the TCN here.
  const model = savedModel === 'both' ? 'tcn' : savedModel
  const [file, setFile] = useState(null)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [working, setWorking] = useState(false)
  const visibleRangeRef = useRef(null)
  const [focus, setFocus] = useState(null)
  // Drag-and-drop: a counter, because dragging over child elements fires extra enter/leave events.
  const [dragging, setDragging] = useState(false)
  const dragDepth = useRef(0)
  const hasFiles = (event) => [...(event.dataTransfer?.types ?? [])].includes('Files')
  useEffect(() => { onBusy('upload', working) }, [working, onBusy])
  useEffect(() => () => onBusy('upload', false), [onBusy])

  async function run(chosenFile = file, chosenModel = model) {
    if (!chosenFile) return
    setWorking(true); setError('')
    try {
      if (!/\.csv$/i.test(chosenFile.name)) throw new Error('Choose a .csv file.')
      const response = await fetch(`/api/upload?model=${chosenModel}`, {
        method: 'POST', headers: { 'Content-Type': 'text/csv' }, body: await chosenFile.text() })
      const body = await response.json().catch(() => ({}))
      if (!response.ok) throw new Error(body.detail ?? 'Upload failed. Start the backend and retry.')
      setResult({ ...body, runId: Date.now() })
    } catch (failure) { setResult(null); setError(failure.message) }
    finally { setWorking(false) }
  }

  function pick(chosen) {
    setFile(chosen); setResult(null); setError('')
    if (chosen) run(chosen)
  }

  const dropHandlers = {
    onDragEnter: (event) => { if (!hasFiles(event)) return; event.preventDefault(); dragDepth.current += 1; setDragging(true) },
    onDragOver: (event) => { if (hasFiles(event)) event.preventDefault() },
    onDragLeave: () => { dragDepth.current = Math.max(0, dragDepth.current - 1); if (!dragDepth.current) setDragging(false) },
    onDrop: (event) => {
      event.preventDefault(); dragDepth.current = 0; setDragging(false)
      const dropped = event.dataTransfer.files?.[0]
      if (dropped) pick(dropped)
    },
  }
  const fileInput = (
    <input type="file" accept=".csv,text/csv" onChange={(event) => { pick(event.target.files?.[0] ?? null); event.target.value = '' }} />
  )

  // The plot expects the viewer's file format: 25 Hz magnitude in milli-g plus label segments.
  const plotData = useMemo(() => {
    if (!result) return null
    const { signal, segments } = result
    return {
      vm: toG({ fs: signal.fs, sensors: { lw: signal.vm } }),
      activity: segments.length ? segments
        : [{ start: 0, end: signal.duration_s, code: 99, label: 'No labels in file' }],
    }
  }, [result])

  return (
    <section className="chart-panel upload-panel" aria-label="Uploaded recording" {...dropHandlers}>
      {/* Once a file is showing, dropping another anywhere on the panel replaces it. */}
      {dragging && result && <div className="drop-overlay" aria-hidden="true">Drop to replace {file?.name}</div>}
      <div className="chart-header">
        <div className="upload-controls">
          {result && <label className="file-button">Choose another CSV{fileInput}</label>}
          <span className="recording-duration">
            {file ? `${file.name}${result ? `, ${duration(result.signal.duration_s)} recorded` : ''}` : 'No file chosen yet'}
            {result && <span className="recording-device">Model trained on left wrist, ActiGraph GT3X+, 100 Hz</span>}
          </span>
        </div>
        <span className="recording-duration">
          Example files: <a href="examples/wrist_with_labels.csv" download>with labels</a>,{' '}
          <a href="examples/wrist_no_labels.csv" download>without labels</a>
        </span>
      </div>
      <div className="model-strip">
        <div className="model-choice">
          <strong>Activity model</strong>
          <ModelPicker value={model} onChange={(m) => { setModel(m); if (file) run(file, m) }} />
        </div>
        <div className="annotation-actions">
          {result && result.accuracy !== null && (
            <span className="model-result">Agreement with labels in the file: <strong>{(result.accuracy * 100).toFixed(1)}%</strong> ({result.scored_windows} windows)</span>
          )}
          {result && result.accuracy === null && <span>{result.windows.length} windows predicted</span>}
          {working && <span>Running…</span>}
        </div>
      </div>
      {result && <ActivitySummary prediction={result} recording={file?.name ?? 'upload'} />}
      {error && <p className="viewer-message upload-error" role="alert">{error}</p>}
      {!result && (
        // The whole box is a label for the hidden file input, so clicking anywhere opens the file picker.
        // The walking trace from the logo draws in a loop while a file is over the box or being read.
        <label className={`drop-zone${dragging ? ' is-dragging' : ''}${working ? ' is-working' : ''}`}>
          <svg viewBox="0 0 1000 240" className="drop-trace" aria-hidden="true"><path d={WALK_PATH} pathLength="1" /></svg>
          <strong>{working ? `Reading ${file?.name}…` : dragging ? 'Drop to run the model' : 'Drag a CSV file here'}</strong>
          <span>or <span className="drop-choose">choose a file</span> from your computer</span>
          {fileInput}
        </label>
      )}
      {!result && (
        <div className="upload-help">
          <h2>File requirements</h2>
          <dl>
            <dt>Columns</dt><dd>x, y and z, acceleration in g</dd>
            <dt>Sampling rate</dt><dd>100 Hz, one row per sample</dd>
            <dt>Length</dt><dd>At least 4 s (400 rows)</dd>
            <dt>Labels (optional)</dt><dd>An activity column with the dataset codes (1 walking, 2 descending stairs,
              3 ascending stairs, 4 driving). With it, the app compares the model to the labels.</dd>
            <dt>Best results</dt><dd>ActiGraph GT3X+ on the left wrist, the setup the model was trained on. Other
              watches, other sampling rates or the right wrist can give less accurate results.</dd>
          </dl>
        </div>
      )}
      {plotData && (
        <>
          <div className="stage-legend" aria-label="Activity colors">
            {ACTIVITIES.map((a) => <span key={a.code}><i style={{ background: a.color }} />{a.label}</span>)}
          </div>
          <SignalPlot data={plotData} xyz={null} prediction={result}
            recordingId={`upload-${result.runId}`} focus={focus} visibleRangeRef={visibleRangeRef}
            highlightedId={null} items={[]} editingId={null} hasDraft={false} draftStart={undefined}
            draftEnd={undefined} onSelected={() => {}} onReset={() => setFocus({ range: null, revision: Date.now() })}
            onPan={(range) => setFocus({ range, revision: 'mini-map' })} />
        </>
      )}
    </section>
  )
}

export default App
