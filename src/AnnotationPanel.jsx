import { useEffect, useRef } from 'react'
import { clock as formatTime } from './timeFormat'

export function AnnotationForm({ annotations: a }) {
  const formRef = useRef(null)
  const open = Boolean(a.draft)
  // Adding or editing from the list brings the form into view. Selecting a new
  // interval does not scroll again, so the user can keep interacting with plots.
  useEffect(() => {
    if (open) formRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' })
  }, [open])
  if (!a.draft) return null
  const update = (field, value) => a.setDraft((current) => ({ ...current, [field]: value }))
  return (
    <form ref={formRef} className="annotation-form" onSubmit={a.save}>
      <h3>{a.editingId ? 'Edit annotation' : 'New annotation'}</h3>
      <p>Drag across the plot or enter times in seconds from the start of the recording.</p>
      <fieldset disabled={a.saving}>
        <div className="annotation-fields">
          <label>Start (seconds)<input type="number" step="any" required value={a.draft.start_seconds} onChange={(e) => update('start_seconds', e.target.value)} /></label>
          <label>End (seconds)<input type="number" step="any" required value={a.draft.end_seconds} onChange={(e) => update('end_seconds', e.target.value)} /></label>
          <label className="annotation-label">Label<input maxLength={100} required placeholder="e.g. Irregular gait" value={a.draft.label} onChange={(e) => update('label', e.target.value)} /></label>
          <label className="annotation-note">Note (optional)<textarea maxLength={2000} rows={2} value={a.draft.note} onChange={(e) => update('note', e.target.value)} /></label>
        </div>
        <div className="annotation-actions"><button className="primary-button" type="submit">{a.saving ? 'Saving…' : 'Save annotation'}</button><button type="button" onClick={a.cancel}>Cancel</button></div>
      </fieldset>
      {a.message && <p role="status">{a.message}</p>}
    </form>
  )
}

export default function AnnotationPanel({ annotations: a, onFocus, highlightedId, onHighlight }) {
  // No card until there is something to list; the Add annotation button stays in the viewer header.
  if (!a.loading && !a.error && !a.items.length) return (
    <>
      {!a.draft && a.message && !CONFIRMATIONS.includes(a.message) && <p className="viewer-message" role="status">{a.message}</p>}
      <Toast message={CONFIRMATIONS.includes(a.message) ? a.message : ''} />
    </>
  )
  return (
    <section className="annotation-panel" aria-label="Saved annotations">
      <div className="annotation-panel-heading"><h2>Annotations <span>({a.items.length})</span></h2></div>
      {a.loading ? <p role="status">Loading annotations…</p> : a.error ? (
        <div role="alert"><p>{a.error}</p><button onClick={a.retry}>Retry</button></div>
      ) : !a.items.length && <p>No annotations yet.</p>}
      {!a.draft && a.message && !CONFIRMATIONS.includes(a.message) && <p role="status">{a.message}</p>}
      <Toast message={CONFIRMATIONS.includes(a.message) ? a.message : ''} />
      <ul className="annotation-list">
        {a.items.map((item) => <li key={item.id} className={highlightedId === item.id ? 'highlighted-annotation' : ''} onMouseEnter={() => onHighlight(item.id)} onMouseLeave={() => onHighlight(null)} onFocus={() => onHighlight(item.id)} onBlur={() => onHighlight(null)}>
          <div className="annotation-details"><button className="annotation-jump" onClick={() => onFocus(item)} aria-label={`Zoom to ${item.label}`}>{item.label}</button>
            <span>{formatTime(item.start_seconds)} to {formatTime(item.end_seconds)}</span>
            {item.note && <p>{item.note}</p>}</div>
          <div className="annotation-actions">
            <button disabled={a.saving} onClick={() => a.edit(item)}>Edit</button>
            {a.deleteId === item.id ? <><button disabled={a.saving} onClick={() => a.remove(item.id)}>Confirm delete</button><button onClick={() => a.setDeleteId(null)}>Keep</button></>
              : <button disabled={a.saving} onClick={() => a.setDeleteId(item.id)}>Delete</button>}
          </div>
        </li>)}
      </ul>
    </section>
  )
}

// Short confirmations appear as a message that rises from the bottom of the screen and fades.
const CONFIRMATIONS = ['Annotation saved.', 'Annotation deleted.']

function Toast({ message }) {
  // Mounts each time a confirmation appears; the CSS animation fades it out, so no timer is needed.
  return message ? <div key={message} className="toast" role="status">{message}</div> : null
}
