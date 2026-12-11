import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'

// A short click-through guide. Each step outlines one part of the page (found by a CSS selector)
// and shows a note next to it. A step can run something first (onEnter), such as Run model,
// and the guide waits until its part of the page has appeared.
export default function Guide({ steps, onClose }) {
  const [index, setIndex] = useState(0)
  const [rect, setRect] = useState(null)
  const card = useRef(null)
  const step = steps[index]
  const last = index === steps.length - 1

  // Find the step's element, scroll it into view, and track where it is on screen.
  const measure = useCallback(() => {
    const element = document.querySelector(step.target)
    if (!element) { setRect(null); return false }
    const r = element.getBoundingClientRect()
    setRect({ top: r.top, left: r.left, width: r.width, height: r.height })
    return true
  }, [step.target])

  useEffect(() => {
    let cancelled = false
    step.onEnter?.()
    const started = performance.now()
    const find = () => {
      if (cancelled) return
      const element = document.querySelector(step.target)
      if (element) {
        const smooth = !window.matchMedia('(prefers-reduced-motion: reduce)').matches
        element.scrollIntoView({ behavior: smooth ? 'smooth' : 'auto', block: 'center' })
        measure()
      } else if (performance.now() - started < 8000) setTimeout(find, 150)   // e.g. waiting for Run model
    }
    find()
    return () => { cancelled = true }
  }, [index]) // eslint-disable-line react-hooks/exhaustive-deps -- run once per step

  useEffect(() => {
    const update = () => measure()
    window.addEventListener('scroll', update, true)
    window.addEventListener('resize', update)
    const timer = setInterval(update, 300)           // the page can shift while the plot redraws
    return () => { window.removeEventListener('scroll', update, true); window.removeEventListener('resize', update); clearInterval(timer) }
  }, [measure])

  useEffect(() => {
    const onKey = (event) => {
      if (event.key === 'Escape') onClose()
      if (event.key === 'ArrowRight' && !last) setIndex((i) => i + 1)
      if (event.key === 'ArrowLeft' && index > 0) setIndex((i) => i - 1)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [index, last, onClose])

  useEffect(() => { card.current?.querySelector('.guide-next')?.focus() }, [index])

  // Put the note under the outlined part if it fits, otherwise above it.
  const [cardStyle, setCardStyle] = useState({})
  useLayoutEffect(() => {
    if (!rect || !card.current) return
    const pad = 10, gap = 14, h = card.current.offsetHeight, w = card.current.offsetWidth
    const below = rect.top + rect.height + pad + gap
    const top = below + h < window.innerHeight - 12 ? below : Math.max(12, rect.top - pad - gap - h)
    const left = Math.min(Math.max(12, rect.left), window.innerWidth - w - 12)
    setCardStyle({ top, left })
  }, [rect, index])

  const pad = 8
  return (
    <div className="guide" role="dialog" aria-modal="true" aria-labelledby="guide-title">
      {rect && <div className="guide-spotlight" style={{
        top: rect.top - pad, left: rect.left - pad, width: rect.width + 2 * pad, height: rect.height + 2 * pad,
      }} />}
      <div ref={card} className="guide-card" style={rect ? cardStyle : { top: '40%', left: 'calc(50% - 170px)' }}>
        <p className="guide-count">{index + 1} of {steps.length}</p>
        <h2 id="guide-title">{step.title}</h2>
        <p>{rect ? step.text : 'Loading…'}</p>
        <div className="guide-buttons">
          <button className="link-button" onClick={onClose}>Close</button>
          <span>
            {index > 0 && <button onClick={() => setIndex((i) => i - 1)}>Back</button>}
            <button className="primary-button guide-next" onClick={() => (last ? onClose() : setIndex((i) => i + 1))}>
              {last ? 'Done' : 'Next'}</button>
          </span>
        </div>
      </div>
    </div>
  )
}
