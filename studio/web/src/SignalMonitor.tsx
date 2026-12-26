import { Suspense, lazy, useState } from 'react'
import type { PointerEvent, ReactNode } from 'react'
import { Activity, ArrowLeft, ArrowRight, CircleAlert, RefreshCw } from 'lucide-react'
import type { Marker, Overview, SignalWindow } from './api'
import { useLocalResource } from './api'
import { ResearchInspector } from './ResearchContext'
import { adjacentWindow, timeLabel } from './signal'
import { syntheticProfile } from './syntheticProfile'

const SignalPlot = lazy(() => import('./SignalPlot'))

export function PanelState({ error = false, retry, message }: {
  error?: boolean; retry?: () => void; message: string
}) {
  return (
    <div className="panel-state" role={error ? 'alert' : 'status'}>
      {error ? <CircleAlert size={20} aria-hidden="true" /> : <Activity size={20} aria-hidden="true" />}
      <p>{message}</p>
      {retry && <button type="button" className="button" onClick={retry}><RefreshCw size={14} aria-hidden="true" /> Retry</button>}
    </div>
  )
}

function Transport({ start, duration, windowSeconds, markers, seek }: {
  start: number
  duration: number
  windowSeconds: number
  markers: Marker[]
  seek: (start: number) => void
}) {
  const last = duration - windowSeconds
  const [preview, setPreview] = useState<number>()
  const selection = preview ?? start
  const label = (position: number) => `${timeLabel(position)} – ${timeLabel(position + windowSeconds)}`
  const percentage = (seconds: number) => `${100 * seconds / duration}%`
  function pointerPosition(event: PointerEvent<HTMLInputElement>) {
    const { left, width } = event.currentTarget.getBoundingClientRect()
    return adjacentWindow(0, Math.round((event.clientX - left) / width * duration), last)
  }

  return (
    <div className="transport-dock">
      <div className="window-actions" aria-label="Time window" role="group">
        <button type="button" className="icon-button" aria-label="Previous signal window" aria-disabled={start === 0}
          onClick={() => seek(start - windowSeconds)}><ArrowLeft size={17} aria-hidden="true" /></button>
        <output aria-label="Current signal window">{label(start)}</output>
        <button type="button" className="icon-button" aria-label="Next signal window" aria-disabled={start === last}
          onClick={() => seek(start + windowSeconds)}><ArrowRight size={17} aria-hidden="true" /></button>
      </div>
      <div className="timeline">
        <div className="timeline-heading"><label htmlFor="signal-position">Recording position</label><span>{windowSeconds} s window</span></div>
        <div className="timeline-track">
          {markers.map(marker => (
            <i key={marker.start_s} className="timeline-marker" aria-hidden="true"
              style={{ left: percentage(marker.start_s), width: percentage(marker.end_s - marker.start_s) }} />
          ))}
          <div className="timeline-selection" aria-hidden="true"
            style={{ left: percentage(selection), width: percentage(windowSeconds) }} />
          <input id="signal-position" type="range" min={0} max={last} step={1} value={selection}
            aria-valuetext={label(selection)} onChange={event => seek(Number(event.target.value))}
            onPointerDown={event => {
              if (!event.isPrimary || event.button !== 0) return
              event.preventDefault()
              event.currentTarget.focus({ preventScroll: true })
              event.currentTarget.setPointerCapture(event.pointerId)
              setPreview(pointerPosition(event))
            }}
            onPointerMove={event => {
              if (event.currentTarget.hasPointerCapture(event.pointerId)) setPreview(pointerPosition(event))
            }}
            onPointerUp={event => {
              if (!event.currentTarget.hasPointerCapture(event.pointerId)) return
              seek(pointerPosition(event))
              setPreview(undefined)
            }}
            onLostPointerCapture={() => setPreview(undefined)} />
        </div>
        <div className="timeline-labels" aria-hidden="true">
          {[0, 1, 2, 3, 4].map(part => <span key={part}>{timeLabel(Math.round(part * duration / 4))}</span>)}
        </div>
      </div>
    </div>
  )
}

export function SignalMonitor({ overview, inspector = false, explorer = false, heading }: {
  overview: Overview
  inspector?: boolean
  explorer?: boolean
  heading?: ReactNode
}) {
  const last = overview.duration_s - overview.window_s
  const [start, setStart] = useState(() => Math.min(20, last))
  const { resource, retry } = useLocalResource<SignalWindow>(`/api/v1/synthetic/window?start_s=${start}`)
  const [selection, setSelection] = useState(overview.channel_names)
  const [showRaw, setShowRaw] = useState(true)
  const [showProcessed, setShowProcessed] = useState(false)
  const [zoom, setZoom] = useState(4)
  const [dragMode, setDragMode] = useState<'zoom' | 'pan'>('zoom')
  const processed = useLocalResource<{ samples_uv: number[][] }>(
    explorer && showProcessed ? `/api/v1/synthetic/preprocessed?start_s=${start}` : undefined,
  )
  const signal = resource.status === 'ready' ? resource.data : undefined
  const profile = syntheticProfile(overview)
  const markers = profile?.markers ?? signal?.markers ?? []
  const seek = (position: number) => setStart(adjacentWindow(0, position, last))

  return (
    <div className={inspector ? 'monitor-layout has-inspector' : 'monitor-layout'}>
      <section className="signal-workbench" aria-label="Signal preview">
        {heading}
        <Transport start={start} duration={overview.duration_s} windowSeconds={overview.window_s} markers={markers} seek={seek} />
        {explorer && (
          <div className="explorer-tools">
            <fieldset className="channel-choices"><legend>Channels</legend>
              {overview.channel_names.map(name => <label key={name}>
                <input type="checkbox" checked={selection.includes(name)}
                  onChange={event => setSelection(current => event.target.checked ? [...current, name] : current.filter(item => item !== name))} />
                {name}
              </label>)}
            </fieldset>
            <fieldset className="channel-choices"><legend>Signals</legend>
              <label><input type="checkbox" checked={showRaw} onChange={event => setShowRaw(event.target.checked)} /> Original</label>
              <label><input type="checkbox" checked={showProcessed} onChange={event => setShowProcessed(event.target.checked)} /> Band-pass</label>
            </fieldset>
            <div className="explorer-options">
              <label>View <select value={zoom} onChange={event => setZoom(Number(event.target.value))}>
                <option value={4}>4 s</option><option value={2}>2 s</option><option value={1}>1 s</option>
              </select></label>
              <label>Drag <select value={dragMode} onChange={event => setDragMode(event.target.value === 'pan' ? 'pan' : 'zoom')}>
                <option value="zoom">Zoom</option><option value="pan">Pan</option>
              </select></label>
            </div>
          </div>
        )}
        {explorer && showProcessed && processed.resource.status === 'loading' && <p role="status" className="inline-state">Loading band-pass signal…</p>}
        {explorer && showProcessed && processed.resource.status === 'error' && <p role="alert" className="inline-state">Band-pass signal unavailable. <button type="button" onClick={processed.retry}>Retry band-pass</button></p>}
        {signal ? (
          signal.samples_uv.length ? (
            <Suspense fallback={<PanelState message="Preparing the signal plot…" />}>
              {explorer && (!selection.length || (!showRaw && !showProcessed))
                ? <PanelState message="Select a channel and a signal to display." />
                : <SignalPlot signal={signal} recordingLimit={profile?.amplitudeUv}
                    selected={explorer ? selection : undefined} showRaw={!explorer || showRaw}
                    processed={explorer && showProcessed && processed.resource.status === 'ready' ? processed.resource.data.samples_uv : undefined}
                    viewSeconds={explorer ? zoom : undefined} dragMode={dragMode} />}
            </Suspense>
          ) : <PanelState message="No samples are available for this window." />
        ) : <PanelState message={resource.status === 'error' ? 'The local API could not load this window.' : 'Loading signal window…'}
          error={resource.status === 'error'} retry={resource.status === 'error' ? retry : undefined} />}
      </section>
      {inspector && <ResearchInspector overview={overview} markers={markers} indexed={Boolean(profile)} start={start} seek={seek} />}
    </div>
  )
}
