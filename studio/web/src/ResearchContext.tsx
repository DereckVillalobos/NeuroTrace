import { useId, useRef, useState } from 'react'
import { ArrowUpRight } from 'lucide-react'
import type { Marker, Overview } from './api'
import { audits } from './sections'
import { timeLabel } from './signal'

export function Inventory({ overview, kind }: { overview: Overview; kind?: 'Model' | 'Codec' }) {
  return (
    <section className="inventory" aria-label="Engine inventory">
      <h2>Engine inventory</h2>
      {(['Model', 'Codec'] as const).filter(group => !kind || group === kind).map(group => {
        const items = overview.inventory.filter(item => item.kind === group)
        return (
          <section className="inventory-group" key={group}>
            <h3>{group}s <span>{items.length}</span></h3>
            <ul>{items.map(item => <li key={item.name}>{item.name}</li>)}</ul>
          </section>
        )
      })}
    </section>
  )
}

export function AuditHistory() {
  return (
    <section className="audit-history">
      <h2>Audit history</h2>
      <ul className="audit-list">
        {audits.map(audit => (
          <li key={audit.version}>
            <span>{audit.version}</span>
            <div><strong>{audit.area}</strong><small>{audit.note}</small></div>
          </li>
        ))}
      </ul>
    </section>
  )
}

const tabs = ['Record', 'Engine', 'Audits'] as const
type Tab = typeof tabs[number]

export function ResearchInspector({ overview, markers, indexed, start, seek }: {
  overview: Overview
  markers: Marker[]
  indexed: boolean
  start: number
  seek: (start: number) => void
}) {
  const id = useId()
  const [tab, setTab] = useState<Tab>('Record')
  const buttons = useRef<(HTMLButtonElement | null)[]>([])
  const end = start + overview.window_s
  const isVisible = (marker: Marker) => marker.start_s < end && marker.end_s > start
  return (
    <aside className="research-inspector" aria-label="Recording inspector">
      <div className="inspector-tabs" role="tablist" aria-label="Inspector views" onKeyDown={event => {
        const index = tabs.indexOf(tab)
        const next = { ArrowLeft: (index + tabs.length - 1) % tabs.length, ArrowRight: (index + 1) % tabs.length, Home: 0, End: tabs.length - 1 }[event.key]
        if (next === undefined) return
        event.preventDefault()
        setTab(tabs[next])
        buttons.current[next]?.focus()
      }}>
        {tabs.map((item, index) => (
          <button key={item} ref={element => { buttons.current[index] = element }} type="button"
            id={`${id}-${item}-tab`} role="tab" aria-controls={`${id}-${item}-panel`}
            aria-selected={tab === item} tabIndex={tab === item ? 0 : -1} onClick={() => setTab(item)}>
            {item}
          </button>
        ))}
      </div>
      {tabs.map(item => (
        <div key={item} id={`${id}-${item}-panel`} role="tabpanel" tabIndex={0}
          aria-labelledby={`${id}-${item}-tab`} className="inspector-content" hidden={tab !== item}>
          {item === 'Record' && (
            <div className="record-ledger"><section>
              <h2>Active dataset</h2>
              <dl className="specs">
                <div><dt>Source</dt><dd>Built-in artificial fixture</dd></div>
                <div><dt>Sample rate</dt><dd>{overview.sample_rate_hz} Hz</dd></div>
                <div><dt>Channels</dt><dd>{overview.channel_names.length}</dd></div>
                <div><dt>Duration</dt><dd>{timeLabel(overview.duration_s)}</dd></div>
                <div><dt>Seed</dt><dd>{overview.seed}</dd></div>
              </dl></section>
              <section className="inspector-annotations">
                <h3>{indexed ? 'Fixture annotations' : 'Window annotations'}</h3>
                {markers.length ? (
                  <ul>{markers.map((marker, index) => (
                    <li key={`${marker.start_s}-${marker.end_s}`}>
                      <button type="button" className="annotation-jump" data-visible={isVisible(marker)}
                        onClick={() => seek(Math.floor(marker.start_s))}>
                        <strong>{indexed && `A${String(index + 1).padStart(2, '0')} · `}{timeLabel(Math.floor(marker.start_s))}–{timeLabel(Math.floor(marker.end_s))}</strong>
                        <ArrowUpRight size={14} aria-hidden="true" />
                        <small>{isVisible(marker) ? 'In window · Jump to start' : 'Jump to start'}</small>
                      </button>
                    </li>
                  ))}</ul>
                ) : <p className="subdued">No annotations in this window.</p>}
              </section>
              <section><h2>Engine register</h2>
                <dl className="specs">
                  <div><dt>Engine</dt><dd>v{overview.engine_version}</dd></div>
                  <div><dt>Inventory</dt><dd>{overview.inventory.filter(item => item.kind === 'Model').length} models · {overview.inventory.filter(item => item.kind === 'Codec').length} codecs</dd></div>
                  <div><dt>Session</dt><dd>Synthetic fixture</dd></div>
                </dl>
              </section>
            </div>
          )}
          {item === 'Engine' && (
            <>
              <h2>Pipeline status</h2>
              <dl className="specs engine-specs">
                <div><dt>Synthetic pipeline</dt><dd>Ready</dd></div>
                <div><dt>Active runs</dt><dd>{overview.active_runs}</dd></div>
                <div><dt>Scientific engine</dt><dd>v{overview.engine_version}</dd></div>
              </dl>
              <Inventory overview={overview} />
            </>
          )}
          {item === 'Audits' && <AuditHistory />}
        </div>
      ))}
    </aside>
  )
}
