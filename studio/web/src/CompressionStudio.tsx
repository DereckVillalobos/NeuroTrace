import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { useLocalResource } from './api'
import type { Overview } from './api'
import type { Codec, Comparison, Trace } from './compression'
import { codecStyles, codecs } from './compression'
import { timeLabel } from './signal'
import { PanelState } from './SignalMonitor'

const CompressionPlot = lazy(() => import('./CompressionPlot'))

function Results({ result }: { result: Comparison }) {
  const [channel, setChannel] = useState(0)
  const [hidden, setHidden] = useState<ReadonlySet<Trace>>(new Set())
  const [view, setView] = useState<'time' | 'spectrum'>('time')
  const [shared, setShared] = useState(false)
  const traces: Trace[] = ['original', ...result.trials.map(trial => trial.codec)]
  return (
    <>
      <div className="result-header">
        <div>
          <h2>{result.source === 'precomputed' ? 'Precomputed measurement' : 'Executed in Studio'}</h2>
          <p>{result.recording_id} · seed {result.seed} · {timeLabel(result.start_s)}–{timeLabel(result.end_s)} · raw float32 · {result.sample_rate_hz} Hz</p>
        </div>
        <label>Channel <select value={channel} onChange={event => setChannel(Number(event.target.value))}>
          {result.channel_names.map((name, index) => <option key={name} value={index}>{name}</option>)}
        </select></label>
      </div>
      <div className="results-grid"><section className="plot-workspace" aria-label="Signal and spectrum">
      <div className="comparison-controls">
        <div role="group" aria-label="Plot view" className="view-buttons">
          <button type="button" aria-pressed={view === 'time'} onClick={() => setView('time')}>Time & residual</button>
          <button type="button" aria-pressed={view === 'spectrum'} onClick={() => setView('spectrum')}>Power spectrum</button>
        </div>
        {view === 'time' && <label className="choice"><input type="checkbox" checked={shared} onChange={event => setShared(event.target.checked)} /> Same scale for both panes</label>}
      </div>
      <fieldset className="channel-choices trace-choices"><legend>Visible traces</legend>
        {traces.map(trace => <label key={trace}>
          <input type="checkbox" checked={!hidden.has(trace)} onChange={() => setHidden(current => {
            const next = new Set(current)
            if (next.has(trace)) next.delete(trace)
            else next.add(trace)
            return next
          })} />
          <i className="trace-key" data-original={trace === 'original'} style={{ color: codecStyles[trace].color }} aria-hidden="true" />
          {trace === 'original' ? 'Original' : codecs[trace]}
        </label>)}
      </fieldset>
      {traces.every(trace => hidden.has(trace)) ? <PanelState message="Show a trace to display the comparison." /> : (
        <Suspense fallback={<PanelState message="Preparing comparison plot…" />}>
          <CompressionPlot result={result} channel={channel} hidden={hidden} view={view} shared={shared} />
        </Suspense>
      )}
      </section>
      <aside className="storage-summary" aria-labelledby="storage-title">
        <h2 id="storage-title">Storage saved</h2>
        <p>Encoded stream vs. float32</p>
        {result.trials.map(trial => {
          const saving = trial.metrics.storage_reduction
          return <div className="storage-entry" key={trial.codec}>
            <div><strong>{codecs[trial.codec]}</strong><span>{saving < 0 ? `+${(-100 * saving).toFixed(1)}% larger` : `${(100 * saving).toFixed(1)}% saved`}</span></div>
            <div className="storage-track" aria-hidden="true">
              <i style={{ width: `${Math.max(0, saving) * 100}%`, backgroundColor: codecStyles[trial.codec].color }} />
            </div>
          </div>
        })}
      </aside></div>
      <section className="measured-output" aria-labelledby="metrics-title">
        <div className="result-header"><div><h2 id="metrics-title">Measured output</h2><p>Both channels · one window</p></div></div>
        <div className="table-scroll" tabIndex={0} role="region" aria-label="Codec metrics">
          <table>
            <thead><tr><th scope="col">Measure</th>{result.trials.map(trial =>
              <th scope="col" key={trial.codec}>{codecs[trial.codec]}<small>{trial.nominal_target ? `Nominal ${trial.nominal_target}×` : 'Lossless'}</small></th>)}</tr></thead>
            <tbody>
              {([
                ['Effective ratio', m => `${m.effective_ratio.toFixed(2)}×`],
                ['Storage saved', m => `${(100 * m.storage_reduction).toFixed(1)}% · ${(m.float32_reference_bytes - m.encoded_bytes).toLocaleString()} B`],
                ['Encoded stream', m => `${m.encoded_bytes.toLocaleString()} B`],
                ['Float32 reference', m => `${m.float32_reference_bytes.toLocaleString()} B`],
                ['Rate', m => `${m.bits_per_sample.toFixed(2)} bit/sample`],
                ['RMSE', m => `${m.rmse_uv.toFixed(2)} µV`],
                ['PRD', m => m.prd_percent === null ? 'Not estimable' : `${m.prd_percent.toFixed(2)}%`],
                ['Encode / decode', m => `${m.encode_ms_per_window_p50.toFixed(3)} / ${m.decode_ms_per_window_p50.toFixed(3)} ms`],
                ['Decoder artifact', m => `${m.decoder_artifact_bytes.toLocaleString()} B`],
                ['Ratio incl. decoder', m => `${m.ratio_with_decoder.toFixed(2)}×`],
                ['Full model artifact', m => `${m.full_autoencoder_artifact_bytes.toLocaleString()} B`],
              ] satisfies [string, (m: Comparison['trials'][number]['metrics']) => string][]).map(([label, format]) =>
                <tr key={label}><th scope="row">{label}</th>{result.trials.map(trial => <td key={trial.codec}>{format(trial.metrics)}</td>)}</tr>)}
            </tbody>
          </table>
        </div>
        <p className="measurement-note">Savings compare the complete encoded stream with raw float32. A negative value means expansion. Timings describe one local pass.</p>
        {result.autoencoder_sha256 && <p className="measurement-note digest">Verified synthetic model SHA-256 · {result.autoencoder_sha256}</p>}
      </section>
    </>
  )
}

export function CompressionStudio({ overview }: { overview: Overview }) {
  const example = useLocalResource<Comparison>('/api/v1/compression/example')
  const capabilities = useLocalResource<{ autoencoder_available: boolean; autoencoder_target: number }>('/api/v1/compression/capabilities')
  const model = capabilities.resource.status === 'ready' ? capabilities.resource.data : undefined
  const [request, setRequest] = useState<{ start: number; target: number; codecs: Codec[] }>({ start: 20, target: 8, codecs: ['uniform', 'haar', 'zlib'] })
  const [live, setLive] = useState<Comparison>()
  const [running, setRunning] = useState(false)
  const [error, setError] = useState('')
  const controller = useRef<AbortController | null>(null)
  useEffect(() => () => controller.current?.abort(), [])
  const result = live ?? (example.resource.status === 'ready' ? example.resource.data : undefined)

  async function run(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (controller.current || !request.codecs.length) return
    const abort = new AbortController()
    controller.current = abort
    setRunning(true)
    setError('')
    try {
      const response = await fetch('/api/v1/compression/compare', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        signal: AbortSignal.any([abort.signal, AbortSignal.timeout(20000)]), redirect: 'error', cache: 'no-store',
        body: JSON.stringify({ start_s: request.start, target: request.target, codecs: request.codecs }),
      })
      if (!response.ok) throw new Error(response.status === 429 ? 'A comparison is already running. Try again shortly.' : 'The local API could not run this comparison.')
      setLive(await response.json() as Comparison)
    } catch (failure) {
      if (!abort.signal.aborted) setError(failure instanceof Error ? failure.message : 'Comparison failed.')
    } finally {
      if (!abort.signal.aborted) setRunning(false)
      controller.current = null
    }
  }

  return (
    <div className="compression-body">
      <form onSubmit={run} className="experiment-controls">
        <fieldset disabled={running} className="channel-choices"><legend>Codecs to compare</legend>
          {(Object.keys(codecs) as Codec[]).map(codec => <label key={codec}>
            <input type="checkbox" checked={request.codecs.includes(codec)}
              disabled={codec === 'autoencoder' && (!model?.autoencoder_available || request.target !== model.autoencoder_target)}
              onChange={event => setRequest(value => ({ ...value, codecs: event.target.checked ? [...value.codecs, codec] : value.codecs.filter(item => item !== codec) }))} />
            {codecs[codec]}
          </label>)}
        </fieldset>
        <div className="experiment-params">
          <label>Start (s) <input type="number" min={0} max={overview.duration_s - overview.window_s} value={Number.isNaN(request.start) ? '' : request.start} required disabled={running} onChange={event => setRequest(value => ({ ...value, start: event.target.valueAsNumber }))} /></label>
          <label>Nominal target <select value={request.target} disabled={running} onChange={event => {
            const target = Number(event.target.value)
            setRequest(value => ({ ...value, target, codecs: target === model?.autoencoder_target ? value.codecs : value.codecs.filter(codec => codec !== 'autoencoder') }))
          }}>{[2, 4, 8, 16, 32].map(target => <option key={target} value={target}>{target}×</option>)}</select></label>
          <button className="run-button" type="submit" disabled={running || !request.codecs.length}>{running ? 'Running…' : 'Run comparison'}</button>
        </div>
      </form>
      <p className="measurement-note">
        {model?.autoencoder_available ? 'Verified synthetic autoencoder · nominal 8× only.' :
          capabilities.resource.status === 'loading' ? 'Checking the synthetic autoencoder…' : 'Verified autoencoder unavailable in this environment.'}
        {live && <button className="text-button" type="button" disabled={running} onClick={() => { setLive(undefined); setError('') }}>Return to precomputed measurement</button>}
      </p>
      {running && <p role="status" className="inline-state">Running a local synthetic comparison. The displayed result retains its source label.</p>}
      {error && <p role="alert" className="inline-state">{error}</p>}
      {result ? <Results key={result.source + result.start_s + result.target + result.trials.map(trial => trial.codec).join(',')} result={result} /> : (
        <PanelState error={example.resource.status === 'error'} retry={example.resource.status === 'error' ? example.retry : undefined}
          message={example.resource.status === 'error' ? 'The precomputed measurement could not be loaded.' : 'Loading precomputed measurement…'} />
      )}
    </div>
  )
}
