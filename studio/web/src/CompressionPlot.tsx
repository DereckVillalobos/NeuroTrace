import { useEffect, useRef, useState } from 'react'
import Plotly from 'plotly.js-basic-dist-min'
import type { Data, Layout } from 'plotly.js'
import type { Comparison, Trace } from './compression'
import { codecStyles, codecs, peak } from './compression'

export default function CompressionPlot({ result, channel, hidden, view, shared }: {
  result: Comparison
  channel: number
  hidden: ReadonlySet<Trace>
  view: 'time' | 'spectrum'
  shared: boolean
}) {
  const graph = useRef<HTMLDivElement>(null)
  const [failed, setFailed] = useState(false)
  const signalScale = Math.max(25, Math.ceil(peak([...result.original_uv, ...result.trials.flatMap(trial => trial.restored_uv)]) / 25) * 25)
  const residualScale = Math.max(1, Math.ceil(peak(result.trials.flatMap(trial => trial.residual_uv))))
  const amplitude = shared ? Math.max(signalScale, residualScale) : signalScale
  const residual = shared ? amplitude : residualScale

  useEffect(() => {
    const target = graph.current
    if (!target) return
    const spectrum = view === 'spectrum'
    const data: Data[] = []
    const db = (values: number[]) => values.map(value => 10 * Math.log10(Math.max(value, 1e-10)))
    const time = result.original_uv[channel].map((_, index) => result.start_s + index / result.sample_rate_hz)
    function add(key: Trace, samples: number[], residualTrace = false) {
      if (hidden.has(key)) return
      const label = key === 'original' ? 'Original' : codecs[key]
      data.push({
        x: spectrum ? result.frequency_hz : time, y: spectrum ? db(samples) : samples,
        type: 'scatter', mode: 'lines', yaxis: residualTrace ? 'y2' : 'y',
        name: residualTrace ? `${label} residual` : label,
        line: { ...codecStyles[key], width: key === 'original' ? 1.15 : 1.3, simplify: false },
        hovertemplate: spectrum ? '%{x:.1f} Hz · %{y:.2f} dB<extra>%{fullData.name}</extra>'
          : '%{x:.3f} s · %{y:.2f} µV<extra>%{fullData.name}</extra>',
      })
    }
    add('original', (spectrum ? result.original_spectrum : result.original_uv)[channel])
    const ordered = [...result.trials].sort((a, b) => Number(b.codec === 'zlib') - Number(a.codec === 'zlib'))
    for (const trial of ordered) {
      add(trial.codec, (spectrum ? trial.spectrum : trial.restored_uv)[channel])
      if (!spectrum) add(trial.codec, trial.residual_uv[channel], true)
    }
    const values = spectrum ? [...result.original_spectrum, ...result.trials.flatMap(trial => trial.spectrum)].flatMap(db) : []
    const spectrumRange = spectrum
      ? [Math.floor(Math.min(...values) / 10) * 10, Math.ceil(Math.max(...values) / 10) * 10 + 1]
      : []
    const axis = { gridcolor: '#404040', zerolinecolor: '#666666', fixedrange: true }
    const layout: Partial<Layout> = {
      autosize: true, margin: { l: 51, r: 25, t: 28, b: 35 },
      showlegend: false, hovermode: 'closest', paper_bgcolor: '#171717', plot_bgcolor: '#171717',
      font: { family: 'IBM Plex Mono, monospace', size: 11, color: '#bdbdbd' },
      xaxis: { ...axis, range: spectrum ? [0, result.sample_rate_hz / 2] : [result.start_s, result.end_s],
        anchor: spectrum ? 'y' : 'y2', ticksuffix: spectrum ? ' Hz' : ' s', nticks: 5 },
      yaxis: { ...axis, domain: spectrum ? [0, 1] : [.4, 1], range: spectrum ? spectrumRange : [-amplitude, amplitude], nticks: 5 },
      ...(spectrum ? {} : { yaxis2: { ...axis, domain: [0, .29], range: [-residual, residual], nticks: 3 } }),
      annotations: [
        { x: 0, y: 1, xref: 'paper', yref: 'paper', xanchor: 'left', yanchor: 'bottom', showarrow: false,
          text: spectrum ? 'POWER · dB re 1 µV²/Hz' : 'AMPLITUDE · µV' },
        ...(!spectrum ? [{ x: 0, y: .29, xref: 'paper' as const, yref: 'paper' as const,
          xanchor: 'left' as const, yanchor: 'bottom' as const, showarrow: false, text: 'RESIDUAL · µV' }] : []),
      ],
    }
    let active = true
    const observer = new ResizeObserver(() => {
      if (active && target.isConnected) void Promise.resolve(Plotly.Plots.resize(target)).catch(() => undefined)
    })
    void Plotly.newPlot(target, data, layout, { displaylogo: false, displayModeBar: false })
      .then(() => { if (active) { setFailed(false); observer.observe(target) } })
      .catch(() => { if (active) setFailed(true) })
    return () => { active = false; observer.disconnect(); Plotly.purge(target) }
  }, [result, channel, hidden, view, amplitude, residual])

  return (
    <figure className="compression-figure" aria-label="Codec comparison">
      <div ref={graph} className="compression-plot" aria-hidden="true" />
      {failed && <p role="alert">The comparison plot could not be drawn.</p>}
      <figcaption className="plot-caption">
        {view === 'time' ? <>
          <span>{shared ? 'Same scale' : 'Auto-scaled by pane'} · amplitude ±{amplitude} µV · residual ±{residual} µV</span>
          <span>Residual = original − reconstruction</span>
        </> : <span>Shared auto-scale · Welch · 256 samples per segment</span>}
      </figcaption>
    </figure>
  )
}
