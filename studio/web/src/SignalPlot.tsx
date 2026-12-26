import { useEffect, useRef, useState } from 'react'
import Plotly from 'plotly.js-basic-dist-min'
import type { Data, Layout, Shape } from 'plotly.js'
import type { SignalWindow } from './api'
import { amplitudeLimit, sampleTime } from './signal'

export default function SignalPlot({ signal, recordingLimit, selected, showRaw = true, processed, viewSeconds, dragMode = 'zoom' }: {
  signal: SignalWindow
  recordingLimit?: number
  selected?: string[]
  showRaw?: boolean
  processed?: number[][]
  viewSeconds?: number
  dragMode?: 'zoom' | 'pan'
}) {
  const graph = useRef<HTMLDivElement>(null)
  const [failed, setFailed] = useState<SignalWindow>()
  const windowLimit = Math.max(amplitudeLimit(signal), processed ? amplitudeLimit({ ...signal, samples_uv: processed }) : 0)
  const fixedScale = recordingLimit !== undefined && windowLimit <= recordingLimit
  const limit = fixedScale ? recordingLimit : windowLimit
  const { channel_names: names, start_s: start, end_s: end, sample_rate_hz: rate } = signal

  useEffect(() => {
    const target = graph.current
    if (!target) return
    let active = true
    const visible = names.flatMap((name, index) => !selected || selected.includes(name) ? [index] : [])
    const offsets = visible.map((_, index) => (visible.length - index - 1) * 2 * limit)
    const x = signal.samples_uv[0].map((_, index) => sampleTime(start, index, rate))
    const data: Data[] = []
    const traces = (samples: number[][], filtered: boolean) => visible.forEach((index, lane) => {
      data.push({
        x, y: samples[index].map(sample => sample + offsets[lane]), customdata: samples[index],
        type: 'scatter', mode: 'lines', name: `${names[index]} · ${filtered ? 'Band-pass' : 'Original'}`,
        line: { width: 1.05, color: filtered ? '#c2b2ed' : '#f5f5f5', dash: filtered ? 'dash' : 'solid', simplify: false },
        hovertemplate: '%{x:.3f} s · %{customdata:.1f} µV<extra>%{fullData.name}</extra>',
      })
    })
    if (showRaw) traces(signal.samples_uv, false)
    if (processed) traces(processed, true)
    const view = viewSeconds ?? end - start
    const center = (start + end) / 2
    const rules: Partial<Shape>[] = offsets.map(offset => ({
      type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: offset, y1: offset,
      line: { color: '#404040', width: 1, dash: 'dot' }, layer: 'below',
    }))
    const markers: Partial<Shape>[] = signal.markers.map(marker => ({
      type: 'rect', xref: 'x', yref: 'paper',
      x0: Math.max(start, marker.start_s), x1: Math.min(end, marker.end_s), y0: 0, y1: 1,
      fillcolor: 'rgba(237,198,129,0.09)', line: { width: 0 }, layer: 'below',
    }))
    const laneEdges: Partial<Shape>[] = offsets.map(offset => ({
      type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: offset - limit, y1: offset - limit,
      line: { color: '#404040', width: 1 }, layer: 'below',
    }))
    const markerEdges: Partial<Shape>[] = signal.markers
      .flatMap(marker => [marker.start_s, marker.end_s])
      .filter(time => time > start && time < end)
      .map(time => ({
        type: 'line', xref: 'x', yref: 'paper', x0: time, x1: time, y0: 0, y1: 1,
        line: { color: '#b88f55', width: 1, dash: 'dot' }, layer: 'below',
      }))
    const tickStep = () => target.clientWidth < 440 ? 1 : 0.5
    let currentTickStep = tickStep()
    const layout: Partial<Layout> = {
      autosize: true, margin: { l: 60, r: 25, t: 16, b: 33 },
      paper_bgcolor: '#171717', plot_bgcolor: '#171717',
      font: { family: '"IBM Plex Mono", monospace', color: '#bdbdbd', size: 10 },
      hoverlabel: { bgcolor: '#262626', font: { color: '#f5f5f5' } },
      hovermode: 'closest', showlegend: false, dragmode: viewSeconds ? dragMode : false,
      xaxis: {
        range: [center - view / 2, center + view / 2], fixedrange: !viewSeconds, gridcolor: '#404040', zeroline: false,
        tick0: start, dtick: currentTickStep, ticksuffix: ' s',
      },
      yaxis: {
        range: [-limit, offsets[0] + limit], tickmode: 'array', tickvals: offsets,
        ticktext: visible.map(index => names[index]), ticks: 'outside', ticklen: 4, tickcolor: '#4b626f',
        fixedrange: true, showgrid: false, zeroline: false,
      },
      shapes: [...markers, ...laneEdges, ...rules, ...markerEdges],
    }
    const resize = new ResizeObserver(() => {
      if (active && target.isConnected && target.clientWidth > 0 && target.clientHeight > 0) {
        const step = tickStep()
        if (step !== currentTickStep) {
          currentTickStep = step
          const updates = { autosize: true, 'xaxis.dtick': step }
          void Plotly.relayout(target, updates).catch(() => undefined)
        }
        void Promise.resolve(Plotly.Plots.resize(target)).catch(() => undefined)
      }
    })
    void Plotly.newPlot(target, data, layout, { displayModeBar: false, displaylogo: false })
      .then(() => {
        if (active) resize.observe(target)
      })
      .catch(() => { if (active) setFailed(signal) })
    return () => {
      active = false
      resize.disconnect()
      Plotly.purge(target)
    }
  }, [signal, names, start, end, rate, limit, selected, showRaw, processed, viewSeconds, dragMode])

  return (
    <figure className="signal-figure">
      <div ref={graph} aria-hidden="true" className="signal-plot" hidden={failed === signal} />
      {failed === signal && <p className="signal-error" role="alert">The signal plot could not be drawn.</p>}
      <figcaption className="plot-caption">
        {showRaw && <span><i className="legend-line" /> Original EEG</span>}
        {processed && <span><i className="legend-line filtered-line" /> Band-pass 0.5–45 Hz · zero phase</span>}
        <span><i className="legend-marker" /> Synthetic annotation</span>
        <span className="plot-units">{fixedScale ? 'Fixed channel scale' : 'Window scale'} ±{limit} µV</span>
      </figcaption>
      <p className="sr-only">
        {names.length} artificial EEG channels sampled at {rate} Hz from {start} to {end} seconds. {fixedScale ? 'Fixed channel scale' : 'Window scale'} ±{limit} microvolts.
        {signal.markers.length
          ? signal.markers.map(marker => ` Synthetic annotation from ${marker.start_s} to ${marker.end_s} seconds.`)
          : ' No synthetic annotations in this window.'}
      </p>
    </figure>
  )
}
