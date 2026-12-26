import { useEffect, useRef, useState } from 'react'
import Plotly from 'plotly.js-basic-dist-min'
import type { Data, Layout } from 'plotly.js'

export default function IntelligencePlot({ data, x, y, label, logX = false }: {
  data: Data[]; x: string; y: string; label: string; logX?: boolean
}) {
  const chart = useRef<HTMLDivElement>(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    const target = chart.current
    if (!target) return
    let active = true
    const axis = { gridcolor: '#404040', zerolinecolor: '#666666', automargin: true }
    const layout: Partial<Layout> = {
      autosize: true, paper_bgcolor: '#171717', plot_bgcolor: '#171717',
      margin: { l: 59, r: 20, t: 14, b: 52 }, hovermode: 'closest',
      font: { color: '#d0d0d0', family: 'IBM Plex Mono, monospace', size: 11 },
      xaxis: { ...axis, type: logX ? 'log' : 'linear', title: { text: x } }, yaxis: { ...axis, title: { text: y } },
      showlegend: false,
    }
    const observer = new ResizeObserver(() => {
      if (active && target.isConnected) void Promise.resolve(Plotly.Plots.resize(target)).catch(() => undefined)
    })
    void Plotly.newPlot(target, data, layout, { displayModeBar: false, displaylogo: false })
      .then(() => { if (active) { setFailed(false); observer.observe(target) } })
      .catch(() => { if (active) setFailed(true) })
    return () => { active = false; observer.disconnect(); Plotly.purge(target) }
  }, [data, x, y, logX])

  return <figure className="research-figure">
    <div ref={chart} className="intelligence-plot" aria-hidden="true" />
    {failed && <p role="alert">The research plot could not be drawn.</p>}
    <figcaption className="plot-caption">{label}</figcaption>
  </figure>
}
