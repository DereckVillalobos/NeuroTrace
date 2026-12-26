import { lazy, Suspense, useState } from 'react'
import type { Data } from 'plotly.js'
import { Download } from 'lucide-react'
import { useLocalResource } from './api'
import { codecs, codecStyles } from './compression'
import { PanelState } from './SignalMonitor'
import { measure, modelNames } from './intelligence'
import type { Model, ResearchReport, ResearchResource, RuntimeStatus } from './intelligence'

const Plot = lazy(() => import('./IntelligencePlot'))
const plotFallback = <PanelState message="Preparing research plot…" />

function ModelIntelligence({ report }: { report: ResearchReport }) {
  const [model, setModel] = useState<Model>('cnn')
  const [curve, setCurve] = useState<'pr' | 'roc' | 'learning'>('pr')
  const result = report.models[model]
  const cohort = report.protocol.groups.development
  const type = curve === 'learning' && !result.learning_curve ? 'pr' : curve
  const title = type === 'pr' ? 'Precision–recall' : type === 'roc' ? 'ROC' : 'Fit loss'
  const data: Data[] = type === 'learning' ? [{
    x: result.learning_curve?.map(row => row.epoch), y: result.learning_curve?.map(row => row.fit_weighted_bce),
    type: 'scatter', mode: 'lines+markers', name: 'Fit weighted BCE', line: { color: '#f5f5f5' },
  }] : [{
    ...result[type], type: 'scatter', mode: 'lines', name: modelNames[model],
    line: { color: '#f5f5f5', width: 2, shape: type === 'pr' ? 'hv' : 'linear' },
  }, {
    x: [0, 1], y: type === 'pr' ? Array(2).fill(cohort.positives / cohort.windows) : [0, 1],
    type: 'scatter', mode: 'lines', name: type === 'pr' ? 'Prevalence' : 'Chance reference',
    line: { color: '#e5c989', dash: 'dot' },
  }]
  return <div className="research-module">
    <div className="research-toolbar">
      <div><h2>Classifier comparison</h2><p>Synthetic development · {cohort.groups} independent groups · {cohort.windows} windows</p></div>
      <div className="research-controls">
        <label>Classifier <select value={model} onChange={event => setModel(event.target.value as Model)}>{Object.entries(modelNames).map(([key, name]) =>
          <option key={key} value={key}>{name}</option>)}</select></label>
        <label>Curve <select value={type} onChange={event => setCurve(event.target.value as typeof curve)}>
          <option value="pr">Precision–recall</option><option value="roc">ROC</option>
          {result.learning_curve && <option value="learning">Fit loss</option>}
        </select></label>
      </div>
    </div>
    <div className="research-grid">
      <Suspense fallback={plotFallback}><Plot data={data}
        x={type === 'pr' ? 'Recall' : type === 'roc' ? 'False positive rate' : 'Epoch'}
        y={type === 'pr' ? 'Precision' : type === 'roc' ? 'True positive rate' : 'Weighted BCE'}
        label={`${title} · ${modelNames[model]}${type === 'learning' ? ' · fit groups only' : ' · held-out synthetic development'}`} /></Suspense>
      <aside className="research-side">
        <h2>Confusion matrix</h2>
        <p>Rows are true labels. Columns are predictions. Threshold {report.protocol.threshold}.</p>
        <table className="confusion"><thead><tr><th scope="col">True / predicted</th><th scope="col">−</th><th scope="col">+</th></tr></thead>
          <tbody>{result.confusion.map((row, i) => <tr key={i}><th scope="row">{i ? 'Event' : 'Background'}</th><td>{row[0]}</td><td>{row[1]}</td></tr>)}</tbody>
        </table>
        <dl className="specs">
          <div><dt>Average precision</dt><dd>{measure(result.metrics.window_average_precision)}</dd></div>
          <div><dt>ROC AUC</dt><dd>{measure(result.roc_auc)}</dd></div>
          <div><dt>Event F1</dt><dd>{measure(result.metrics.event_f1)}</dd></div>
          {result.architecture && <div><dt>Trainable parameters</dt><dd>{result.architecture.parameters.toLocaleString()}</dd></div>}
        </dl>
      </aside>
    </div>
    <h2 className="research-table-title">All six classifiers</h2>
    <div className="table-scroll" tabIndex={0} role="region" aria-label="Classifier metrics">
      <table><thead><tr><th scope="col">Classifier</th><th scope="col">AP</th><th scope="col">ROC AUC</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">Window F1</th><th scope="col">Event F1</th></tr></thead>
        <tbody>{(Object.keys(modelNames) as Model[]).map(key => {
          const m = report.models[key]
          return <tr key={key}><th scope="row">{modelNames[key]}</th><td>{measure(m.metrics.window_average_precision)}</td><td>{measure(m.roc_auc)}</td><td>{measure(m.metrics.window_precision)}</td><td>{measure(m.metrics.window_recall)}</td><td>{measure(m.metrics.window_f1)}</td><td>{measure(m.metrics.event_f1)}</td></tr>
        })}</tbody>
      </table>
    </div>
    <p className="research-note">Scores are uncalibrated. The SVM uses a sigmoid of its margin. High separation on this generator does not establish performance outside it.</p>
  </div>
}

function ExperimentAnalytics({ report }: { report: ResearchReport }) {
  const [split, setSplit] = useState<'design' | 'development'>('design')
  const [objective, setObjective] = useState<'distortion' | 'detection' | 'amortization'>('distortion')
  const [rate, setRate] = useState<'bits_per_sample' | 'bits_per_sample_with_decoder'>('bits_per_sample')
  const design = report.design_pareto[rate]
  const group = report.compression[split]
  const points = Object.entries(group.points)
  const baseline = group.baseline.window_average_precision
  const rateLabel = rate === 'bits_per_sample' ? 'Stream rate (bit/sample)' : 'Rate incl. decoder (bit/sample)'
  const frontier = split === 'design' && objective === 'distortion'
  const neural = group.points['autoencoder-8'].compression
  const y = (point: typeof points[number][1]) => objective === 'distortion' ? point.compression.rmse_uv : point.detection.window_average_precision
  let traces: Data[]
  if (objective === 'amortization') {
    const windows = [1, 2, 5, 10, 25, 50, 100, 250, 500, 1000]
    traces = [{
      x: windows, y: windows.map(n => neural.bits_per_sample + 8 * neural.decoder_artifact_bytes / (1024 * n)),
      type: 'scatter', mode: 'lines+markers', name: 'Autoencoder including decoder', line: { color: codecStyles.autoencoder.color },
    }, {
      x: [1, 1000], y: [32, 32], type: 'scatter', mode: 'lines', name: 'Float32 reference', line: { color: '#e5c989', dash: 'dot' },
    }]
  } else {
    traces = (Object.keys(codecs) as (keyof typeof codecs)[]).map(codec => {
      const items = points.filter(([, point]) => point.codec === codec)
      return {
        x: items.map(([, point]) => point.compression[rate]), y: items.map(([, point]) => y(point)),
        type: 'scatter', mode: 'markers', name: codecs[codec],
        text: items.map(([key]) => key), marker: { color: codecStyles[codec].color, size: 10, symbol: codec === 'zlib' ? 'square' : codec === 'autoencoder' ? 'diamond' : 'circle' },
      }
    })
    if (frontier) {
      const selected = points.filter(([key]) => design.includes(key)).sort((a, b) => a[1].compression[rate] - b[1].compression[rate])
      traces.unshift({
        x: selected.map(([, point]) => point.compression[rate]), y: selected.map(([, point]) => y(point)),
        type: 'scatter', mode: 'lines', name: 'Design Pareto envelope', line: { color: '#d0d0d0', dash: 'dot' },
      })
    }
    if (objective === 'detection' && baseline !== null) {
      traces.push({ x: [0, 32], y: [baseline, baseline], type: 'scatter', mode: 'lines', name: 'Original detector AP', line: { color: '#f5f5f5', dash: 'dot' } })
    }
  }
  return <div className="research-module">
    <div className="research-toolbar">
      <div><h2>Compression trade-offs</h2><p>Fixed CNN · paired original and reconstructed windows</p></div>
      <div className="research-controls">
        <label>Groups <select value={split} onChange={event => setSplit(event.target.value as typeof split)}><option value="design">Synthetic design</option><option value="development">Synthetic development</option></select></label>
        <label>Analysis <select value={objective} onChange={event => setObjective(event.target.value as typeof objective)}>
          <option value="distortion">Rate–distortion</option><option value="detection">Rate–detection</option><option value="amortization">Decoder amortization</option>
        </select></label>
        {objective !== 'amortization' && <label>Rate <select value={rate} onChange={event => setRate(event.target.value as typeof rate)}>
          <option value="bits_per_sample">Stream only</option><option value="bits_per_sample_with_decoder">Include decoder</option>
        </select></label>}
      </div>
    </div>
    <div className="research-grid">
      <Suspense fallback={plotFallback}><Plot data={traces} logX={objective === 'amortization'} x={objective === 'amortization' ? 'Windows stored' : rateLabel}
        y={objective === 'amortization' ? 'Rate incl. decoder (bit/sample)' : objective === 'distortion' ? 'RMSE (µV)' : 'Window average precision'}
        label={frontier ? 'Dotted line · non-dominated design points in rate and RMSE' :
          objective === 'detection' ? 'Dotted line · detector on original windows' : objective === 'amortization' ? 'Projection from measured stream and decoder bytes' : 'Development observations · independent of Pareto selection'} /></Suspense>
      <aside className="research-side">
        <h2>Original reference</h2>
        <p>On this split before compression.</p>
        <dl className="specs">
          <div><dt>Window AP</dt><dd>{measure(baseline)}</dd></div>
          <div><dt>Event F1</dt><dd>{measure(group.baseline.event_f1)}</dd></div>
          <div><dt>Autoencoder decoder</dt><dd>{neural.decoder_artifact_bytes.toLocaleString()} B</dd></div>
          <div><dt>Break-even windows</dt><dd>{neural.estimated_decoder_break_even_windows ?? 'Not estimable'}</dd></div>
        </dl>
        <div className="research-legend">{Object.entries(codecs).map(([codec, name]) =>
          <span key={codec}><i style={{ background: codecStyles[codec as keyof typeof codecs].color }} aria-hidden="true" />{name}</span>)}</div>
      </aside>
    </div>
    <h2 className="research-table-title">Paired measurements</h2>
    <div className="table-scroll" tabIndex={0} role="region" aria-label="Paired compression results">
      <table><thead><tr><th scope="col">Codec</th><th scope="col">Nominal</th><th scope="col">Rate</th><th scope="col">RMSE (µV)</th><th scope="col">Window AP</th><th scope="col">Δ AP</th><th scope="col">Event F1</th></tr></thead>
        <tbody>{points.map(([key, point]) => <tr key={key}><th scope="row">{codecs[point.codec]}{frontier && design.includes(key) ? ' · Pareto' : ''}</th>
          <td>{point.target ? `${point.target}×` : 'Lossless'}</td><td>{measure(point.compression[rate], 2)}</td>
          <td>{point.compression.rmse_uv > 0 && point.compression.rmse_uv < 0.01 ? point.compression.rmse_uv.toExponential(2) : measure(point.compression.rmse_uv, 2)}</td><td>{measure(point.detection.window_average_precision)}</td>
          <td>{measure(baseline === null || point.detection.window_average_precision === null ? null : point.detection.window_average_precision - baseline)}</td>
          <td>{measure(point.detection.event_f1)}</td></tr>)}</tbody>
      </table>
    </div>
  </div>
}

function ResearchReports({ content }: { content: ResearchResource }) {
  const { report, sha256 } = content
  const check = report.autoencoder_audit
  return <div className="research-module">
    <div className="research-toolbar">
      <div><h2>Grouped synthetic protocol</h2><p>{report.experiment} · engine v{report.engine_version} · verified precomputed report</p></div>
      <a className="run-button report-download" href="/api/v1/research/export" download><Download size={15} aria-hidden="true" /> Download synthetic JSON</a>
    </div>
    <div className="module-split report-split">
      <section className="ledger-section"><h2>Group assignments</h2>
        <div className="table-scroll" tabIndex={0} role="region" aria-label="Reproduction group configuration">
          <table><thead><tr><th scope="col">Role</th><th scope="col">Seed</th><th scope="col">Groups</th><th scope="col">Windows</th></tr></thead>
            <tbody>{Object.entries(report.protocol.groups).map(([role, item]) =>
              <tr key={role}><th scope="row">{role}</th><td>{item.seed}</td><td>{item.groups}</td><td>{item.windows}</td></tr>)}</tbody>
          </table>
        </div>
        <p>Model seed {report.protocol.model_seed}. Fixed threshold {report.protocol.threshold}. CNN fit {report.protocol.cnn_epochs} epochs. Independent generator seeds separate fit, design and synthetic development.</p>
      </section>
      <section className="ledger-section"><h2>Reproduce locally</h2>
        <dl className="specs">{Object.entries(report.environment).map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl>
        <code className="research-command">.venv-studio/bin/python -m studio.api.generate_intelligence</code>
      </section>
    </div>
    <section className="research-audit">
      <div className="research-toolbar"><div>
        <h2>Autoencoder reconstruction audit</h2>
        <p>Synthetic design groups · same weights and fixed normalization in both conditions</p>
      </div></div>
      <div className="table-scroll" tabIndex={0} role="region" aria-label="Autoencoder diagnostic measurements">
        <table><thead><tr><th scope="col">Input</th><th scope="col">RMSE (µV)</th><th scope="col">Zero-output RMSE (µV)</th><th scope="col">PRD</th><th scope="col">Reconstruction RMS (µV)</th><th scope="col">Latent saturation</th></tr></thead>
          <tbody>{Object.entries(check.conditions).map(([key, condition]) => <tr key={key}>
            <th scope="row">{key === 'raw' ? 'Raw' : 'Band-pass'}</th><td>{measure(condition.rmse_uv, 2)}</td><td>{measure(condition.zero_reference_rmse_uv, 2)}</td>
            <td>{measure(condition.prd_percent, 2)}%</td><td>{measure(condition.reconstruction_rms_uv, 2)}</td><td>{measure(condition.saturated_latent_percent, 2)}%</td>
          </tr>)}</tbody>
        </table>
      </div>
      <p className="research-note">Training RMS verification {check.normalization_matches ? 'passed' : 'failed'}. Decoder-only reconstruction {check.decoder_exact_match ? 'is sample-identical' : 'differs'} from the full artifact. This {check.training_epochs}-epoch artifact was fitted on {check.training_windows} raw windows.</p>
      <p className="research-note">Both conditions exceed the zero-output RMSE. Filtering lowers absolute error alongside signal energy. It does not improve relative distortion. Low output RMS indicates weak reconstruction on this fixture.</p>
    </section>
    <p className="research-note digest">Authorized report SHA-256 · {sha256}</p>
  </div>
}

export function IntelligenceModule({ section }: { section: 'models' | 'analytics' | 'reports' }) {
  const { resource, retry } = useLocalResource<ResearchResource>('/api/v1/research/report')
  if (resource.status !== 'ready') return <PanelState message={resource.status === 'error' ? 'The verified synthetic report is unavailable.' : 'Loading verified synthetic research…'}
    error={resource.status === 'error'} retry={resource.status === 'error' ? retry : undefined} />

  if (section === 'models') return <ModelIntelligence report={resource.data.report} />
  if (section === 'analytics') return <ExperimentAnalytics report={resource.data.report} />
  return <ResearchReports content={resource.data} />
}

export function ResearchPrivacy() {
  const { resource, retry } = useLocalResource<RuntimeStatus>('/api/v1/research/status')
  if (resource.status !== 'ready') return <PanelState message={resource.status === 'error' ? 'Runtime status is unavailable.' : 'Checking local runtime…'}
    error={resource.status === 'error'} retry={resource.status === 'error' ? retry : undefined} />
  const status = resource.data
  return <div className="module-split report-split">
    <section className="ledger-section"><h2>Current session policy</h2>
      <dl className="specs">
        <div><dt>Data mode</dt><dd>{status.mode}</dd></div>
        <div><dt>API binding</dt><dd>{status.api_binding}</dd></div>
        <div><dt>Telemetry</dt><dd>{status.telemetry ? 'On' : 'Off'}</dd></div>
        <div><dt>Private mode</dt><dd>{status.private_mode ? 'Enabled' : 'Unavailable'}</dd></div>
        <div><dt>Evaluation partition</dt><dd>{status.reserved_evaluation ? 'Reserved' : 'Available'}</dd></div>
        <div><dt>Synthetic report export</dt><dd>{status.verified_report_available ? 'Verified' : 'Unavailable'}</dd></div>
        <div><dt>Synthetic autoencoder</dt><dd>{status.autoencoder_available ? 'Verified and available' : 'Unavailable'}</dd></div>
      </dl>
      {status.autoencoder_sha256 && <p className="research-note digest">Model SHA-256 · {status.autoencoder_sha256}</p>}
    </section>
    <section className="ledger-section"><h2>Local dependencies</h2>
      <dl className="specs"><div><dt>Python</dt><dd>{status.python}</dd></div>
        {Object.entries(status.dependencies).map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value ?? 'Not installed'}</dd></div>)}
      </dl>
      <p>Installed versions describe this FastAPI process. Autoencoder availability also requires a verified artifact.</p>
    </section>
  </div>
}
