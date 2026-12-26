import { useEffect, useRef, useState } from 'react'
import { Activity, ArrowUpRight } from 'lucide-react'
import type { Overview } from './api'
import { useLocalResource } from './api'
import { useCompatibility } from './compatibility'
import contract from './studio-contract.json'
import { IntelligenceModule, ResearchPrivacy } from './Intelligence'
import { PanelState, SignalMonitor } from './SignalMonitor'
import { CompressionStudio } from './CompressionStudio'
import { currentSection, sections } from './sections'
import type { Section } from './sections'

function ModuleBody({ section, overview }: { section: Exclude<Section, 'overview'>; overview: Overview }) {
  switch (section) {
    case 'explorer': return <SignalMonitor overview={overview} explorer inspector />
    case 'compression': return <CompressionStudio overview={overview} />
    case 'models':
    case 'analytics':
    case 'reports': return <IntelligenceModule section={section} />
    case 'privacy': return <ResearchPrivacy />
  }
}

export function App() {
  const [section, setSection] = useState(() => currentSection(location.hash))
  const main = useRef<HTMLElement>(null)
  const focusPending = useRef(false)
  const { connection, retry: checkConnection } = useCompatibility()
  const { resource, retry } = useLocalResource<Overview>('/api/v1/overview')
  const mismatch = resource.status === 'ready' && resource.data.studio_version !== contract.studio_version
  const connected = connection.status === 'ready' && resource.status === 'ready' && !mismatch
  const problem = mismatch ? 'Frontend and overview release mismatch. Start both from the same NeuroTrace checkout.'
    : resource.status === 'error' ? 'The local API is unavailable. Start the Studio API and retry.'
      : connection.status === 'error' ? connection.message : undefined
  const overview = resource.status === 'ready' ? resource.data : undefined
  const current = sections.find(item => item.id === section)!
  useEffect(() => {
    function navigate() {
      focusPending.current = true
      setSection(currentSection(location.hash))
    }
    window.addEventListener('hashchange', navigate)
    return () => window.removeEventListener('hashchange', navigate)
  }, [])
  useEffect(() => {
    document.title = `${current.title} · NeuroTrace`
    document.querySelector('nav a[aria-current="page"]')?.scrollIntoView({ block: 'nearest', inline: 'nearest' })
    if (focusPending.current) {
      focusPending.current = false
      window.scrollTo(0, 0)
      main.current?.querySelector('h1')?.focus({ preventScroll: true })
    }
  }, [current.title])

  return (
    <div className="studio-shell">
      <a className="skip-link" href="#main-content" onClick={event => { event.preventDefault(); main.current?.focus() }}>Skip to content</a>
      <header className="instrument-header">
        <a className="brand" href="#overview" aria-label="NeuroTrace Research Overview">
          <Activity size={26} aria-hidden="true" /><strong>NeuroTrace</strong>
        </a>
        <nav className="module-rail" aria-label="Research Studio">
          {sections.map(item => <a key={item.id} href={`#${item.id}`} title={item.title}
            aria-label={item.title} aria-current={section === item.id ? 'page' : undefined}>
            {item.id === 'overview' ? 'Overview' : item.id === 'compression' ? 'Compression' : item.railLabel}
          </a>)}
        </nav>
        <div className="system-state"><span className="mode"><i aria-hidden="true" /> Synthetic · Local</span>
          <span className="connection" role="status">{connected ? 'API connected' : problem ? 'API unavailable' : 'Connecting'}</span>
        </div>
      </header>
      <main id="main-content" tabIndex={-1} ref={main}>
        <div className="workspace-heading">
          <div>
            {section === 'overview' && overview && <span className="workspace-label">Research Overview</span>}
            <h1 tabIndex={-1}>{section === 'overview' && overview ? <><span className="sr-only">Research Overview · </span>{overview.recording_id}</> : current.title}</h1>
            <p className="research-notice">Experimental research software. Not for clinical diagnosis.</p>
          </div>
          {overview && <p className="channel-count">
            {section === 'overview' || section === 'explorer' || section === 'compression'
              ? <>{overview.channel_names.length} channels / {overview.sample_rate_hz} Hz<br /> Engine v{overview.engine_version} · seed {overview.seed}</>
              : section === 'privacy' ? 'Local runtime' : <>Grouped synthetic research<br /> Engine v{overview.engine_version}</>}
          </p>}
        </div>
        {connected && overview ? section === 'overview' ? <SignalMonitor overview={overview} inspector /> :
          <ModuleBody key={section} section={section} overview={overview} /> :
          <PanelState message={problem ?? 'Connecting to the local research engine…'}
            error={Boolean(problem)} retry={problem ? () => { retry(); checkConnection() } : undefined} />}
        <footer className="status-bar"><a href="#privacy">Local workspace <ArrowUpRight size={12} aria-hidden="true" /></a><span>Graphite Studio v{contract.studio_version}</span></footer>
      </main>
    </div>
  )
}
