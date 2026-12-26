import { AudioLines, Binary, BrainCircuit, ChartNoAxesCombined, ClipboardList, Activity, ShieldCheck } from 'lucide-react'

export const sections = [
  { id: 'overview', title: 'Research Overview', railLabel: 'Signal', icon: Activity },
  { id: 'explorer', title: 'EEG Explorer', railLabel: 'Explorer', icon: AudioLines },
  { id: 'compression', title: 'Compression Studio', railLabel: 'Codecs', icon: Binary },
  { id: 'models', title: 'Model Intelligence', railLabel: 'Models', icon: BrainCircuit },
  { id: 'analytics', title: 'Experiment Analytics', railLabel: 'Analysis', icon: ChartNoAxesCombined },
  { id: 'reports', title: 'Research Reports', railLabel: 'Reports', icon: ClipboardList },
  { id: 'privacy', title: 'Settings & Privacy', railLabel: 'Privacy', icon: ShieldCheck },
] as const

export type Section = (typeof sections)[number]['id']

export function currentSection(hash: string): Section {
  return sections.find(section => `#${section.id}` === hash)?.id ?? 'overview'
}

export const audits = [
  { version: 'v0.6', area: 'Compression verification', note: 'Frozen engine release' },
  { version: 'v0.5', area: 'CNN verification', note: 'Train / dev protocol' },
  { version: 'v0.4', area: 'Baseline verification', note: 'Classical model protocol' },
] as const
