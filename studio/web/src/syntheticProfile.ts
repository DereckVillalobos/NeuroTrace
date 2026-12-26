import type { Marker, Overview } from './api'

// Derived from v0.6 synthetic_recordings(seed=42, subjects=1).
// The browser test verifies this index and scale against every API window.
const profile = {
  recordingId: 'sim-00',
  seed: 42,
  engineVersion: '0.6.0',
  duration: 120,
  sampleRate: 128,
  channelCount: 6,
  amplitudeUv: 150,
  markers: [
    { start_s: 22, end_s: 32, kind: 'synthetic_annotation' },
    { start_s: 75, end_s: 84, kind: 'synthetic_annotation' },
  ] satisfies Marker[],
}

export function syntheticProfile(overview: Overview) {
  if (overview.mode === 'synthetic' && overview.recording_id === profile.recordingId
    && overview.seed === profile.seed && overview.engine_version === profile.engineVersion
    && overview.duration_s === profile.duration && overview.sample_rate_hz === profile.sampleRate
    && overview.channel_names.length === profile.channelCount) {
    return profile
  }
}
