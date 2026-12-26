import { describe, expect, it } from 'vitest'
import type { SignalWindow } from './api'
import { amplitudeLimit, adjacentWindow, sampleTime, timeLabel } from './signal'
import { currentSection } from './sections'

describe('synthetic signal navigation', () => {
  it('clamps both recording boundaries', () => {
    expect(adjacentWindow(0, -4, 116)).toBe(0)
    expect(adjacentWindow(116, 4, 116)).toBe(116)
    expect(adjacentWindow(20, 4, 116)).toBe(24)
  })

  it('derives sample time from sample rate instead of including the right edge', () => {
    expect(sampleTime(20, 0, 128)).toBe(20)
    expect(sampleTime(20, 511, 128)).toBe(23.9921875)
    expect(timeLabel(120)).toBe('02:00')
  })

  it('shares an amplitude limit across channels and preserves negative peaks', () => {
    const signal: SignalWindow = {
      recording_id: 'synthetic', mode: 'synthetic', start_s: 20, end_s: 24, sample_rate_hz: 128,
      channel_names: ['sim-0', 'sim-1'], samples_uv: [[0, 60], [-78, 1]], markers: [],
    }
    expect(amplitudeLimit(signal)).toBe(100)
    expect(amplitudeLimit({ ...signal, samples_uv: [[3, 4]] })).toBe(50)
  })

  it('resolves known fragments and defaults to overview', () => {
    expect(currentSection('#privacy')).toBe('privacy')
    expect(currentSection('#unknown')).toBe('overview')
  })
})
