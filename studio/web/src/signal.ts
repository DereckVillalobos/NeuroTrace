import type { SignalWindow } from './api'

export function adjacentWindow(start: number, step: number, last: number) {
  return Math.min(last, Math.max(0, start + step))
}

export function sampleTime(start: number, index: number, sampleRate: number) {
  return start + index / sampleRate
}

export function timeLabel(seconds: number) {
  const minutes = Math.floor(seconds / 60).toString().padStart(2, '0')
  const remainder = (seconds % 60).toString().padStart(2, '0')
  return `${minutes}:${remainder}`
}

export function amplitudeLimit(window: SignalWindow) {
  const peak = window.samples_uv.reduce(
    (max, channel) => channel.reduce((current, sample) => Math.max(current, Math.abs(sample)), max),
    0,
  )
  return Math.max(50, Math.ceil(peak / 25) * 25)
}
