export const codecs = {
  uniform: 'Uniform',
  haar: 'Haar',
  zlib: 'Zlib',
  autoencoder: 'Autoencoder',
} as const

export type Codec = keyof typeof codecs

interface Trial {
  codec: Codec
  nominal_target: number | null
  parameter: number
  restored_uv: number[][]
  residual_uv: number[][]
  spectrum: number[][]
  metrics: {
    encoded_bytes: number
    float32_reference_bytes: number
    effective_ratio: number
    storage_reduction: number
    bits_per_sample: number
    decoder_artifact_bytes: number
    full_autoencoder_artifact_bytes: number
    ratio_with_decoder: number
    rmse_uv: number
    prd_percent: number | null
    encode_ms_per_window_p50: number
    decode_ms_per_window_p50: number
  }
}

export interface Comparison {
  source: 'precomputed' | 'interface_run'
  recording_id: string
  engine_version: string
  seed: number
  start_s: number
  end_s: number
  target: number
  sample_rate_hz: number
  channel_names: string[]
  original_uv: number[][]
  original_spectrum: number[][]
  frequency_hz: number[]
  trials: Trial[]
  autoencoder_sha256: string | null
}

export const codecStyles = {
  original: { color: '#f5f5f5', dash: 'solid' },
  uniform: { color: '#c2b2ed', dash: 'dash' },
  haar: { color: '#e5c989', dash: 'dot' },
  zlib: { color: '#bdbdbd', dash: 'dashdot' },
  autoencoder: { color: '#e0aebd', dash: 'longdash' },
} as const
export type Trace = keyof typeof codecStyles

export function peak(rows: number[][]) {
  return rows.reduce((max, row) => row.reduce((value, sample) => Math.max(value, Math.abs(sample)), max), 0)
}
