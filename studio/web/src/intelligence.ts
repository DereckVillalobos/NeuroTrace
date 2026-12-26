export const modelNames = {
  dummy: 'Dummy classifier · prior', logistic_regression: 'Logistic regression', random_forest: 'Random forest',
  svm: 'RBF SVM', gradient_boosting: 'Gradient boosting', cnn: 'Compact CNN',
} as const
export type Model = keyof typeof modelNames
export interface Detection {
  window_precision: number
  window_recall: number
  window_f1: number
  window_average_precision: number | null
  event_f1: number | null
  false_alarms_per_hour: number | null
}
interface Curve { x: number[]; y: number[] }
interface ModelResult {
  metrics: Detection
  roc_auc: number
  confusion: [[number, number], [number, number]]
  pr: Curve
  roc: Curve
  learning_curve?: { epoch: number; fit_weighted_bce: number }[]
  architecture?: { parameters: number; weights_bytes: number }
}
export interface CodecPoint {
  codec: 'zlib' | 'uniform' | 'haar' | 'autoencoder'
  target: number | null
  parameter: number
  compression: {
    windows: number; encoded_bytes: number; bits_per_sample: number; bits_per_sample_with_decoder: number;
    decoder_artifact_bytes: number; estimated_decoder_break_even_windows: number | null; rmse_uv: number;
  }
  detection: Detection
}
interface Diagnostic {
  rmse_uv: number; prd_percent: number; zero_reference_rmse_uv: number; reconstruction_rms_uv: number;
  saturated_latent_percent: number;
}
export interface ResearchReport {
  experiment: string
  mode: 'synthetic'
  engine_version: string
  environment: Record<string, string>
  protocol: {
    groups: Record<'fit' | 'design' | 'development', { seed: number; groups: number; windows: number; positives: number }>
    model_seed: number; classifier_option: number; threshold: number; cnn_epochs: number;
    cnn_learning_rate: number; cnn_batch_size: number; rate_hz: number; channel_names: string[]; window_s: number;
  }
  models: Record<Model, ModelResult>
  compression: Record<'design' | 'development', { baseline: Detection; points: Record<string, CodecPoint> }>
  design_pareto: Record<'bits_per_sample' | 'bits_per_sample_with_decoder', string[]>
  autoencoder_audit: {
    artifact_sha256: string; decoder_exact_match: boolean; normalization_matches: boolean;
    training_seed: number; training_windows: number; training_epochs: number;
    artifact_rms_uv: number[]; recomputed_training_rms_uv: number[];
    conditions: Record<'raw' | 'bandpass', Diagnostic>;
  }
}
export interface ResearchResource { report: ResearchReport; sha256: string }
export interface RuntimeStatus {
  python: string; dependencies: Record<string, string | null>; autoencoder_available: boolean;
  autoencoder_sha256: string | null; verified_report_available: boolean;
  mode: 'synthetic'; api_binding: 'loopback'; telemetry: boolean; private_mode: boolean; reserved_evaluation: boolean;
}
export const measure = (value: number | null, digits = 3) => value === null ? 'Not estimable' : value.toFixed(digits)
