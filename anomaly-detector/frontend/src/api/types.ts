export type AlertType = 'log' | 'funnel' | 'correlated';
export type AlertSeverity = 'HIGH' | 'MEDIUM' | 'LOW';
export type AlertLabel = 'real' | 'false' | 'ignore';
export type AutoLabel = 'real' | 'false';

export interface Alert {
  id: string;
  timestamp: string;
  type: AlertType;
  service: string;
  score: number;
  severity: AlertSeverity;
  description: string;
  affected_users: number | null;
  sample_logs: string[];
  funnel_breakdown: Record<string, number> | null;
  label: AlertLabel | null;
  auto_label: AutoLabel | null;
  created_at: string;
  model_version: string | null;
  request_ids: string[];
  correlated_into: string | null;
}

export interface LoginResponse {
  token: string;
  expires_in: number;
}

export interface AlertListResponse {
  items: Alert[];
  total: number;
  page: number;
  limit: number;
}

export interface AlertFiltersInput {
  page?: number;
  limit?: number;
  service?: string;
  severity?: AlertSeverity;
  type?: AlertType;
  status?: AlertLabel;
  date_from?: string;
  date_to?: string;
}

export interface FeedbackRequest {
  label: AlertLabel;
}

export interface StatsResponse {
  today_total: number;
  today_real: number;
  today_false: number;
  false_alarm_rate: number;
  model_version: string;
  last_retrain_ts: string | null;
}

export interface ModelVersionInfo {
  name: string;
  path: string;
  size_bytes: number;
  mtime: string;
  is_current: boolean;
}

export interface RollbackRequest {
  version: string;
  confirm: boolean;
}

export interface RollbackResponse {
  version: string;
}

export interface ScoresLiveEvent {
  ts: string;
  log_score: number | null;
  funnel_score: number | null;
  log_threshold: number;
  funnel_threshold: number;
}

export class ApiError extends Error {
  override readonly name = 'ApiError';
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}
