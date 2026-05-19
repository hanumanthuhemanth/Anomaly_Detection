export const ENDPOINTS = {
  login: '/auth/login',
  alerts: '/dashboard/alerts',
  alertDetail: (id: string) => `/dashboard/alerts/${encodeURIComponent(id)}`,
  alertFeedback: (id: string) => `/dashboard/alerts/${encodeURIComponent(id)}/feedback`,
  stats: '/dashboard/stats',
  scoresLive: '/dashboard/scores/live',
  modelVersions: '/dashboard/model/versions',
  modelRollback: '/dashboard/model/rollback',
} as const;
