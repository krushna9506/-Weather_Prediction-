export type NavPage = 'dashboard' | 'map' | 'simulator' | 'analytics' | 'rubric';

export interface ActiveLocation {
  lat: number;
  lon: number;
  alt: number;
  city: string;
  country: string;
  source: string;
}

export interface DayForecast {
  date: string;
  day: string;
  temp_max: number;
  temp_min: number;
  category: string;
  desc: string;
}

export interface MLModelVote {
  model: string;
  prediction: string;
  confidence: number;
  latency_us: number;
}

export interface XAIFeature {
  feature: string;
  contribution_pct: number;
  importance_pct: number;
  z_score: number;
}

export interface MLSuite {
  ensemble: MLModelVote[];
  consensus: string;
  xai_features: XAIFeature[];
  drift: { max_z: number; status: string };
  regressors?: { temp_24h: number; temp_72h: number; slp_24h: number; linreg_temp_24h?: number };
  unsupervised?: {
    cluster_label: string;
    centroid_distance: number;
    anomaly_status: string;
    anomaly_score: number;
  };
}

export interface DashboardData {
  location: {
    city: string;
    country: string;
    lat: number;
    lon: number;
    alt: number;
    region: string;
    season: string;
  };
  current: {
    temp: number;
    feels_like: number;
    dewpoint: number;
    humidity: number;
    pressure: number;
    wind_speed: number;
    wind_gusts: number;
    wind_dir: number;
    uv: number;
    uv_max?: number;
    visibility: number;
    precip_prob: number;
    cloud: string;
    cloud_pct: number;
    wmo_desc: string;
    wmo_cat: string;
    sunrise: string;
    sunset: string;
    timestamp: string;
  };
  ai: {
    predicted: string;
    confidence: number;
    probabilities: Record<string, number>;
  };
  ml_suite?: MLSuite;
  diurnal: number[];
  wind_series: number[];
  daily: DayForecast[];
}

export interface GlobalStation {
  id: string;
  name: string;
  country: string;
  lat: number;
  lon: number;
  alt: number;
  region: string;
  loc: string;
  temp: number;
  feels_like: number;
  humidity: number;
  pressure: number;
  wind_speed: number;
  wind_gusts: number;
  precip_prob: number;
  visibility: number;
  wmo_desc: string;
  predicted: string;
  confidence: number;
  is_live: boolean;
}

export interface TimesFMPoint {
  time: string;
  timesfm: number;
  low: number;
  high: number;
  nwp: number;
  pressure: number;
}

export interface TimesFMResult {
  model_id: string;
  device: string;
  context_hours: number;
  mae_vs_nwp: number;
  series: TimesFMPoint[];
}

export interface FigureItem {
  url: string;
  filename: string;
  stage: string;
  co: string;
  title: string;
  insight: string;
}

export interface AnalyticsChartsData {
  class_balance: { label: string; count: number; pct: number }[];
  correlation: { cols: string[]; matrix: number[][] };
  psychrometric: { t: number; td: number; cls: string }[];
  pressure_box: { cls: string; min: number; q1: number; median: number; q3: number; max: number }[];
  region_dist: Record<string, string | number>[];
  feature_importance: { feature: string; pct: number }[];
  confusion_matrix: { classes: string[]; matrix: number[][]; test_size: number };
  kmeans_pca: {
    var_explained?: number[];
    points?: { x: number; y: number; cluster: number; label: string; outlier: boolean }[];
    centroids?: { x: number; y: number; cluster: number; label: string }[];
  };
  reg_benchmark?: { linreg_r2: number; linreg_mae: number; rf_r2: number; rf_mae: number };
}

export interface AnalyticsData {
  comparison: Record<string, string | number>[];
  leaderboard: Record<string, string | number>[];
  figures: string[];
  figure_items?: FigureItem[];
  charts?: AnalyticsChartsData;
}
