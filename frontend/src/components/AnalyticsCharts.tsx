import React, { useState } from 'react';
import type { AnalyticsChartsData, DashboardData, GlobalStation } from '../types';

const CLS_COLORS: Record<string, string> = {
  Cloudy: '#64748B',
  Rainy: '#0EA5E9',
  Snowy: '#8B5CF6',
  Sunny: '#F59E0B',
};

const CLUSTER_COLORS = ['#8B5CF6', '#F59E0B', '#0EA5E9', '#10B981'];

interface Props {
  charts: AnalyticsChartsData;
  comparison: Record<string, string | number>[];
  dash: DashboardData | null;
  stations: GlobalStation[];
}

function ChartCard({
  title,
  stage,
  co,
  insight,
  badge,
  children,
}: {
  title: string;
  stage: string;
  co: string;
  insight: string;
  badge?: string;
  children: React.ReactNode;
}) {
  return (
    <div className="bg-[var(--bg-card)] border border-[var(--border-card)] rounded-2xl shadow-[var(--shadow-card)] p-4 flex flex-col gap-3">
      <div className="flex items-start justify-between gap-2">
        <div>
          <h4 className="text-xs font-bold text-[var(--text-primary)]">{title}</h4>
          {badge && <span className="text-[10px] font-semibold text-sky-400">{badge}</span>}
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          <span className="text-[10px] font-bold px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-500 border border-amber-500/30">{stage}</span>
          <span className="text-[10px] font-bold px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-500 border border-emerald-500/30">{co}</span>
        </div>
      </div>
      <div className="w-full">{children}</div>
      <p className="text-[11px] text-[var(--text-secondary)] leading-relaxed">{insight}</p>
    </div>
  );
}

export const AnalyticsCharts: React.FC<Props> = ({ charts, comparison, dash, stations }) => {
  const [hoverTip, setHoverTip] = useState<string | null>(null);

  // 1. Live Global Network Distribution (Real-time 28 stations)
  const liveCounts = ['Cloudy', 'Rainy', 'Snowy', 'Sunny'].map((cls) => {
    const list = stations.filter((s) => s.predicted === cls);
    const avgT = list.length ? list.reduce((a, b) => a + b.temp, 0) / list.length : 0;
    return { cls, count: list.length, avgT: avgT.toFixed(1) };
  });
  const maxLive = Math.max(1, ...liveCounts.map((c) => c.count));

  // 2. Psychrometric bounds
  const psyPts = charts.psychrometric || [];
  const tMin = -25, tMax = 45, tdMin = -30, tdMax = 35;
  const mapX = (t: number) => 42 + ((Math.max(tMin, Math.min(tMax, t)) - tMin) / (tMax - tMin)) * 318;
  const mapY = (td: number) => 185 - ((Math.max(tdMin, Math.min(tdMax, td)) - tdMin) / (tdMax - tdMin)) * 165;

  // 3. Pressure Boxplot bounds
  const pMin = 720, pMax = 1050;
  const mapPY = (p: number) => 175 - ((Math.max(pMin, Math.min(pMax, p)) - pMin) / (pMax - pMin)) * 150;

  // 4. Confusion matrix max
  const cm = charts.confusion_matrix;
  const cmFlat = cm?.matrix ? cm.matrix.flat() : [1];
  const cmMax = Math.max(1, ...cmFlat);

  // 5. K-Means PCA bounds
  const pcaPts = charts.kmeans_pca?.points || [];
  const pcaCents = charts.kmeans_pca?.centroids || [];
  const xs = pcaPts.map((p) => p.x);
  const ys = pcaPts.map((p) => p.y);
  const pxMin = xs.length ? Math.min(...xs) - 0.5 : -5, pxMax = xs.length ? Math.max(...xs) + 0.5 : 6;
  const pyMin = ys.length ? Math.min(...ys) - 0.5 : -5, pyMax = ys.length ? Math.max(...ys) + 0.5 : 5;
  const mapPX = (x: number) => 36 + ((x - pxMin) / (pxMax - pxMin || 1)) * 324;
  const mapPY2 = (y: number) => 185 - ((y - pyMin) / (pyMax - pyMin || 1)) * 165;

  return (
    <div className="space-y-4">
      {hoverTip && (
        <div className="fixed bottom-4 right-4 z-50 px-3 py-2 rounded-xl bg-[var(--bg-card)] border border-amber-500/40 shadow-lg text-xs font-semibold text-[var(--text-primary)]">
          {hoverTip}
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* 1. LIVE REAL-TIME GLOBAL NETWORK ML CLASSIFICATION */}
        <ChartCard
          title="Live Global Network: Real-Time ML Predictions & Mean Temp"
          stage="Live Telemetry + ML"
          co="Real-Time"
          badge={`${stations.length} Live Open-Meteo Stations • Updated Now`}
          insight="Real-time ML classification across 28 global observatories. Hover bars to inspect live station counts and mean ambient temperature per weather class."
        >
          <svg viewBox="0 0 380 210" className="w-full h-52">
            {liveCounts.map((item, idx) => {
              const bw = 54;
              const x = 44 + idx * 82;
              const h = (item.count / maxLive) * 135;
              const y = 165 - h;
              return (
                <g
                  key={item.cls}
                  className="cursor-pointer"
                  onMouseEnter={() => setHoverTip(`Live ${item.cls}: ${item.count} stations (Avg ${item.avgT}°C)`)}
                  onMouseLeave={() => setHoverTip(null)}
                >
                  <rect x={x} y={y} width={bw} height={Math.max(4, h)} rx={6} fill={CLS_COLORS[item.cls]} opacity={0.9} />
                  <text x={x + bw / 2} y={y - 6} textAnchor="middle" fill="var(--text-primary)" fontSize="11" fontWeight="700">
                    {item.count}
                  </text>
                  <text x={x + bw / 2} y={182} textAnchor="middle" fill="var(--text-secondary)" fontSize="10" fontWeight="600">
                    {item.cls}
                  </text>
                  <text x={x + bw / 2} y={196} textAnchor="middle" fill="var(--text-muted)" fontSize="9">
                    {item.count > 0 ? `${item.avgT}°C` : '—'}
                  </text>
                </g>
              );
            })}
          </svg>
        </ChartCard>

        {/* 2. TARGET CLASS BALANCE (60,000 RECORDS) */}
        <ChartCard
          title="1. Ground-Truth Target Class Balance (60,000 Records)"
          stage="Stage A & C"
          co="CO1 L3"
          insight="Exact 15,000 observations per class (25.0% each) ensures zero representation bias across Cloudy, Rainy, Snowy, and Sunny."
        >
          <svg viewBox="0 0 380 210" className="w-full h-52">
            {(charts.class_balance || []).map((item, idx) => {
              const bw = 56;
              const x = 44 + idx * 82;
              const h = 135;
              const y = 30;
              return (
                <g
                  key={item.label}
                  className="cursor-pointer"
                  onMouseEnter={() => setHoverTip(`${item.label}: ${item.count.toLocaleString()} records (${item.pct}%)`)}
                  onMouseLeave={() => setHoverTip(null)}
                >
                  <rect x={x} y={y} width={bw} height={h} rx={6} fill={CLS_COLORS[item.label] || '#64748B'} opacity={0.9} />
                  <text x={x + bw / 2} y={y + h / 2 - 4} textAnchor="middle" fill="#FFFFFF" fontSize="11" fontWeight="700">
                    {(item.count / 1000).toFixed(0)}k
                  </text>
                  <text x={x + bw / 2} y={y + h / 2 + 11} textAnchor="middle" fill="#FFFFFF" fontSize="9.5" opacity={0.9}>
                    {item.pct}%
                  </text>
                  <text x={x + bw / 2} y={184} textAnchor="middle" fill="var(--text-secondary)" fontSize="10" fontWeight="600">
                    {item.label}
                  </text>
                </g>
              );
            })}
          </svg>
        </ChartCard>

        {/* 3. INTERACTIVE PEARSON CORRELATION HEATMAP */}
        <ChartCard
          title="2. Pearson Correlation Matrix (Core Features)"
          stage="Stage B & C"
          co="CO1 L3"
          insight="Temperature–Dewpoint (r = +0.93), Humidity–Visibility (r = -0.82), and Altitude–Pressure (r = -1.00) validate physical sensor relationships."
        >
          {charts.correlation && (
            <svg viewBox="0 0 380 250" className="w-full h-60">
              {charts.correlation.matrix.map((row, i) =>
                row.map((val, j) => {
                  if (j > i) return null;
                  const cell = 21;
                  const x = 68 + j * cell;
                  const y = 10 + i * cell;
                  const r = val > 0 ? `rgba(239, 68, 68, ${Math.min(0.9, Math.abs(val))})` : `rgba(14, 165, 233, ${Math.min(0.9, Math.abs(val))})`;
                  return (
                    <g
                      key={`${i}-${j}`}
                      className="cursor-pointer"
                      onMouseEnter={() => setHoverTip(`${charts.correlation.cols[i]} vs ${charts.correlation.cols[j]}: r = ${val.toFixed(2)}`)}
                      onMouseLeave={() => setHoverTip(null)}
                    >
                      <rect x={x} y={y} width={cell - 1.5} height={cell - 1.5} rx={3} fill={i === j ? 'var(--bg-sub)' : r} />
                      <text x={x + cell / 2 - 1} y={y + cell / 2 + 3} textAnchor="middle" fill={Math.abs(val) > 0.45 && i !== j ? '#FFFFFF' : 'var(--text-primary)'} fontSize="7.2" fontWeight="600">
                        {val.toFixed(1)}
                      </text>
                    </g>
                  );
                })
              )}
              {charts.correlation.cols.map((c, idx) => (
                <React.Fragment key={c}>
                  <text x={63} y={23 + idx * 21} textAnchor="end" fill="var(--text-secondary)" fontSize="8.5" fontWeight="600">{c}</text>
                  <text x={78 + idx * 21} y={214} textAnchor="end" fill="var(--text-secondary)" fontSize="8.5" fontWeight="600" transform={`rotate(-38 ${78 + idx * 21} 214)`}>{c}</text>
                </React.Fragment>
              ))}
            </svg>
          )}
        </ChartCard>

        {/* 4. PSYCHROMETRIC PHASE SPACE WITH LIVE CITY OVERLAY */}
        <ChartCard
          title="3. Psychrometric Phase Space (Temp vs. Dewpoint)"
          stage="Stage C"
          co="CO1 L3"
          badge={dash ? `Live Marker: ${dash.location.city} (${dash.current.temp}°C, Td ${dash.current.dewpoint}°C)` : undefined}
          insight="Rainy days cluster along the T = Td saturation line, Snowy days stay below 0°C, and your live selected city is plotted as a pulsing star."
        >
          <svg viewBox="0 0 380 215" className="w-full h-56">
            <line x1={42} y1={185} x2={360} y2={185} stroke="var(--border-card)" />
            <line x1={42} y1={20} x2={42} y2={185} stroke="var(--border-card)" />
            {/* Freezing 0°C */}
            <line x1={mapX(0)} y1={20} x2={mapX(0)} y2={185} stroke="#6366F1" strokeDasharray="3 3" opacity={0.6} />
            {/* Saturation T = Td */}
            <line x1={mapX(-25)} y1={mapY(-25)} x2={mapX(35)} y2={mapY(35)} stroke="var(--text-muted)" strokeDasharray="4 3" opacity={0.7} />
            {psyPts.map((pt, idx) => (
              <circle
                key={idx}
                cx={mapX(pt.t)}
                cy={mapY(pt.td)}
                r={2.4}
                fill={CLS_COLORS[pt.cls] || '#64748B'}
                opacity={0.55}
                onMouseEnter={() => setHoverTip(`${pt.cls}: Temp ${pt.t}°C, Dewpoint ${pt.td}°C`)}
                onMouseLeave={() => setHoverTip(null)}
              />
            ))}
            {dash && (
              <g
                onMouseEnter={() => setHoverTip(`LIVE ${dash.location.city}: Temp ${dash.current.temp}°C, Dewpoint ${dash.current.dewpoint}°C (${dash.ai.predicted})`)}
                onMouseLeave={() => setHoverTip(null)}
              >
                <circle cx={mapX(dash.current.temp)} cy={mapY(dash.current.dewpoint)} r={7} fill="#F59E0B" opacity={0.25} />
                <circle cx={mapX(dash.current.temp)} cy={mapY(dash.current.dewpoint)} r={4} fill="#F59E0B" stroke="#FFFFFF" strokeWidth={1.5} />
              </g>
            )}
            <text x={200} y={205} textAnchor="middle" fill="var(--text-secondary)" fontSize="9.5">Ambient Temperature (°C)</text>
            <text x={14} y={102} textAnchor="middle" fill="var(--text-secondary)" fontSize="9.5" transform="rotate(-90 14 102)">Dewpoint (°C)</text>
          </svg>
        </ChartCard>

        {/* 5. ATMOSPHERIC PRESSURE BOXPLOT WITH LIVE CITY LINE */}
        <ChartCard
          title="4. Atmospheric Pressure Distribution by Class"
          stage="Stage C"
          co="CO1 L3"
          badge={dash ? `Live ${dash.location.city}: ${dash.current.pressure} hPa` : undefined}
          insight="Interactive IQR quartiles across 60,000 observations with your live city's sea-level pressure overlaid in amber."
        >
          <svg viewBox="0 0 380 210" className="w-full h-52">
            <line x1={44} y1={175} x2={360} y2={175} stroke="var(--border-card)" />
            <line x1={44} y1={25} x2={44} y2={175} stroke="var(--border-card)" />
            {[750, 850, 950, 1013].map((p) => (
              <g key={p}>
                <line x1={44} y1={mapPY(p)} x2={360} y2={mapPY(p)} stroke="var(--border-card)" strokeDasharray="2 3" opacity={0.5} />
                <text x={39} y={mapPY(p) + 3} textAnchor="end" fill="var(--text-muted)" fontSize="8.5">{p}</text>
              </g>
            ))}
            {(charts.pressure_box || []).map((b, idx) => {
              const cx = 86 + idx * 78;
              const yMin = mapPY(b.min), yMax = mapPY(b.max), yQ1 = mapPY(b.q1), yQ3 = mapPY(b.q3), yMed = mapPY(b.median);
              return (
                <g
                  key={b.cls}
                  className="cursor-pointer"
                  onMouseEnter={() => setHoverTip(`${b.cls}: Median ${b.median} hPa (IQR ${b.q1}–${b.q3} hPa)`)}
                  onMouseLeave={() => setHoverTip(null)}
                >
                  <line x1={cx} y1={yMax} x2={cx} y2={yMin} stroke={CLS_COLORS[b.cls]} strokeWidth={1.6} />
                  <rect x={cx - 18} y={yQ3} width={36} height={Math.max(3, yQ1 - yQ3)} rx={4} fill={CLS_COLORS[b.cls]} opacity={0.75} />
                  <line x1={cx - 18} y1={yMed} x2={cx + 18} y2={yMed} stroke="#FFFFFF" strokeWidth={2} />
                  <text x={cx} y={193} textAnchor="middle" fill="var(--text-secondary)" fontSize="10" fontWeight="600">{b.cls}</text>
                </g>
              );
            })}
            {dash && (
              <line x1={44} y1={mapPY(dash.current.pressure)} x2={360} y2={mapPY(dash.current.pressure)} stroke="#F59E0B" strokeWidth={1.6} strokeDasharray="4 3" />
            )}
          </svg>
        </ChartCard>

        {/* 6. RANDOM FOREST FEATURE IMPORTANCE (XAI) */}
        <ChartCard
          title="5. Top Driving Features (Random Forest Gini)"
          stage="Stage E & F"
          co="CO2 L3–L4"
          insight="Temperature, Precipitation, Humidity, and Dewpoint account for >70% of classification split gain across all 60,000 global records."
        >
          <svg viewBox="0 0 380 215" className="w-full h-52">
            {(charts.feature_importance || []).map((f, idx) => {
              const y = 14 + idx * 24;
              const w = (f.pct / 26) * 200;
              return (
                <g
                  key={f.feature}
                  className="cursor-pointer"
                  onMouseEnter={() => setHoverTip(`${f.feature}: ${f.pct}% Gini Importance`)}
                  onMouseLeave={() => setHoverTip(null)}
                >
                  <text x={118} y={y + 12} textAnchor="end" fill="var(--text-secondary)" fontSize="9.5" fontWeight="600">
                    {f.feature.slice(0, 18)}
                  </text>
                  <rect x={125} y={y + 2} width={Math.max(4, w)} height={14} rx={4} fill="#F59E0B" opacity={0.9} />
                  <text x={130 + w} y={y + 12.5} fill="var(--text-primary)" fontSize="9.5" fontWeight="700">
                    {f.pct}%
                  </text>
                </g>
              );
            })}
          </svg>
        </ChartCard>

        {/* 7. INTERACTIVE CONFUSION MATRIX (12,000 UNSEEN SAMPLES) */}
        <ChartCard
          title={`6. Unseen Test Confusion Matrix (${cm?.test_size?.toLocaleString() || '12,000'} Samples)`}
          stage="Stage G"
          co="CO3 L5"
          insight="Held-out 20% stratified test split confirms near-zero misclassification across all 4 weather classes."
        >
          {cm && (
            <svg viewBox="0 0 380 215" className="w-full h-52">
              {cm.matrix.map((row, i) =>
                row.map((val, j) => {
                  const x = 85 + j * 66;
                  const y = 26 + i * 38;
                  const alpha = Math.max(0.08, Math.min(0.92, val / cmMax));
                  return (
                    <g
                      key={`${i}-${j}`}
                      className="cursor-pointer"
                      onMouseEnter={() => setHoverTip(`True ${cm.classes[i]} → Pred ${cm.classes[j]}: ${val.toLocaleString()}`)}
                      onMouseLeave={() => setHoverTip(null)}
                    >
                      <rect x={x} y={y} width={62} height={34} rx={5} fill={`rgba(14, 165, 233, ${alpha})`} stroke="var(--border-card)" />
                      <text x={x + 31} y={y + 21} textAnchor="middle" fill={alpha > 0.45 ? '#FFFFFF' : 'var(--text-primary)'} fontSize="11" fontWeight="700">
                        {val.toLocaleString()}
                      </text>
                    </g>
                  );
                })
              )}
              {cm.classes.map((c, idx) => (
                <React.Fragment key={c}>
                  <text x={78} y={47 + idx * 38} textAnchor="end" fill="var(--text-secondary)" fontSize="10" fontWeight="600">{c}</text>
                  <text x={116 + idx * 66} y={17} textAnchor="middle" fill="var(--text-secondary)" fontSize="10" fontWeight="600">{c}</text>
                </React.Fragment>
              ))}
            </svg>
          )}
        </ChartCard>

        {/* 8. 7-MODEL ACCURACY VS INFERENCE LATENCY */}
        <ChartCard
          title="7. 7-Classifier Accuracy & Latency Benchmark"
          stage="Stage G"
          co="CO3 L5"
          insight="Random Forest, HistGB, and Decision Tree hit 100.0% accuracy; KNN hits 99.41%; Naive Bayes drops to 81.23% due to correlated weather features."
        >
          <svg viewBox="0 0 380 230" className="w-full h-56">
            {comparison.map((row, idx) => {
              const acc = Number(row['Accuracy'] || 0) * 100;
              const lat = Number(row['Latency (ms/sample)'] || 0.001);
              const y = 12 + idx * 30;
              const w = Math.max(10, ((acc - 70) / 31) * 170);
              const colors = ['#F59E0B', '#10B981', '#8B5CF6', '#0EA5E9', '#EC4899', '#14B8A6', '#EF4444'];
              return (
                <g
                  key={String(row['Model'])}
                  className="cursor-pointer"
                  onMouseEnter={() => setHoverTip(`${row['Model']}: ${acc.toFixed(2)}% Acc • ${lat} ms/sample`)}
                  onMouseLeave={() => setHoverTip(null)}
                >
                  <text x={122} y={y + 13} textAnchor="end" fill="var(--text-secondary)" fontSize="8.5" fontWeight="600">
                    {String(row['Model']).replace(' (Hist)', '').replace(' (RBF)', '').replace(' (Gaussian)', '').replace('Support Vector Machine', 'SVM').replace('K-Nearest Neighbors (KNN)', 'KNN')}
                  </text>
                  <rect x={128} y={y + 2} width={w} height={15} rx={4} fill={colors[idx % colors.length]} opacity={0.9} />
                  <text x={133 + w} y={y + 13} fill="var(--text-primary)" fontSize="8.5" fontWeight="700">
                    {acc.toFixed(2)}% ({lat}ms)
                  </text>
                </g>
              );
            })}
          </svg>
        </ChartCard>
      </div>

      {/* 8b. LINEAR REGRESSION VS RANDOM FOREST REGRESSOR BENCHMARK */}
      {charts.reg_benchmark && (
        <ChartCard
          title="8. Regression Comparison: Linear Regression vs. Random Forest Regressor (+24h Temp)"
          stage="Stage F & G"
          co="CO2–CO3"
          insight="Compares parametric LinearRegression against non-linear RandomForestRegressor on +24h temperature forecasting (R² and MAE in °C)."
        >
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div className="bg-[var(--bg-sub)] rounded-xl p-3 border border-[var(--border-card)] flex items-center justify-between">
              <div>
                <div className="text-xs font-bold text-[var(--text-primary)]">Linear Regression</div>
                <div className="text-[11px] text-[var(--text-muted)]">Parametric Linear Baseline</div>
              </div>
              <div className="text-right">
                <div className="text-sm font-bold text-emerald-500">R² = {charts.reg_benchmark.linreg_r2}</div>
                <div className="text-[11px] text-[var(--text-secondary)]">MAE = {charts.reg_benchmark.linreg_mae} °C</div>
              </div>
            </div>
            <div className="bg-[var(--bg-sub)] rounded-xl p-3 border border-[var(--border-card)] flex items-center justify-between">
              <div>
                <div className="text-xs font-bold text-[var(--text-primary)]">Random Forest Regressor</div>
                <div className="text-[11px] text-[var(--text-muted)]">Non-Linear Tree Ensemble (+24h/+72h/SLP)</div>
              </div>
              <div className="text-right">
                <div className="text-sm font-bold text-amber-500">R² = {charts.reg_benchmark.rf_r2}</div>
                <div className="text-[11px] text-[var(--text-secondary)]">MAE = {charts.reg_benchmark.rf_mae} °C</div>
              </div>
            </div>
          </div>
        </ChartCard>
      )}

      {/* 9. FULL-WIDTH K-MEANS PCA CLUSTERING & ISOLATION FOREST */}
      {pcaPts.length > 0 && (
        <ChartCard
          title="8. Unsupervised ML: K-Means (k=4) Weather Regimes & Isolation Forest Outliers (PCA)"
          stage="Stage H"
          co="CO4 L5"
          badge={`PC1 ${charts.kmeans_pca.var_explained?.[0] || 26.3}% • PC2 ${charts.kmeans_pca.var_explained?.[1] || 11.7}% Variance`}
          insight="Interactive 2D PCA projection of the 4 K-Means atmospheric clusters (stars = centroids, red rings = Isolation Forest outliers)."
        >
          <svg viewBox="0 0 380 210" className="w-full h-64">
            <line x1={36} y1={185} x2={360} y2={185} stroke="var(--border-card)" />
            <line x1={36} y1={20} x2={36} y2={185} stroke="var(--border-card)" />
            {pcaPts.map((pt, idx) => (
              <circle
                key={idx}
                cx={mapPX(pt.x)}
                cy={mapPY2(pt.y)}
                r={pt.outlier ? 3.8 : 2.6}
                fill={CLUSTER_COLORS[pt.cluster % CLUSTER_COLORS.length]}
                stroke={pt.outlier ? '#EF4444' : 'none'}
                strokeWidth={pt.outlier ? 1.2 : 0}
                opacity={0.7}
                onMouseEnter={() => setHoverTip(`${pt.label}${pt.outlier ? ' [IsolationForest Outlier]' : ''} (PC1: ${pt.x}, PC2: ${pt.y})`)}
                onMouseLeave={() => setHoverTip(null)}
              />
            ))}
            {pcaCents.map((c) => (
              <g
                key={c.cluster}
                onMouseEnter={() => setHoverTip(`Centroid: ${c.label}`)}
                onMouseLeave={() => setHoverTip(null)}
              >
                <circle cx={mapPX(c.x)} cy={mapPY2(c.y)} r={6} fill="var(--text-primary)" stroke="#FFFFFF" strokeWidth={1.5} />
              </g>
            ))}
          </svg>
        </ChartCard>
      )}
    </div>
  );
};
