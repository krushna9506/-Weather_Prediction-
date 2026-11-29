import React, { useState } from 'react';
import type { TimesFMPoint } from '../types';

export const TempCurveSvg: React.FC<{ temps: number[] }> = ({ temps }) => {
  const vals = temps.length >= 4 ? temps.slice(0, 4) : [20, 25, 22, 18];
  const min = Math.min(...vals);
  const max = Math.max(...vals);
  const span = Math.max(max - min, 2);
  const ys = vals.map((t) => 46 - ((t - min) / span) * 26);
  const xs = [30, 105, 180, 255];
  const labels = ['Morning', 'Afternoon', 'Evening', 'Night'];

  const pathD = `M ${xs[0]},${ys[0]} C 65,${ys[0]} 70,${ys[1]} ${xs[1]},${ys[1]} C 140,${ys[1]} 145,${ys[2]} ${xs[2]},${ys[2]} C 215,${ys[2]} 220,${ys[3]} ${xs[3]},${ys[3]}`;

  return (
    <svg viewBox="0 0 285 90" className="w-full h-24">
      <defs>
        <linearGradient id="tempGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#F59E0B" stopOpacity="0.35" />
          <stop offset="100%" stopColor="#F59E0B" stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d={`${pathD} L ${xs[3]},62 L ${xs[0]},62 Z`} fill="url(#tempGrad)" />
      <path d={pathD} fill="none" stroke="#F59E0B" strokeWidth="2.4" strokeLinecap="round" />
      {xs.map((x, i) => (
        <g key={labels[i]}>
          <circle cx={x} cy={ys[i]} r="3.6" fill="#FBBF24" stroke="var(--bg-card)" strokeWidth="1.5" />
          <text x={x} y="74" fill="var(--text-muted)" fontSize="9.5" textAnchor="middle">{labels[i]}</text>
          <text x={x} y="87" fill="var(--text-primary)" fontSize="10.5" fontWeight="600" textAnchor="middle">
            {Math.round(vals[i])}°
          </text>
        </g>
      ))}
    </svg>
  );
};

export const WindBarsSvg: React.FC<{ series: number[] }> = ({ series }) => {
  const vals = series.length >= 16 ? series.slice(0, 18) : [8, 11, 14, 12, 16, 19, 15, 13, 11, 9, 12, 15, 17, 14, 11, 10, 12, 9];
  const wMax = Math.max(...vals, 5);
  return (
    <svg viewBox="0 0 260 54" className="w-full h-14">
      {vals.map((v, idx) => {
        const h = Math.max(4, (v / wMax) * 44);
        const x = 6 + idx * 14;
        const y = 50 - h;
        const opacity = v >= wMax * 0.7 ? 0.95 : 0.55;
        return <rect key={idx} x={x} y={y} width="5" height={h} rx="2.5" fill="#F59E0B" opacity={opacity} />;
      })}
    </svg>
  );
};

export const UvGaugeSvg: React.FC<{ uv: number }> = ({ uv }) => {
  const clamped = Math.min(Math.max(uv, 0), 12);
  const dash = (clamped / 12) * 157;
  return (
    <svg viewBox="0 0 140 76" className="w-full h-20">
      <path d="M 20,66 A 50,50 0 0,1 120,66" fill="none" stroke="var(--border-card)" strokeWidth="11" strokeLinecap="round" />
      <path
        d="M 20,66 A 50,50 0 0,1 120,66"
        fill="none"
        stroke="#F59E0B"
        strokeWidth="11"
        strokeLinecap="round"
        strokeDasharray={`${dash.toFixed(1)} 157.0`}
      />
      <text x="70" y="63" fill="var(--text-primary)" fontSize="16" fontWeight="700" textAnchor="middle">
        {uv.toFixed(1)} <tspan fontSize="10" fill="var(--text-muted)">UV</tspan>
      </text>
    </svg>
  );
};

export const TimesFmChartSvg: React.FC<{ series: TimesFMPoint[] }> = ({ series }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  if (!series.length) return null;
  const allVals = series.flatMap((s) => [s.low, s.high, s.nwp]);
  const min = Math.min(...allVals) - 1;
  const max = Math.max(...allVals) + 1;
  const span = Math.max(max - min, 2);
  const W = 680;
  const H = 175;
  const padX = 38;
  const padY = 16;
  const xAt = (i: number) => padX + (i / Math.max(series.length - 1, 1)) * (W - padX * 2);
  const yAt = (v: number) => H - padY - ((v - min) / span) * (H - padY * 2);

  const tfPath = series.map((s, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)},${yAt(s.timesfm).toFixed(1)}`).join(' ');
  const nwpPath = series.map((s, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)},${yAt(s.nwp).toFixed(1)}`).join(' ');
  const bandTop = series.map((s, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)},${yAt(s.high).toFixed(1)}`).join(' ');
  const bandBot = [...series].reverse().map((s, i) => `L ${xAt(series.length - 1 - i).toFixed(1)},${yAt(s.low).toFixed(1)}`).join(' ');
  const midVal = (min + max) / 2;
  const hp = hoverIdx !== null ? series[hoverIdx] : null;

  const hitW = (W - padX * 2) / Math.max(series.length - 1, 1);

  return (
    <div className="space-y-1.5">
      <div className="h-7 flex flex-wrap items-center gap-3 text-[11px] px-2.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-card)] overflow-hidden">
        {hp ? (
          <>
            <span className="font-bold text-[var(--text-primary)]">{hp.time}</span>
            <span className="text-amber-500 font-semibold">TimesFM: {hp.timesfm.toFixed(1)}°C</span>
            <span className="text-[var(--text-muted)]">P10–P90: {hp.low.toFixed(1)}°–{hp.high.toFixed(1)}°C</span>
            <span className="text-sky-500 font-semibold">Observed: {hp.nwp.toFixed(1)}°C</span>
            <span className="text-emerald-500 font-semibold">Δ {(hp.timesfm - hp.nwp >= 0 ? '+' : '')}{(hp.timesfm - hp.nwp).toFixed(1)}°C</span>
          </>
        ) : (
          <span className="text-[var(--text-muted)]">Move cursor over the curve to inspect hourly TimesFM forecast vs. observed values</span>
        )}
      </div>
      <svg viewBox={`0 0 ${W} ${H + 22}`} className="w-full h-52" onMouseLeave={() => setHoverIdx(null)}>
        {[min + 1, midVal, max - 1].map((g, gi) => (
          <g key={gi}>
            <line x1={padX} y1={yAt(g)} x2={W - padX} y2={yAt(g)} stroke="var(--border-card)" strokeDasharray="3 3" opacity={0.55} />
            <text x="6" y={yAt(g) + 3.5} fill="var(--text-muted)" fontSize="10">{Math.round(g)}°</text>
          </g>
        ))}
        <path d={`${bandTop} ${bandBot} Z`} fill="#F59E0B" opacity="0.18" />
        <path d={nwpPath} fill="none" stroke="#0EA5E9" strokeWidth="1.8" strokeDasharray="4 3" />
        <path d={tfPath} fill="none" stroke="#F59E0B" strokeWidth="2.5" />
        {hoverIdx !== null && (
          <line x1={xAt(hoverIdx)} y1={padY} x2={xAt(hoverIdx)} y2={H - padY} stroke="var(--text-muted)" strokeDasharray="2 2" />
        )}
        {series.map((s, idx) => (
          <g key={idx} className="cursor-pointer" onMouseEnter={() => setHoverIdx(idx)}>
            <rect x={xAt(idx) - hitW / 2} y={padY} width={hitW} height={H - padY * 2} fill="transparent" />
            {hoverIdx === idx && (
              <>
                <circle cx={xAt(idx)} cy={yAt(s.timesfm)} r="4.5" fill="#F59E0B" stroke="#FFFFFF" strokeWidth="1.5" />
                <circle cx={xAt(idx)} cy={yAt(s.nwp)} r="3.5" fill="#0EA5E9" stroke="#FFFFFF" strokeWidth="1.2" />
              </>
            )}
          </g>
        ))}
        {[0, 6, 12, 18, series.length - 1].map((idx) => (
          series[idx] ? (
            <text key={idx} x={xAt(idx)} y={H + 14} fill="var(--text-muted)" fontSize="10" textAnchor="middle">
              {series[idx].time}
            </text>
          ) : null
        ))}
      </svg>
    </div>
  );
};

export const TimesFmMultiFormatView: React.FC<{ series: TimesFMPoint[] }> = ({ series }) => {
  const [view, setView] = useState<'chart' | 'blocks' | 'table'>('chart');
  if (!series.length) return null;

  const peakPt = series.reduce((a, b) => (b.timesfm > a.timesfm ? b : a), series[0]);
  const lowPt = series.reduce((a, b) => (b.timesfm < a.timesfm ? b : a), series[0]);
  const avgSpread = (series.reduce((acc, s) => acc + (s.high - s.low), 0) / series.length / 2).toFixed(1);

  const blocks = [
    { name: 'Night', hours: '00:00 – 05:00', slice: series.slice(0, 6), emoji: '🌙' },
    { name: 'Morning', hours: '06:00 – 11:00', slice: series.slice(6, 12), emoji: '🌅' },
    { name: 'Afternoon', hours: '12:00 – 17:00', slice: series.slice(12, 18), emoji: '☀️' },
    { name: 'Evening', hours: '18:00 – 23:00', slice: series.slice(18, 24), emoji: '🌆' },
  ].filter((b) => b.slice.length > 0);

  return (
    <div className="space-y-3">
      {/* Plain-English Key Takeaways + Format Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="px-2.5 py-1 rounded-lg bg-amber-500/15 text-amber-500 font-semibold">
            Peak: {peakPt.timesfm.toFixed(1)}°C at {peakPt.time}
          </span>
          <span className="px-2.5 py-1 rounded-lg bg-sky-500/15 text-sky-500 font-semibold">
            Low: {lowPt.timesfm.toFixed(1)}°C at {lowPt.time}
          </span>
          <span className="px-2.5 py-1 rounded-lg bg-[var(--bg-card)] border border-[var(--border-card)] text-[var(--text-secondary)]">
            Avg Uncertainty: ±{avgSpread}°C
          </span>
        </div>
        <div className="flex items-center gap-1 bg-[var(--bg-card)] p-1 rounded-xl border border-[var(--border-card)] text-xs">
          {[
            { id: 'chart', label: 'Curve + Hover' },
            { id: 'blocks', label: 'Time-Block Cards' },
            { id: 'table', label: '24h Hourly Table' },
          ].map((tab) => (
            <button
              key={tab.id}
              onClick={() => setView(tab.id as 'chart' | 'blocks' | 'table')}
              className={`px-2.5 py-1 rounded-lg font-semibold transition cursor-pointer ${
                view === tab.id ? 'bg-amber-500 text-slate-950' : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {view === 'chart' && (
        <div>
          <div className="flex gap-4 text-[11px] text-[var(--text-muted)] mb-1">
            <span className="text-amber-500 font-medium">━━ TimesFM 3.0 Median (P10–P90 band)</span>
            <span className="text-sky-500 font-medium">┄┄ Observed Trajectory</span>
            <span className="ml-auto hidden sm:inline">Hover chart for hourly values</span>
          </div>
          <TimesFmChartSvg series={series} />
        </div>
      )}

      {view === 'blocks' && (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {blocks.map((b) => {
            const vals = b.slice.map((s) => s.timesfm);
            const avg = vals.reduce((a, c) => a + c, 0) / vals.length;
            const lo = Math.min(...vals);
            const hi = Math.max(...vals);
            const delta = vals[vals.length - 1] - vals[0];
            const trend = delta > 1.2 ? 'Warming ↑' : delta < -1.2 ? 'Cooling ↓' : 'Steady →';
            return (
              <div key={b.name} className="bg-[var(--bg-card)] border border-[var(--border-card)] rounded-xl p-3 space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-[var(--text-primary)]">{b.emoji} {b.name}</span>
                  <span className="text-[10px] text-[var(--text-muted)]">{b.hours}</span>
                </div>
                <div className="text-xl font-bold text-amber-500">{avg.toFixed(1)}°C <span className="text-xs font-normal text-[var(--text-muted)]">avg</span></div>
                <div className="flex items-center justify-between text-[11px] text-[var(--text-secondary)]">
                  <span>Range: {lo.toFixed(1)}°–{hi.toFixed(1)}°C</span>
                  <span className="font-semibold text-emerald-500">{trend}</span>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {view === 'table' && (
        <div className="max-h-72 overflow-y-auto rounded-xl border border-[var(--border-card)]">
          <table className="w-full text-left text-xs">
            <thead className="bg-[var(--bg-card)] text-[var(--text-secondary)] sticky top-0">
              <tr>
                <th className="p-2.5">Hour</th>
                <th className="p-2.5">TimesFM Forecast</th>
                <th className="p-2.5">Confidence Band (P10–P90)</th>
                <th className="p-2.5">Observed</th>
                <th className="p-2.5">Error (Δ)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-card)]">
              {series.map((s) => {
                const diff = s.timesfm - s.nwp;
                return (
                  <tr key={s.time} className="hover:bg-[var(--bg-card-hover)]">
                    <td className="p-2 font-semibold text-[var(--text-primary)]">{s.time}</td>
                    <td className="p-2 font-bold text-amber-500">{s.timesfm.toFixed(1)} °C</td>
                    <td className="p-2 text-[var(--text-secondary)]">{s.low.toFixed(1)}° – {s.high.toFixed(1)} °C</td>
                    <td className="p-2 text-sky-500 font-medium">{s.nwp.toFixed(1)} °C</td>
                    <td className={`p-2 font-semibold ${Math.abs(diff) <= 1.0 ? 'text-emerald-500' : 'text-amber-500'}`}>
                      {diff >= 0 ? '+' : ''}{diff.toFixed(1)} °C
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
