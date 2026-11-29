import React, { useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import type { GlobalStation, DashboardData, ActiveLocation } from '../types';
import { RefreshCw, Crosshair } from 'lucide-react';

interface Props {
  stations: GlobalStation[];
  loading: boolean;
  onRefresh: () => void;
  activeLoc: ActiveLocation;
  activeDash: DashboardData | null;
  onSelectStation: (loc: ActiveLocation) => void;
  isDark: boolean;
}

const COLOR_BY_WEATHER: Record<string, string> = {
  Sunny: '#F59E0B',
  Rainy: '#0EA5E9',
  Cloudy: '#64748B',
  Snowy: '#A855F7',
};

const TILES: Record<string, { url: string; refUrl?: string; attr: string }> = {
  'Dark Canvas': {
    url: 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}',
    refUrl: 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}',
    attr: 'Tiles &copy; Esri',
  },
  'Light Canvas': {
    url: 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}',
    refUrl: 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}',
    attr: 'Tiles &copy; Esri',
  },
  'Satellite Earth': {
    url: 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
    attr: 'Tiles &copy; Esri',
  },
  'Street Map': {
    url: 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}',
    attr: 'Tiles &copy; Esri',
  },
};

export const RadarMapView: React.FC<Props> = ({
  stations,
  loading,
  onRefresh,
  activeLoc,
  activeDash,
  onSelectStation,
  isDark,
}) => {
  const mapRef = useRef<HTMLDivElement | null>(null);
  const leafletMap = useRef<L.Map | null>(null);
  const baseLayerGroup = useRef<L.LayerGroup | null>(null);
  const markerLayer = useRef<L.LayerGroup | null>(null);

  const [theme, setTheme] = useState<string>(isDark ? 'Dark Canvas' : 'Light Canvas');
  const [filter, setFilter] = useState<string>('All');

  // Sync map basemap automatically when global Light/Dark UI theme toggles
  useEffect(() => {
    setTheme((prev) => {
      if (prev === 'Satellite Earth' || prev === 'Street Map') return prev;
      return isDark ? 'Dark Canvas' : 'Light Canvas';
    });
  }, [isDark]);

  useEffect(() => {
    if (!mapRef.current || leafletMap.current) return;
    const map = L.map(mapRef.current, { center: [22, 15], zoom: 2, minZoom: 2, worldCopyJump: true });
    baseLayerGroup.current = L.layerGroup().addTo(map);
    markerLayer.current = L.layerGroup().addTo(map);
    leafletMap.current = map;
    setTimeout(() => map.invalidateSize(), 150);
    return () => {
      map.remove();
      leafletMap.current = null;
    };
  }, []);

  useEffect(() => {
    const bg = baseLayerGroup.current;
    if (!bg) return;
    bg.clearLayers();
    const spec = TILES[theme] || TILES['Dark Canvas'];
    L.tileLayer(spec.url, { attribution: spec.attr, maxZoom: 18 }).addTo(bg);
    if (spec.refUrl) {
      L.tileLayer(spec.refUrl, { maxZoom: 18, pane: 'overlayPane' }).addTo(bg);
    }
    leafletMap.current?.invalidateSize();
  }, [theme]);

  useEffect(() => {
    const group = markerLayer.current;
    if (!group) return;
    group.clearLayers();

    const filtered = filter === 'All' ? stations : stations.filter((s) => s.predicted === filter);

    filtered.forEach((st) => {
      const col = COLOR_BY_WEATHER[st.predicted] || '#F59E0B';
      L.circleMarker([st.lat, st.lon], {
        radius: 14 + Math.min(12, st.precip_prob / 10),
        color: col,
        weight: 0,
        fillColor: col,
        fillOpacity: 0.22,
      }).addTo(group);

      const pin = L.circleMarker([st.lat, st.lon], {
        radius: 7.5,
        color: '#ffffff',
        weight: 1.8,
        fillColor: col,
        fillOpacity: 0.95,
      }).addTo(group);

      pin.bindPopup(`
        <div style="min-width:210px; font-family:Inter,sans-serif; font-size:12px;">
          <div style="font-size:14px; font-weight:700; color:#D97706; margin-bottom:2px;">${st.name}, ${st.country}</div>
          <div style="opacity:0.75; margin-bottom:6px;">Elev: ${st.alt}m • ${st.region}</div>
          <div style="margin-bottom:4px;"><b>ML Prediction:</b> ${st.predicted} (${st.confidence}%) • <b>Observed:</b> ${st.wmo_desc}</div>
          <div>🌡️ ${st.temp}°C (Feels ${st.feels_like}°C) | 💧 ${st.humidity}%</div>
          <div>⏲️ ${st.pressure} hPa | 💨 ${st.wind_speed} km/h | 🌧️ ${st.precip_prob}%</div>
        </div>
      `);

      pin.on('click', () => {
        onSelectStation({ lat: st.lat, lon: st.lon, alt: st.alt, city: st.name, country: st.country, source: 'Radar Pin' });
      });
    });

    if (activeDash) {
      const col = COLOR_BY_WEATHER[activeDash.ai.predicted] || '#06B6D4';
      L.circleMarker([activeLoc.lat, activeLoc.lon], {
        radius: 20,
        color: '#06B6D4',
        weight: 2,
        fillColor: '#06B6D4',
        fillOpacity: 0.22,
      }).addTo(group);

      L.circleMarker([activeLoc.lat, activeLoc.lon], {
        radius: 9,
        color: '#06B6D4',
        weight: 2.5,
        fillColor: col,
        fillOpacity: 1,
      })
        .bindPopup(`
          <div style="min-width:210px; font-family:Inter,sans-serif; font-size:12px;">
            <div style="font-size:14px; font-weight:700; color:#0284C7;">📍 ${activeLoc.city} (${activeLoc.source})</div>
            <div><b>ML Prediction:</b> ${activeDash.ai.predicted} (${activeDash.ai.confidence}%) • ${activeDash.current.wmo_desc}</div>
            <div>🌡️ ${activeDash.current.temp}°C | 💧 ${activeDash.current.humidity}% | 💨 ${activeDash.current.wind_speed} km/h</div>
          </div>
        `)
        .addTo(group);
    }
  }, [stations, filter, activeLoc, activeDash]);

  const flyToActive = () => {
    leafletMap.current?.flyTo([activeLoc.lat, activeLoc.lon], 6, { duration: 1.0 });
  };

  const resetGlobal = () => {
    leafletMap.current?.flyTo([22, 15], 2, { duration: 1.0 });
  };

  const avgTemp = stations.length ? (stations.reduce((a, b) => a + b.temp, 0) / stations.length).toFixed(1) : '--';
  const avgHum = stations.length ? Math.round(stations.reduce((a, b) => a + b.humidity, 0) / stations.length) : '--';
  const peakWind = stations.length ? stations.reduce((a, b) => (b.wind_speed > a.wind_speed ? b : a), stations[0]) : null;
  const filteredRows = filter === 'All' ? stations : stations.filter((s) => s.predicted === filter);

  return (
    <div className="space-y-4">
      {/* KPI Strip */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <div className="bg-[var(--bg-card)] border border-[var(--border-card)] rounded-2xl p-4 shadow-sm">
          <div className="text-xs text-[var(--text-muted)]">Live Observatories</div>
          <div className="text-2xl font-bold text-[var(--text-primary)] mt-1">{stations.length} Stations</div>
        </div>
        <div className="bg-[var(--bg-card)] border border-[var(--border-card)] rounded-2xl p-4 shadow-sm">
          <div className="text-xs text-[var(--text-muted)]">Global Avg Temp</div>
          <div className="text-2xl font-bold text-amber-500 mt-1">{avgTemp}° C</div>
        </div>
        <div className="bg-[var(--bg-card)] border border-[var(--border-card)] rounded-2xl p-4 shadow-sm">
          <div className="text-xs text-[var(--text-muted)]">Global Avg Humidity</div>
          <div className="text-2xl font-bold text-sky-500 mt-1">{avgHum}%</div>
        </div>
        <div className="bg-[var(--bg-card)] border border-[var(--border-card)] rounded-2xl p-4 shadow-sm">
          <div className="text-xs text-[var(--text-muted)]">Peak Wind Station</div>
          <div className="text-xl font-bold text-emerald-500 mt-1">
            {peakWind ? `${peakWind.wind_speed} km/h (${peakWind.name})` : '--'}
          </div>
        </div>
      </div>

      {/* Map Controls */}
      <div className="flex flex-wrap items-center justify-between gap-2 bg-[var(--bg-card)] border border-[var(--border-card)] rounded-2xl p-3 shadow-sm">
        <div className="flex flex-wrap gap-1.5">
          {['All', 'Sunny', 'Rainy', 'Cloudy', 'Snowy'].map((f) => (
            <button
              key={f}
              onClick={() => setFilter(f)}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                filter === f
                  ? 'bg-amber-500 text-black'
                  : 'bg-[var(--bg-sub)] text-[var(--text-secondary)] hover:text-amber-500'
              }`}
            >
              {f}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={theme}
            onChange={(e) => setTheme(e.target.value)}
            className="bg-[var(--bg-sub)] border border-[var(--border-card)] rounded-lg px-3 py-1.5 text-xs text-[var(--text-primary)]"
          >
            {Object.keys(TILES).map((t) => (
              <option key={t} value={t}>{t}</option>
            ))}
          </select>
          <button
            onClick={flyToActive}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-cyan-500/15 text-cyan-600 dark:text-cyan-300 border border-cyan-500/30 hover:bg-cyan-500/25 cursor-pointer"
          >
            <Crosshair className="w-3.5 h-3.5" /> Focus {activeLoc.city}
          </button>
          <button
            onClick={resetGlobal}
            className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-[var(--bg-sub)] text-[var(--text-secondary)] border border-[var(--border-card)] hover:text-[var(--text-primary)] cursor-pointer"
          >
            Global View
          </button>
          <button
            onClick={onRefresh}
            disabled={loading}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-amber-500/15 text-amber-600 dark:text-amber-300 border border-amber-500/30 hover:bg-amber-500/25 cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} /> Sync
          </button>
        </div>
      </div>

      {/* Interactive Leaflet Map */}
      <div ref={mapRef} className="w-full h-[480px] border border-[var(--border-card)] rounded-2xl overflow-hidden shadow-md" />

      {/* Station Telemetry Table */}
      <div className="bg-[var(--bg-card)] border border-[var(--border-card)] rounded-2xl overflow-hidden shadow-sm">
        <div className="overflow-x-auto max-h-72">
          <table className="w-full text-left text-xs">
            <thead className="bg-[var(--bg-sub)] text-[var(--text-secondary)] sticky top-0">
              <tr>
                <th className="p-3">Station</th>
                <th className="p-3">Country</th>
                <th className="p-3">Temp</th>
                <th className="p-3">Feels</th>
                <th className="p-3">RH</th>
                <th className="p-3">Pressure</th>
                <th className="p-3">Wind</th>
                <th className="p-3">Observed</th>
                <th className="p-3">ML Prediction</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-card)]">
              {filteredRows.map((s) => (
                <tr
                  key={s.id}
                  onClick={() => onSelectStation({ lat: s.lat, lon: s.lon, alt: s.alt, city: s.name, country: s.country, source: 'Station' })}
                  className="hover:bg-[var(--bg-card-hover)] cursor-pointer transition"
                >
                  <td className="p-3 font-semibold text-[var(--text-primary)]">{s.name}</td>
                  <td className="p-3 text-[var(--text-muted)]">{s.country}</td>
                  <td className="p-3 font-semibold text-amber-500">{s.temp}°C</td>
                  <td className="p-3 text-[var(--text-secondary)]">{s.feels_like}°C</td>
                  <td className="p-3 text-sky-500">{s.humidity}%</td>
                  <td className="p-3 text-[var(--text-secondary)]">{s.pressure} hPa</td>
                  <td className="p-3 text-[var(--text-secondary)]">{s.wind_speed} km/h</td>
                  <td className="p-3 text-[var(--text-secondary)]">{s.wmo_desc}</td>
                  <td className="p-3">
                    <span className="px-2 py-0.5 rounded-full text-[11px] font-semibold bg-amber-500/15 text-amber-600 dark:text-amber-300">
                      {s.predicted} ({s.confidence}%)
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
