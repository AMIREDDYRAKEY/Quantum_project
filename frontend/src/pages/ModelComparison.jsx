import React, { useState, useEffect } from 'react';
import { api } from '../services/api';
import {
  buildModelMetricChartData,
  COMPARISON_MODEL_IDS,
  extractBenchmarkDatasets,
  getBenchmarkMetric,
  getBenchmarkModelDefinition,
  getDatasetBenchmarkResults,
  resolveBenchmarkModelResult,
} from '../utils/benchmarkResults';
import { GitCompare, Download, Play, RefreshCw, Sparkles, CheckCircle2, Trophy } from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Legend
} from 'recharts';

export default function ModelComparison({ activeDataset }) {
  const [liveData, setLiveData] = useState(null);
  const [paperData, setPaperData] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    loadAll();
  }, [activeDataset]);

  const loadAll = async () => {
    setLoading(true);
    try {
      const [liveRes, paperRes] = await Promise.all([
        api.getLiveResults(),
        api.getPaperResults(),
      ]);
      if (liveRes.data) setLiveData(liveRes.data);
      if (paperRes.data?.data) setPaperData(paperRes.data.data);
    } catch (err) {
      console.error('Comparison load error:', err);
    } finally {
      setLoading(false);
    }
  };

  const currentLive = getDatasetBenchmarkResults(liveData, activeDataset);
  const currentPaper = paperData?.table_iii_results?.[activeDataset] || {};

  const modelsList = COMPARISON_MODEL_IDS
    .map(getBenchmarkModelDefinition)
    .filter(Boolean);

  const scoredLiveModels = modelsList
    .map((m) => {
      const live = resolveBenchmarkModelResult(currentLive, m.id);
      if (!live) return null;
      return {
        id: m.id,
        acc: Math.round((getBenchmarkMetric(live, 'accuracy') ?? -1) * 1e6),
        f1: Math.round((getBenchmarkMetric(live, 'f1') ?? -1) * 1e6),
        isQuantum: m.id !== 'classical_knn' ? 1 : 0,
        isAdaptive: m.id === 'adaptive_hybrid_qknn' ? 1 : 0,
      };
    })
    .filter(Boolean);
  const leadingModelId = scoredLiveModels.length
    ? scoredLiveModels.reduce((best, cur) => {
        if (cur.acc !== best.acc) return cur.acc > best.acc ? cur : best;
        if (cur.f1 !== best.f1) return cur.f1 > best.f1 ? cur : best;
        if (cur.isQuantum !== best.isQuantum) return cur.isQuantum > best.isQuantum ? cur : best;
        return cur.isAdaptive > best.isAdaptive ? cur : best;
      }).id
    : null;

  const chartData = buildModelMetricChartData(currentLive, COMPARISON_MODEL_IDS).map((result) => ({
    name: result.name,
    Accuracy: result.accuracy,
    Precision: result.precision,
    Recall: result.recall,
    F1: result.f1,
  }));

  const exportCSV = () => {
    let csv = 'Dataset,Model,Accuracy,Precision,Recall,F1_Score\n';
    if (liveData) {
      Object.entries(extractBenchmarkDatasets(liveData)).forEach(([ds, res]) => {
        modelsList.forEach((m) => {
          const mod = resolveBenchmarkModelResult(res, m.id);
          if (mod) {
            csv += `${ds},${m.label},${getBenchmarkMetric(mod, 'accuracy')},${getBenchmarkMetric(mod, 'precision')},${getBenchmarkMetric(mod, 'recall')},${getBenchmarkMetric(mod, 'f1')}\n`;
          }
        });
      });
    }
    const blob = new Blob([csv], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `quantum_knn_benchmark_comparison.csv`;
    a.click();
  };

  const exportJSON = () => {
    const blob = new Blob([JSON.stringify(extractBenchmarkDatasets(liveData), null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `quantum_knn_benchmark_comparison.json`;
    a.click();
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-white flex items-center gap-2">
            <GitCompare className="h-5 w-5 text-cyan-400" />
            Empirical Model Comparison &amp; Benchmark Reports
          </h2>
          <p className="text-xs text-slate-400 mt-1">
            Side-by-side performance matrix: Classical KNN, Paper QKNN Baselines, and Proposed AH-QKNN.
          </p>
        </div>

        <div className="flex gap-2">
          <button
            onClick={exportCSV}
            className="flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-semibold text-slate-300 hover:text-white transition"
          >
            <Download className="h-4 w-4 text-cyan-400" /> Export CSV
          </button>
          <button
            onClick={exportJSON}
            className="flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-semibold text-slate-300 hover:text-white transition"
          >
            <Download className="h-4 w-4 text-indigo-400" /> Export JSON
          </button>
        </div>
      </div>

      {/* Grouped Bar Chart */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 backdrop-blur-md">
        <h3 className="text-sm font-bold uppercase tracking-wider text-slate-200 mb-4">
          All Evaluation Metrics &bull; {activeDataset.toUpperCase()}
        </h3>
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 20 }}>
              <XAxis dataKey="name" stroke="#64748b" tick={{ fontSize: 10 }} interval={0} angle={-15} textAnchor="end" />
              <YAxis stroke="#64748b" domain={[50, 100]} tick={{ fontSize: 10 }} />
              <Tooltip
                contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155' }}
                formatter={(val) => [`${val.toFixed(1)}%`]}
              />
              <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '10px' }} />
              <Bar dataKey="Accuracy" fill="#0ea5e9" radius={[3, 3, 0, 0]} />
              <Bar dataKey="Precision" fill="#818cf8" radius={[3, 3, 0, 0]} />
              <Bar dataKey="Recall" fill="#10b981" radius={[3, 3, 0, 0]} />
              <Bar dataKey="F1" fill="#f59e0b" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Comprehensive Results Table */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 backdrop-blur-md">
        <h3 className="text-sm font-bold uppercase tracking-wider text-slate-200 mb-4">
          Live Experimental Matrix vs. Published IEEE Paper Baseline
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead className="bg-slate-950 text-slate-400 text-[10px] uppercase">
              <tr>
                <th className="p-3">Model</th>
                <th className="p-3">Category</th>
                <th className="p-3">Live Accuracy</th>
                <th className="p-3">Live Precision</th>
                <th className="p-3">Live Recall</th>
                <th className="p-3">Live F1</th>
                <th className="p-3 text-cyan-400">Paper Table III Acc</th>
                <th className="p-3 text-cyan-400">Paper Table III F1</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800">
              {modelsList.map((m) => {
                const live = resolveBenchmarkModelResult(currentLive, m.id) || {};
                const paper = m.paperKey ? currentPaper[m.paperKey] : null;
                const isProposed = m.id === 'adaptive_hybrid_qknn';
                const accuracy = getBenchmarkMetric(live, 'accuracy');
                const precision = getBenchmarkMetric(live, 'precision');
                const recall = getBenchmarkMetric(live, 'recall');
                const f1 = getBenchmarkMetric(live, 'f1');
                return (
                  <tr
                    key={m.id}
                    className={`hover:bg-slate-800/40 ${
                      isProposed ? 'bg-cyan-500/10 font-bold text-white' : 'text-slate-300'
                    }`}
                  >
                    <td className="p-3 font-sans font-bold flex items-center gap-1.5">
                      {isProposed && <Sparkles className="h-3.5 w-3.5 text-cyan-400" />}
                      <span>{m.label}</span>
                      {m.id === leadingModelId && (
                        <span className="ml-1 inline-flex items-center gap-1 rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-bold text-amber-300 border border-amber-500/40">
                          <Trophy className="h-3 w-3" /> Leading
                        </span>
                      )}
                    </td>
                    <td className="p-3 font-sans text-slate-400 text-[11px]">{m.category}</td>
                    <td className="p-3 font-bold text-cyan-400">{accuracy !== null ? (accuracy * 100).toFixed(1) + '%' : '--'}</td>
                    <td className="p-3">{precision !== null ? (precision * 100).toFixed(1) + '%' : '--'}</td>
                    <td className="p-3">{recall !== null ? (recall * 100).toFixed(1) + '%' : '--'}</td>
                    <td className="p-3 font-bold text-indigo-400">{f1 !== null ? (f1 * 100).toFixed(1) + '%' : '--'}</td>
                    <td className="p-3 text-slate-400">{paper ? (paper.accuracy * 100).toFixed(1) + '%' : 'N/A'}</td>
                    <td className="p-3 text-slate-400">{paper ? (paper.f1_score * 100).toFixed(1) + '%' : 'N/A'}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
