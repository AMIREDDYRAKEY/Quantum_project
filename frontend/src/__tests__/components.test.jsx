import React from 'react';
import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import MetricCard from '../components/MetricCard';
import ConfusionMatrix from '../components/ConfusionMatrix';
import Navbar from '../components/Navbar';
import Sidebar from '../components/Sidebar';
import CircuitViewer from '../components/CircuitViewer';
import {
  extractBenchmarkDatasets,
  getBenchmarkMetric,
  getDatasetBenchmarkResults,
  resolveBenchmarkModelResult,
} from '../utils/benchmarkResults';
import {
  buildBenchmarkChartData,
  getCircuitAscii,
  getPredictionClassLabel,
} from '../utils/predictionPresentation';
import { Activity } from 'lucide-react';

describe('MetricCard Component', () => {
  it('renders title and value properly', () => {
    render(
      <MetricCard
        title="Accuracy Rate"
        value="96.7%"
        subtitle="+12% over classical"
        icon={Activity}
        color="emerald"
      />
    );
    expect(screen.getByText('Accuracy Rate')).toBeDefined();
    expect(screen.getByText('96.7%')).toBeDefined();
    expect(screen.getByText('+12% over classical')).toBeDefined();
  });
});

describe('ConfusionMatrix Component', () => {
  it('renders confusion matrix matrix and labels correctly', () => {
    const matrix = [
      [10, 0, 0],
      [0, 9, 1],
      [0, 2, 8]
    ];
    const labels = ['setosa', 'versicolor', 'virginica'];
    render(<ConfusionMatrix matrix={matrix} labels={labels} title="Test Matrix" />);

    expect(screen.getByText('Test Matrix')).toBeDefined();
    // Labels appear in headers and rows
    expect(screen.getAllByText('setosa').length).toBeGreaterThan(0);
    expect(screen.getAllByText('versicolor').length).toBeGreaterThan(0);
    expect(screen.getAllByText('virginica').length).toBeGreaterThan(0);
  });

  it('renders fallback when matrix is null', () => {
    render(<ConfusionMatrix matrix={null} labels={[]} />);
    expect(screen.getByText('No confusion matrix data available')).toBeDefined();
  });
});

describe('Navbar Component', () => {
  it('renders header title and platform subtitle', () => {
    render(<Navbar activeDataset="iris" setActiveDataset={vi.fn()} datasets={[]} />);
    expect(screen.getByText(/Quantum k-NN Research Platform/i)).toBeDefined();
    expect(screen.getByText(/Hybrid Feature Map/i)).toBeDefined();
    expect(screen.getByText(/PennyLane QML/i)).toBeDefined();
  });
});

describe('Sidebar Component', () => {
  it('renders navigation items and triggers page change', () => {
    const setActivePage = vi.fn();
    render(<Sidebar activePage="dashboard" setActivePage={setActivePage} />);

    expect(screen.getByText('Executive Dashboard')).toBeDefined();
    expect(screen.getByText('Dataset Explorer')).toBeDefined();
    expect(screen.getByText('Quantum Feature Maps')).toBeDefined();
    expect(screen.getByText('Adaptive Hybrid QKNN')).toBeDefined();
    expect(screen.getByText('Explainable AI')).toBeDefined();

    const studioButton = screen.getByText('📂 Custom Dataset Studio');
    fireEvent.click(studioButton);
    expect(setActivePage).toHaveBeenCalledWith('custom-studio');
  });
});

describe('CircuitViewer Component', () => {
  it('renders circuit diagram text and gate counts', () => {
    const metadata = {
      display_name: 'Hybrid Feature Map (Z+ZZ+Pauli)',
      n_qubits: 4,
      depth: 1,
      total_gates: 36,
      entangling_gates: 12,
      has_entanglement: true,
    };
    const ascii = '0: ──H──RZ──\n1: ──H──RZ──';
    render(<CircuitViewer asciiDiagram={ascii} metadata={metadata} featureMapName="hybrid" />);
    expect(screen.getByText(/Hybrid Feature Map/i)).toBeDefined();
    expect(screen.getByText('36')).toBeDefined();
    expect(screen.getByText('12')).toBeDefined();
    expect(screen.getByText('Entangled State')).toBeDefined();
  });
});

describe('Prediction Playground live-result helpers', () => {
  it('maps only complete genuine benchmark metrics from the canonical backend keys', () => {
    const chartData = buildBenchmarkChartData({
      classical_knn: { accuracy: 0.9333, f1_score: 0.9327 },
      quantum_knn_z: { accuracy: 0.9, f1_score: 0.89 },
      quantum_knn_hybrid: { accuracy: 0.8, f1_score: 0.8038 },
      adaptive_hybrid_qknn: { accuracy: 0.9, f1_macro: 0.8997 },
      incomplete_model: { accuracy: 0.5 },
    });

    expect(chartData).toEqual([
      { name: 'Classical KNN', accuracy: 93.33, f1: 93.27 },
      { name: 'Quantum KNN (Z)', accuracy: 90, f1: 89 },
      { name: 'Quantum KNN (Hybrid)', accuracy: 80, f1: 80.38 },
      { name: 'Proposed AH-QKNN', accuracy: 90, f1: 89.97 },
    ]);
  });

  it('uses Flask\'s top-level circuit schema and safely handles missing data', () => {
    expect(getCircuitAscii({ ascii_diagram: '0: ──H──' })).toBe('0: ──H──');
    expect(getCircuitAscii({ circuit: { ascii: 'legacy diagram' } })).toBe('legacy diagram');
    expect(getCircuitAscii({})).toBe('');
  });

  it('falls back to labelled class-distribution keys when the summary omits class_labels', () => {
    expect(getPredictionClassLabel({ class_distribution: { setosa: 50, versicolor: 50 } }, 1))
      .toBe('versicolor');
    expect(getPredictionClassLabel({ class_labels: ['No', 'Yes'] }, 1)).toBe('Yes');
    expect(getPredictionClassLabel({}, 2)).toBe('Class 2');
  });
});

describe('Benchmark result compatibility helpers', () => {
  it('resolves canonical and legacy model keys from both supported API envelopes', () => {
    const currentEnvelope = {
      status: 'success',
      data: {
        iris: {
          quantum_knn_z: { accuracy: 0.93, f1_score: 0.92 },
          quantum_knn_zz: { accuracy: 0.91, f1_score: 0.9 },
          quantum_knn_pauli: { accuracy: 0.89, f1_score: 0.88 },
          hybrid_qknn: { accuracy: 0.8, f1_score: 0.79 },
        },
      },
    };
    const futureEnvelope = {
      status: 'success',
      data: {
        datasets: {
          iris: {
            quantum_knn_paper_hybrid: { accuracy: 0.91, f1_weighted: 0.9 },
          },
        },
      },
    };

    const currentIris = getDatasetBenchmarkResults(currentEnvelope, 'iris');
    const futureIris = getDatasetBenchmarkResults(futureEnvelope, 'iris');

    expect(resolveBenchmarkModelResult(currentIris, 'quantum_knn_z')).toEqual({ accuracy: 0.93, f1_score: 0.92 });
    expect(resolveBenchmarkModelResult(currentIris, 'quantum_knn_zz')).toEqual({ accuracy: 0.91, f1_score: 0.9 });
    expect(resolveBenchmarkModelResult(currentIris, 'quantum_knn_pauli')).toEqual({ accuracy: 0.89, f1_score: 0.88 });
    expect(resolveBenchmarkModelResult(currentIris, 'quantum_knn_hybrid')).toEqual({ accuracy: 0.8, f1_score: 0.79 });
    expect(resolveBenchmarkModelResult(futureIris, 'quantum_knn_paper_hybrid')).toEqual({ accuracy: 0.91, f1_weighted: 0.9 });
    expect(extractBenchmarkDatasets(futureEnvelope)).toEqual(futureEnvelope.data.datasets);
    expect(getBenchmarkMetric({}, 'accuracy')).toBeNull();
  });
});
