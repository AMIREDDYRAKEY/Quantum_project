import {
  getBenchmarkMetric,
  getBenchmarkModelDefinition,
  resolveBenchmarkModelResult,
} from './benchmarkResults';

const LIVE_BENCHMARK_MODEL_IDS = [
  'classical_knn',
  'quantum_knn_z',
  'quantum_knn_hybrid',
  'adaptive_hybrid_qknn',
];

const LIVE_BENCHMARK_LABELS = {
  quantum_knn_z: 'Quantum KNN (Z)',
  quantum_knn_hybrid: 'Quantum KNN (Hybrid)',
  adaptive_hybrid_qknn: 'Proposed AH-QKNN',
};

export function buildBenchmarkChartData(datasetResults) {
  if (!datasetResults || typeof datasetResults !== 'object') {
    return [];
  }

  return LIVE_BENCHMARK_MODEL_IDS.flatMap((modelId) => {
    const model = getBenchmarkModelDefinition(modelId);
    const result = resolveBenchmarkModelResult(datasetResults, modelId);
    const accuracy = getBenchmarkMetric(result, 'accuracy');
    const f1 = getBenchmarkMetric(result, 'f1');

    if (!model || accuracy === null || f1 === null) {
      return [];
    }

    return [{
      name: LIVE_BENCHMARK_LABELS[modelId] || model.label,
      accuracy: accuracy * 100,
      f1: f1 * 100,
    }];
  });
}

export function getCircuitAscii(circuitResponse) {
  if (typeof circuitResponse?.ascii_diagram === 'string') {
    return circuitResponse.ascii_diagram;
  }

  // Retain compatibility with an older nested response while preferring Flask's
  // canonical top-level schema.
  return typeof circuitResponse?.circuit?.ascii === 'string'
    ? circuitResponse.circuit.ascii
    : '';
}

export function getDatasetDisplayName(dataset) {
  return {
    iris: 'Iris',
    wine: 'Wine',
    rain: 'Rain',
    indian_liver: 'Indian Liver',
  }[dataset] || dataset;
}

export function getPredictionClassLabel(summary, classIndex) {
  const configuredLabels = summary?.class_labels;
  if (Array.isArray(configuredLabels) && configuredLabels[classIndex]) {
    return configuredLabels[classIndex];
  }

  // Dataset summaries currently expose labelled class counts rather than the
  // source configuration's class_labels array. Object key order matches the
  // encoded class order emitted by the backend, so it is a safe display-only
  // fallback for the live-neighbor table.
  const summaryLabels = Object.keys(summary?.class_distribution || {});
  return summaryLabels[classIndex] || `Class ${classIndex}`;
}
