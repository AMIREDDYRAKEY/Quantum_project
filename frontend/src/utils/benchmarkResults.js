export const BENCHMARK_MODELS = Object.freeze([
  {
    id: 'classical_knn',
    resultKeys: ['classical_knn'],
    label: 'Classical KNN',
    category: 'Classical Baseline',
  },
  {
    id: 'quantum_knn_z',
    resultKeys: ['quantum_knn_z', 'z_qknn'],
    label: 'Z-QKNN',
    paperKey: 'Z',
    category: 'Paper Baseline',
  },
  {
    id: 'quantum_knn_zz',
    resultKeys: ['quantum_knn_zz', 'zz_qknn'],
    label: 'ZZ-QKNN',
    paperKey: 'ZZ',
    category: 'Paper Baseline',
  },
  {
    id: 'quantum_knn_pauli',
    resultKeys: ['quantum_knn_pauli', 'pauli_qknn'],
    label: 'Pauli-QKNN',
    paperKey: 'Pauli',
    category: 'Paper Baseline',
  },
  {
    id: 'quantum_knn_hybrid',
    resultKeys: ['quantum_knn_hybrid', 'hybrid_qknn'],
    label: 'Hybrid-QKNN',
    paperKey: 'Combined',
    category: 'Paper Baseline',
  },
  {
    id: 'quantum_knn_paper_hybrid',
    resultKeys: ['quantum_knn_paper_hybrid', 'paper_hybrid_qknn'],
    label: 'Paper-aligned Hybrid QKNN',
    category: 'Paper-aligned Variant',
  },
  {
    id: 'adaptive_hybrid_qknn',
    resultKeys: ['adaptive_hybrid_qknn'],
    label: 'Adaptive Hybrid QKNN',
    category: 'Proposed Enhanced',
  },
]);

export const DASHBOARD_MODEL_IDS = Object.freeze([
  'classical_knn',
  'quantum_knn_z',
  'quantum_knn_zz',
  'quantum_knn_pauli',
  'quantum_knn_hybrid',
  'quantum_knn_paper_hybrid',
  'adaptive_hybrid_qknn',
]);

export const COMPARISON_MODEL_IDS = DASHBOARD_MODEL_IDS;

const metricKeys = {
  accuracy: ['accuracy'],
  precision: ['precision', 'precision_weighted', 'precision_macro'],
  recall: ['recall', 'recall_weighted', 'recall_macro'],
  f1: ['f1_score', 'f1_weighted', 'f1_macro'],
};

function isRecord(value) {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

export function getBenchmarkModelDefinition(modelId) {
  return BENCHMARK_MODELS.find((model) => model.id === modelId) || null;
}

export function resolveBenchmarkModelResult(datasetResults, modelId) {
  const model = getBenchmarkModelDefinition(modelId);
  if (!model || !isRecord(datasetResults)) {
    return null;
  }

  return model.resultKeys
    .map((key) => datasetResults[key])
    .find(isRecord) || null;
}

export function getBenchmarkMetric(result, metric) {
  const keys = metricKeys[metric] || [];
  const value = keys
    .map((key) => result?.[key])
    .filter((candidate) => candidate !== null && candidate !== undefined && candidate !== '')
    .map(Number)
    .find(Number.isFinite);

  return value ?? null;
}

export function extractBenchmarkDatasets(payload) {
  const data = isRecord(payload?.data) ? payload.data : payload;
  if (!isRecord(data)) {
    return {};
  }

  return isRecord(data.datasets) ? data.datasets : data;
}

export function getDatasetBenchmarkResults(payload, dataset) {
  const results = extractBenchmarkDatasets(payload)[dataset];
  return isRecord(results) ? results : {};
}

export function buildModelMetricChartData(datasetResults, modelIds = DASHBOARD_MODEL_IDS) {
  return modelIds.flatMap((modelId) => {
    const model = getBenchmarkModelDefinition(modelId);
    const result = resolveBenchmarkModelResult(datasetResults, modelId);
    const accuracy = getBenchmarkMetric(result, 'accuracy');
    const precision = getBenchmarkMetric(result, 'precision');
    const recall = getBenchmarkMetric(result, 'recall');
    const f1 = getBenchmarkMetric(result, 'f1');

    if (!model || [accuracy, precision, recall, f1].some((value) => value === null)) {
      return [];
    }

    return [{
      name: model.label,
      accuracy: accuracy * 100,
      precision: precision * 100,
      recall: recall * 100,
      f1: f1 * 100,
    }];
  });
}
