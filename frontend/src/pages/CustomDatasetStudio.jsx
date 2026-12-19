import React, { useState } from 'react';
import { api } from '../services/api';
import {
  UploadCloud,
  FileSpreadsheet,
  BarChart2,
  Cpu,
  PlayCircle,
  FileText,
  CheckCircle2,
  AlertTriangle,
  ArrowRight,
  ArrowLeft,
  RefreshCw,
  Sliders,
  Database,
  Layers,
  GitCompare,
  Download,
  Info,
  Check,
  Trophy,
  Sparkles
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Legend
} from 'recharts';

export default function CustomDatasetStudio() {
  const [currentStep, setCurrentStep] = useState(1);
  const [datasetId, setDatasetId] = useState(null);
  const [overview, setOverview] = useState(null);
  const [profile, setProfile] = useState(null);
  const [configInfo, setConfigInfo] = useState(null);
  const [results, setResults] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [downloadingReport, setDownloadingReport] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');

  // Configuration Form State
  const [targetColumn, setTargetColumn] = useState('');
  const [selectedFeatures, setSelectedFeatures] = useState([]);
  const [testSize, setTestSize] = useState(0.20);
  const [maxFeatures, setMaxFeatures] = useState(4);
  const [featureSelectionMethod, setFeatureSelectionMethod] = useState('f_classif');
  const [scaleMethod, setScaleMethod] = useState('standard');
  const [sampleSize, setSampleSize] = useState(200);

  // Training Form State
  const [k, setK] = useState(3);
  const [featureMap, setFeatureMap] = useState('adaptive');
  const [weightedVoting, setWeightedVoting] = useState(true);

  // Model Selection for Visualization & Prediction
  const [selectedDetailModel, setSelectedDetailModel] = useState('adaptive');
  const [selectedPredictionModel, setSelectedPredictionModel] = useState('adaptive');

  // Prediction State
  const [manualFeatures, setManualFeatures] = useState({});

  // ==========================================
  // STEP 1: UPLOAD & PARSE
  // ==========================================
  const handleFileUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setLoading(true);
    setErrorMsg('');
    setSelectedFeatures([]);
    setTargetColumn('');
    setConfigInfo(null);
    setResults(null);
    setPrediction(null);
    try {
      const formData = new FormData();
      formData.append('file', file);
      const res = await api.uploadDataset(formData);
      if (res.data?.data) {
        setOverview(res.data.data);
        setDatasetId(res.data.data.dataset_id);
        await fetchProfile(res.data.data.dataset_id);
        setCurrentStep(2);
      }
    } catch (err) {
      console.error('Upload failed:', err);
      const detail = err.response?.data?.message || err.message;
      setErrorMsg(`Upload failed: ${detail}. If connecting to local server, ensure 'python backend/app.py' is running on port 5000.`);
    } finally {
      setLoading(false);
    }
  };

  const handleLoadSample = async (sampleName) => {
    setLoading(true);
    setErrorMsg('');
    setSelectedFeatures([]);
    setTargetColumn('');
    setConfigInfo(null);
    setResults(null);
    setPrediction(null);
    try {
      const res = await api.loadSampleDataset(sampleName);
      if (res.data?.data) {
        setOverview(res.data.data);
        setDatasetId(res.data.data.dataset_id);
        await fetchProfile(res.data.data.dataset_id);
        setCurrentStep(2);
      }
    } catch (err) {
      console.error('Load sample failed:', err);
      const detail = err.response?.data?.message || err.message;
      setErrorMsg(`Failed to load sample dataset '${sampleName}': ${detail}. If connecting to local server, ensure 'python backend/app.py' is running on port 5000.`);
    } finally {
      setLoading(false);
    }
  };

  // ==========================================
  // STEP 2: PROFILING
  // ==========================================
  const fetchProfile = async (id) => {
    try {
      const res = await api.getDatasetProfile(id);
      if (res.data?.data) {
        setProfile(res.data.data);
        const cols = res.data.data.column_names || overview?.column_names || [];
        const excludedCols = res.data.data.excluded_columns?.map((e) => e.column_name) || [];
        const validCols = cols.filter((c) => !excludedCols.includes(c));
        const recTarget =
          res.data.data.recommended_target ||
          res.data.data.candidate_target_columns?.[0] ||
          (validCols.length > 0 ? validCols[validCols.length - 1] : '');
        setTargetColumn(recTarget);
        const candidateFeats = validCols.filter((c) => c !== recTarget);
        setSelectedFeatures(candidateFeats);
      }
    } catch (err) {
      console.error('Profile fetch failed:', err);
    }
  };

  // ==========================================
  // STEP 3: CONFIGURE & PREPROCESS
  // ==========================================
  const handleConfigure = async () => {
    const excludedCols = overview?.excluded_columns?.map((e) => e.column_name) || [];
    const validCols = (overview?.column_names || []).filter((c) => !excludedCols.includes(c));
    const targetToUse =
      targetColumn ||
      profile?.recommended_target ||
      profile?.candidate_target_columns?.[0] ||
      (validCols.length > 0 ? validCols[validCols.length - 1] : '');
    if (!targetToUse) {
      setErrorMsg('Please select a valid target classification column.');
      return;
    }

    const candidateFeatures = validCols.filter((c) => c !== targetToUse);
    const featsToUse =
      selectedFeatures.length > 0
        ? selectedFeatures.filter((f) => f !== targetToUse && candidateFeatures.includes(f))
        : candidateFeatures;

    if (featsToUse.length === 0) {
      setErrorMsg('Please select at least one feature column for training.');
      return;
    }

    setLoading(true);
    setErrorMsg('');
    try {
      const res = await api.configureDataset(datasetId, {
        target_column: targetToUse,
        test_size: parseFloat(testSize),
        max_features: parseInt(maxFeatures),
        feature_selection_method: featureSelectionMethod,
        scale_method: scaleMethod,
        sample_size: sampleSize === 'full' ? 'full' : parseInt(sampleSize),
        random_state: 42,
        selected_features: featsToUse,
      });
      if (res.data?.data) {
        setConfigInfo(res.data.data);
        // Initialize prediction form with medians or means
        const initFeats = {};
        res.data.data.selected_feature_names.forEach((f) => {
          const stats = profile?.descriptive_statistics?.[f];
          initFeats[f] = stats && typeof stats.median === 'number' ? stats.median : (stats && typeof stats.mean === 'number' ? stats.mean : 0.0);
        });
        setManualFeatures(initFeats);
        setCurrentStep(4);
      }
    } catch (err) {
      console.error('Config failed:', err);
      setErrorMsg(err.response?.data?.message || 'Configuration failed.');
    } finally {
      setLoading(false);
    }
  };

  // ==========================================
  // STEP 4: TRAIN MODELS
  // ==========================================
  const handleTrain = async () => {
    setLoading(true);
    setErrorMsg('');
    try {
      const res = await api.trainCustomDataset(datasetId, {
        k: parseInt(k),
        feature_map: featureMap,
        weighted_voting: weightedVoting,
      });
      if (res.data?.data) {
        setResults(res.data.data);
        setCurrentStep(5);
      }
    } catch (err) {
      console.error('Training failed:', err);
      setErrorMsg(err.response?.data?.message || 'Training failed.');
    } finally {
      setLoading(false);
    }
  };

  // ==========================================
  // STEP 5: PREDICT
  // ==========================================
  const handlePredict = async (chosenModel) => {
    const modelToUse = chosenModel || selectedPredictionModel || 'adaptive';
    setLoading(true);
    setErrorMsg('');
    try {
      const res = await api.predictCustomDataset(datasetId, manualFeatures, modelToUse);
      if (res.data?.data) {
        setPrediction(res.data.data);
      }
    } catch (err) {
      console.error('Prediction failed:', err);
      setErrorMsg(err.response?.data?.message || 'Prediction failed.');
    } finally {
      setLoading(false);
    }
  };

  const handleDownloadReport = async () => {
    if (!datasetId) return;
    setDownloadingReport(true);
    setErrorMsg('');
    try {
      const res = await api.downloadReportBlob(datasetId);
      if (res.data && res.data.size > 500) {
        const blob = new Blob([res.data], { type: 'application/pdf' });
        const downloadUrl = window.URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = downloadUrl;
        link.download = `quantum_knn_research_report_${datasetId}.pdf`;
        document.body.appendChild(link);
        link.click();
        link.remove();
        setTimeout(() => window.URL.revokeObjectURL(downloadUrl), 10000);
      } else {
        throw new Error('Received incomplete PDF response from server.');
      }
    } catch (err) {
      console.warn('Blob download encountered error, attempting direct stream fallback:', err);
      let errMsg = 'Failed to download PDF report. Ensure model is trained first.';
      if (err.response?.data instanceof Blob) {
        try {
          const text = await err.response.data.text();
          const json = JSON.parse(text);
          if (json.message) errMsg = json.message;
        } catch (_) {}
      } else if (err.message) {
        errMsg = err.message;
      }

      // Safe direct link fallback without popup blocker intervention
      try {
        const directUrl = api.getReportDownloadUrl(datasetId);
        const fallbackLink = document.createElement('a');
        fallbackLink.href = directUrl;
        fallbackLink.setAttribute('download', `quantum_knn_research_report_${datasetId}.pdf`);
        fallbackLink.setAttribute('target', '_self');
        document.body.appendChild(fallbackLink);
        fallbackLink.click();
        fallbackLink.remove();
      } catch (fallbackErr) {
        setErrorMsg(errMsg);
      }
    } finally {
      setDownloadingReport(false);
    }
  };

  const getDatasetContext = (filename = '', targetCol = '', classes = [], overview = null, profile = null) => {
    const name = (filename || '').toLowerCase();
    const targetCounts = profile?.target_distribution || {};
    const totalCount = Object.values(targetCounts).reduce((a, b) => a + b, 0) || overview?.total_rows || 1;

    // Helper to format class breakdown
    const classBreakdown = classes.map((c) => {
      const count = targetCounts[c] ?? '--';
      const pct = typeof count === 'number' ? ((count / totalCount) * 100).toFixed(1) + '%' : '';
      return { className: c, count, pct };
    });

    // Helper to generate dynamic feature dictionary from real empirical data
    const candidateCols = overview?.column_names?.filter((c) => c !== targetCol) || [];
    const buildDynamicDict = () => {
      return candidateCols.map((col) => {
        const stats = profile?.descriptive_statistics?.[col];
        const isNum = stats?.mean !== null && stats?.mean !== undefined;
        let unit = 'Standardized [AU]';
        const colLow = col.toLowerCase();
        if (colLow.includes('nitro') || colLow.includes('phos') || colLow.includes('pota')) unit = 'kg / ha';
        else if (colLow.includes('temp')) unit = '°C';
        else if (colLow.includes('humid')) unit = '% RH';
        else if (colLow === 'ph' || colLow.includes('soil_ph')) unit = 'pH (0-14)';
        else if (colLow.includes('rain')) unit = 'mm';
        else if (colLow.includes('age')) unit = 'Years';
        else if (colLow.includes('salary') || colLow.includes('income')) unit = 'USD ($)';
        else if (colLow.includes('study') || colLow.includes('hour')) unit = 'Hours';
        else if (colLow.includes('attend') || colLow.includes('pct') || colLow.includes('rate')) unit = '%';
        else if (colLow.includes('score') || colLow.includes('grade')) unit = 'Score';
        else if (colLow.includes('tutor') || colLow.includes('count')) unit = 'Count';

        const rangeStr = isNum && stats && stats.min !== null && stats.max !== null
          ? `${stats.min} to ${stats.max}`
          : `${stats?.unique_count || '--'} categories`;

        return {
          name: col,
          label: col.replace(/_/g, ' ').replace(/\b\w/g, (l) => l.toUpperCase()),
          unit,
          type: isNum ? 'Continuous Numerical' : 'Categorical Attribute',
          range: rangeStr,
          mean: stats?.mean,
          median: stats?.median,
          std: stats?.std,
          outliers: stats?.outlier_count,
          missing: stats?.missing_count,
          description: `Observed feature '${col}' standardized and mapped into quantum angle θ = 2·arctan(x).`,
        };
      });
    };

    if (name.includes('student')) {
      return {
        domain: 'Education & Academic Analytics',
        badge: 'Academic Research',
        title: 'Student Academic Grade Tier Classification',
        summary: 'This dataset investigates the relationship between weekly study habits, class attendance rate, prior examination scores, tutoring sessions, parental guidance, and sleep patterns to predict final academic achievement tiers.',
        dataCollection: 'Compiled from academic learning management systems and institutional student records across undergraduate student cohorts.',
        targetObjective: `Classifies each student into one of ${classes.length} achievement tiers (${classes.join(', ')}). Early identification enables targeted pedagogical support and academic advising.`,
        practicalImpact: 'Enables academic departments to support students needing intervention, optimize tutoring resources, and recognize high-achieving scholars.',
        decisionGuidelines: 'Distinction: honors mentoring; Merit: maintain academic pace; Pass / At-Risk: academic advising and supplemental tutoring.',
        classBreakdown,
        featureDictionary: buildDynamicDict(),
        featureInsights: 'Key drivers such as weekly study hours and attendance percentage exhibit multi-factor interactions that are mapped onto multi-qubit Pauli rotation states.',
      };
    } else if (name.includes('agri') || name.includes('crop')) {
      return {
        domain: 'Smart Agriculture & Soil Science',
        badge: 'Agritech Research',
        title: 'Precision Soil Chemistry & Atmospheric Crop Recommendation',
        summary: 'This agricultural dataset examines multi-dimensional soil chemistry (Nitrogen, phosphorus, potassium, pH) and ambient meteorological parameters (temperature, humidity, rainfall) to recommend suitable crop varieties across multiclass farming records.',
        dataCollection: 'Standard agricultural benchmark dataset measuring empirical soil chemistry and regional weather parameters.',
        targetObjective: `Recommends optimal crop varieties tailored to soil macronutrient composition and meteorological factors (${classes.slice(0, 10).join(', ')}${classes.length > 10 ? ' ...' : ''}).`,
        practicalImpact: 'Assists agricultural decision-makers and farmers in selecting crops well-suited to local soil nutrients and rainfall patterns to maximize harvest success.',
        decisionGuidelines: 'Decision boundaries map non-linear relationships between soil minerals and climate onto multi-qubit quantum state overlap fidelities.',
        classBreakdown,
        featureDictionary: buildDynamicDict(),
        featureInsights: 'Soil nutrient ratios (N-P-K) and environmental humidity create intricate non-linear boundaries where quantum entanglement gates (CNOT) model co-dependencies between soil pH and rainfall.',
      };
    } else if (name.includes('social') || name.includes('ad') || name.includes('consumer')) {
      return {
        domain: 'Consumer Behavior & Digital Marketing',
        badge: 'Marketing Intelligence',
        title: 'Social Network Ad Conversion & Purchase Decision',
        summary: 'This dataset explores consumer demographics, estimated household salaries, daily active screen time, and weekly platform engagement to predict digital advertisement conversion likelihood.',
        dataCollection: 'Gathered from digital advertising platform interaction logs capturing demographic profiles, salary estimates, and session interaction metrics.',
        targetObjective: `Determines user purchase conversion actions (${classes.join(' vs ')}). High precision focuses promotional campaigns on receptive consumer profiles.`,
        practicalImpact: 'Optimizes promotional ad budget allocation on high-propensity consumer demographics.',
        decisionGuidelines: 'Purchased: serve targeted product checkout incentives; Not Purchased: avoid high-cost bid auctions.',
        classBreakdown,
        featureDictionary: buildDynamicDict(),
        featureInsights: 'The interplay between user age and disposable annual salary is mapped into non-linear Hilbert space angles, distinguishing spontaneous purchasers from non-converting users.',
      };
    } else if (name.includes('iris')) {
      return {
        domain: 'Botanical Morphometrics & Taxonomy',
        badge: 'Pattern Recognition',
        title: 'Fisher Iris Morphological Species Classification',
        summary: 'The classic Fisher Iris benchmark evaluates sepal length, sepal width, petal length, and petal width to discriminate between three morphologically distinct Iris species.',
        dataCollection: 'Collected by botanist Edgar Anderson on the Gaspé Peninsula, recording 150 specimens across three species from wild colonies.',
        targetObjective: `Classifies botanical specimens into species (${classes.join(', ')}). Iris Setosa is linearly separable, while Versicolor and Virginica share overlapping geometric boundaries in classical Euclidean space.`,
        practicalImpact: 'Serves as the foundational benchmark for evaluating non-linear classifier boundaries, geometric kernel mappings, and quantum state Hilbert space separability.',
        decisionGuidelines: 'Setosa: isolated by petal dimensions (<2cm); Versicolor & Virginica: require joint sepal and petal multi-qubit entanglement to resolve boundary samples.',
        classBreakdown,
        featureDictionary: buildDynamicDict(),
        featureInsights: 'Petal length and petal width dimensions serve as the strongest discriminators, transformed into 4-qubit quantum rotation angles.',
      };
    } else if (name.includes('wine')) {
      return {
        domain: 'Chemical Spectrometry & Enology',
        badge: 'Chemical Analytics',
        title: 'Wine Cultivar Spectrometric Classification',
        summary: 'Derived from chemical analysis of wines grown in the same region in Italy, measuring 13 constituents (alcohol, malic acid, ash, flavanoids, color intensity, proline).',
        dataCollection: 'Derived from chromatographic and spectrometric analysis conducted on regional wine harvests.',
        targetObjective: `Distinguishes wine origin across ${classes.length} cultivars (${classes.join(', ')}). High cultivar accuracy protects geographical indicator designations and vintage authenticity.`,
        practicalImpact: 'Chemically authenticates vintage classifications, prevents commercial dilution fraud, and guides enologists in fermentation quality control.',
        decisionGuidelines: 'Cultivar 1: high alcohol and high proline; Cultivar 2: lower flavanoids and lighter color; Cultivar 3: elevated malic acid and high ash alcalinity.',
        classBreakdown,
        featureDictionary: buildDynamicDict(),
        featureInsights: 'Chemical concentrations (flavanoids, color intensity, proline) are reduced to optimal qubit representations to detect subtle cultivar differences.',
      };
    } else if (name.includes('liver')) {
      return {
        domain: 'Clinical Gastroenterology & Healthcare',
        badge: 'Medical Diagnostics',
        title: 'Liver Disease Patient Diagnosis & Risk Assessment',
        summary: 'Evaluates age, gender, bilirubin levels, alkaline phosphatase, and protein ratios to detect patient liver disease risk.',
        dataCollection: 'Gathered from clinical patient health records and biochemical laboratory blood panels across diagnostic hospitals.',
        targetObjective: `Classifies clinical outcomes into diseased vs healthy liver profiles (${classes.join(' vs ')}). High sensitivity (recall) is clinically critical to avoid missing at-risk patients requiring intervention.`,
        practicalImpact: 'Supports medical triaging in outpatient gastroenterology clinics, alerting physicians to patients requiring specialized diagnostic consultation.',
        decisionGuidelines: 'Liver Disease: specialist referral and liver function monitoring; Healthy Control: routine health screening.',
        classBreakdown,
        featureDictionary: buildDynamicDict(),
        featureInsights: 'Enzyme markers (ALT, AST) and bilirubin levels exhibit severe variance and skewness, normalized into bounded quantum rotation angles.',
      };
    } else {
      return {
        domain: 'Custom Tabular Machine Learning',
        badge: 'User Ingested Data',
        title: `${filename || 'Custom'} Supervised Classification Task`,
        summary: `This uploaded dataset comprises ${classes.length} target classes evaluated across multi-attribute features using both Classical KNN and PennyLane Quantum KNN.`,
        dataCollection: `Uploaded directly by user (${overview?.filename || 'dataset'}) containing ${overview?.total_rows || '--'} rows and ${overview?.total_columns || '--'} columns.`,
        targetObjective: `The classification pipeline predicts target attribute '${targetCol}' (${classes.join(', ')}). Evaluating state overlap fidelity provides a quantum-mechanic alternative to Euclidean distance.`,
        practicalImpact: 'Evaluates whether parameterized quantum Hilbert state space embedding offers separability advantages for domain-specific tabular datasets.',
        decisionGuidelines: `Samples are assigned to one of ${classes.length} categories based on distance-weighted voting from k nearest training neighbors.`,
        classBreakdown,
        featureDictionary: buildDynamicDict(),
        featureInsights: 'Continuous numerical attributes are standardized and mapped into unitary quantum rotation angles to explore non-Euclidean nearest-neighbor margins.',
      };
    }
  };

  const handleTargetChange = (newTarget) => {
    setTargetColumn(newTarget);
    const excludedCols = overview?.excluded_columns?.map((e) => e.column_name) || [];
    const candidates = (overview?.column_names || []).filter((c) => c !== newTarget && !excludedCols.includes(c));
    if (selectedFeatures.length > 0) {
      setSelectedFeatures(selectedFeatures.filter((f) => f !== newTarget));
    } else {
      setSelectedFeatures(candidates);
    }
  };

  const toggleFeature = (feat) => {
    const excludedCols = overview?.excluded_columns?.map((e) => e.column_name) || [];
    const candidates = overview?.column_names?.filter((c) => c !== targetColumn && !excludedCols.includes(c)) || [];
    const current = selectedFeatures.length === 0 ? [...candidates] : [...selectedFeatures];
    if (current.includes(feat)) {
      setSelectedFeatures(current.filter((f) => f !== feat));
    } else {
      setSelectedFeatures([...current, feat]);
    }
  };

  const selectAllFeatures = () => {
    const excludedCols = overview?.excluded_columns?.map((e) => e.column_name) || [];
    const candidates = overview?.column_names?.filter((c) => c !== targetColumn && !excludedCols.includes(c)) || [];
    setSelectedFeatures(candidates);
  };

  const clearAllFeatures = () => {
    setSelectedFeatures([]);
  };

  const renderConfusionMatrix = (matrix, classes = []) => {
    if (!matrix || !matrix.length) return null;
    return (
      <div className="overflow-x-auto">
        <div className="inline-block min-w-full">
          <div className="text-[10px] font-bold uppercase tracking-wider text-slate-400 font-mono mb-2">
            Confusion Matrix (Rows: Ground Truth Class, Columns: Predicted Class)
          </div>
          <table className="border-collapse text-xs font-mono">
            <thead>
              <tr>
                <th className="p-2 text-slate-500 text-[10px]">Actual \ Pred</th>
                {classes.map((cls, j) => (
                  <th key={j} className="p-2 text-center text-cyan-400 font-bold max-w-[90px] truncate" title={cls}>
                    {cls}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {matrix.map((row, i) => (
                <tr key={i} className="border-t border-slate-800/80">
                  <td className="p-2 font-bold text-slate-300 max-w-[90px] truncate" title={classes[i] || `Class ${i}`}>
                    {classes[i] || `Class ${i}`}
                  </td>
                  {row.map((val, j) => {
                    const isDiag = i === j;
                    return (
                      <td
                        key={j}
                        className={`p-2.5 text-center font-bold ${
                          isDiag
                            ? val > 0
                              ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                              : 'bg-slate-900 text-slate-500'
                            : val > 0
                            ? 'bg-rose-500/20 text-rose-300 border border-rose-500/30'
                            : 'bg-slate-950 text-slate-600'
                        }`}
                      >
                        {val}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    );
  };

  const stepsList = [
    { num: 1, title: 'Upload Dataset', icon: UploadCloud },
    { num: 2, title: 'Profiling & Task', icon: BarChart2 },
    { num: 3, title: 'Quantum Config', icon: Sliders },
    { num: 4, title: 'Train & Evaluate', icon: Cpu },
    { num: 5, title: 'Results & Comparison', icon: GitCompare },
    { num: 6, title: 'Live Prediction', icon: PlayCircle },
    { num: 7, title: 'PDF Report', icon: FileText },
  ];

  return (
    <div className="space-y-6">
      {/* Top Banner */}
      <div className="rounded-2xl border border-cyan-500/30 bg-gradient-to-r from-slate-900 via-indigo-950/40 to-slate-900 p-6 shadow-xl">
        <div className="inline-flex items-center gap-2 rounded-full bg-cyan-500/20 px-3 py-1 text-xs font-bold text-cyan-300 border border-cyan-500/30 mb-2">
          <Database className="h-3.5 w-3.5" /> End-to-End Quantum Machine Learning Pipeline
        </div>
        <h2 className="text-2xl font-black text-white tracking-tight flex items-center gap-2">
          <UploadCloud className="h-6 w-6 text-cyan-400" />
          Real-World Dataset Ingestion & Quantum KNN Studio
        </h2>
        <p className="mt-1 text-xs text-slate-300 max-w-3xl leading-relaxed">
          Upload any classification dataset (<strong>CSV, XLSX, XLS</strong>). The platform automatically profiles statistics, identifies target suitability, safeguards qubit resources, constructs PennyLane quantum circuits, and compares Quantum KNN against Classical KNN.
        </p>
      </div>

      {/* Stepper Navigation */}
      <div className="flex overflow-x-auto rounded-2xl border border-slate-800 bg-slate-950/80 p-2 text-xs">
        {stepsList.map((s) => {
          const Icon = s.icon;
          const isDone = currentStep > s.num;
          const isCurrent = currentStep === s.num;
          return (
            <button
              key={s.num}
              onClick={() => {
                if (s.num <= 2 && overview) setCurrentStep(s.num);
                if (s.num === 3 && profile) setCurrentStep(3);
                if (s.num === 4 && configInfo) setCurrentStep(4);
                if (s.num === 5 && results) setCurrentStep(5);
                if (s.num === 6 && results) setCurrentStep(6);
                if (s.num === 7 && results) setCurrentStep(7);
              }}
              className={`flex flex-1 items-center justify-center gap-2 rounded-xl py-2.5 px-3 font-bold transition whitespace-nowrap ${
                isCurrent
                  ? 'bg-gradient-to-r from-cyan-500 to-indigo-600 text-white shadow-lg shadow-cyan-500/20'
                  : isDone
                  ? 'text-cyan-400 hover:bg-slate-900'
                  : 'text-slate-500 hover:text-slate-300'
              }`}
            >
              <div className={`flex h-5 w-5 items-center justify-center rounded-full text-[10px] ${isCurrent ? 'bg-white text-slate-950 font-black' : isDone ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40' : 'bg-slate-900 text-slate-500'}`}>
                {isDone ? <Check className="h-3 w-3" /> : s.num}
              </div>
              <span>{s.title}</span>
            </button>
          );
        })}
      </div>

      {errorMsg && (
        <div className="rounded-xl bg-red-500/10 border border-red-500/30 p-4 text-xs font-semibold text-red-300 flex items-center gap-2">
          <AlertTriangle className="h-4 w-4 flex-shrink-0" />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* ========================================================= */}
      {/* STEP 1: DATASET UPLOAD & SAMPLE INGESTION                  */}
      {/* ========================================================= */}
      {currentStep === 1 && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            {/* Drag & Drop Upload Zone */}
            <div className="rounded-2xl border-2 border-dashed border-slate-700 bg-slate-900/50 p-8 text-center hover:border-cyan-400 transition">
              <UploadCloud className="h-12 w-12 text-cyan-400 mx-auto mb-3 animate-pulse" />
              <h3 className="text-base font-bold text-white">Upload Your Custom Dataset</h3>
              <p className="text-xs text-slate-400 mt-1 max-w-sm mx-auto">
                Drag and drop your file here, or click to browse. Supports <strong>CSV, XLSX, XLS</strong> (up to 50 MB).
              </p>
              <label className="mt-5 inline-flex items-center gap-2 rounded-xl bg-cyan-500 px-6 py-3 text-xs font-bold text-slate-950 shadow-lg shadow-cyan-500/25 hover:bg-cyan-400 cursor-pointer transition">
                <span>Select Tabular File</span>
                <input
                  type="file"
                  accept=".csv, .xlsx, .xls"
                  onChange={handleFileUpload}
                  className="hidden"
                />
              </label>
            </div>

            {/* 1-Click Benchmark Presets */}
            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 flex flex-col justify-between">
              <div>
                <span className="text-[10px] font-bold uppercase tracking-wider text-cyan-400 font-mono">
                  Instant Test Benchmarks
                </span>
                <h3 className="text-base font-bold text-white mt-1">Or Choose a Verified Research Dataset</h3>
                <p className="text-xs text-slate-400 mt-1">
                  Test the complete pipeline immediately with one of the four reference datasets:
                </p>

                <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3">
                  {[
                    { id: 'iris', name: 'Iris Flower', rows: '150 rows', cols: '4 features', badge: 'Botany' },
                    { id: 'student', name: 'Student Grades', rows: '150 rows', cols: '6 features', badge: 'Education' },
                    { id: 'agriculture', name: 'Crop Harvest', rows: '160 rows', cols: '7 features', badge: 'Agriculture' },
                    { id: 'social', name: 'Social Ads Action', rows: '180 rows', cols: '5 features', badge: 'Social Media' },
                    { id: 'wine', name: 'Wine Dataset', rows: '178 rows', cols: '13 features', badge: 'Chemistry' },
                    { id: 'indian_liver', name: 'Indian Liver Patient', rows: '583 rows', cols: '10 features', badge: 'Healthcare' },
                  ].map((s) => (
                    <button
                      key={s.id}
                      onClick={() => handleLoadSample(s.id)}
                      disabled={loading}
                      className="rounded-xl border border-slate-800 bg-slate-950 p-3.5 text-left transition hover:border-cyan-400 hover:bg-slate-850 cursor-pointer flex flex-col justify-between"
                    >
                      <div>
                        <div className="flex items-center justify-between">
                          <span className="text-[9px] font-bold uppercase tracking-wider text-cyan-400 bg-cyan-950/60 px-1.5 py-0.5 rounded border border-cyan-800/40">
                            {s.badge}
                          </span>
                        </div>
                        <div className="font-bold text-xs text-white capitalize mt-1.5">{s.name}</div>
                        <div className="text-[11px] font-mono text-slate-400 mt-0.5">{s.rows} &bull; {s.cols}</div>
                      </div>
                      <span className="text-[10px] font-bold uppercase tracking-wider text-indigo-400 mt-2 block">
                        Load Dataset &rarr;
                      </span>
                    </button>
                  ))}
                </div>
              </div>

              {loading && (
                <div className="mt-4 flex items-center justify-center gap-2 text-xs text-cyan-300">
                  <RefreshCw className="h-4 w-4 animate-spin" /> Ingesting and analyzing dataset...
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* ========================================================= */}
      {/* STEP 2: PROFILING & TASK IDENTIFICATION                   */}
      {/* ========================================================= */}
      {currentStep === 2 && overview && profile && (
        <div className="space-y-6">
          {/* Overview KPI Cards */}
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
            <div className="rounded-xl bg-slate-900/80 p-3.5 border border-slate-800">
              <span className="text-[11px] text-slate-400 block">Dataset Name</span>
              <strong className="text-sm font-bold text-white truncate block" title={overview.filename}>{overview.filename}</strong>
            </div>
            <div className="rounded-xl bg-slate-900/80 p-3.5 border border-slate-800">
              <span className="text-[11px] text-slate-400 block">Total Records</span>
              <strong className="text-base font-bold text-cyan-400">{overview.total_rows.toLocaleString()}</strong>
            </div>
            <div className="rounded-xl bg-slate-900/80 p-3.5 border border-slate-800">
              <span className="text-[11px] text-slate-400 block">Input Features</span>
              <strong className="text-base font-bold text-indigo-400">
                {profile.dataset_structure?.input_features_count ?? (overview.cleaned_columns_count ? overview.cleaned_columns_count - 1 : overview.total_columns - 1)}
              </strong>
            </div>
            <div className="rounded-xl bg-slate-900/80 p-3.5 border border-slate-800">
              <span className="text-[11px] text-slate-400 block">Target Column</span>
              <strong className="text-base font-bold text-emerald-400 truncate block">
                {profile.recommended_target || targetColumn || '1 Target'}
              </strong>
            </div>
            <div className="rounded-xl bg-slate-900/80 p-3.5 border border-slate-800">
              <span className="text-[11px] text-slate-400 block">Raw &rarr; Cleaned Cols</span>
              <strong className="text-base font-bold text-slate-300">
                {overview.raw_total_columns || overview.total_columns} &rarr; {overview.cleaned_columns_count || overview.total_columns}
              </strong>
            </div>
            <div className="rounded-xl bg-slate-900/80 p-3.5 border border-slate-800">
              <span className="text-[11px] text-slate-400 block">Excluded Empty Cols</span>
              <strong className={`text-base font-bold ${overview.excluded_columns_count > 0 ? 'text-amber-400' : 'text-slate-400'}`}>
                {overview.excluded_columns_count ?? 0}
              </strong>
            </div>
          </div>

          {/* Excluded Empty Columns Alert Box */}
          {overview.excluded_columns && overview.excluded_columns.length > 0 && (
            <div className="rounded-2xl border border-amber-500/30 bg-amber-500/10 p-5 space-y-3">
              <div className="flex items-center gap-2 text-amber-300 font-bold text-sm">
                <AlertTriangle className="h-4 w-4 flex-shrink-0" />
                <span>Quality Audit: {overview.excluded_columns.length} Empty Column(s) Automatically Excluded</span>
              </div>
              <p className="text-xs text-slate-300">
                The uploaded file contains {overview.raw_total_columns} total columns. The automated data quality audit detected {overview.excluded_columns.length} column(s) containing 100% missing values. These columns have been excluded from candidate features and quantum encoding:
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-2.5">
                {overview.excluded_columns.map((exc, idx) => (
                  <div key={idx} className="rounded-lg bg-slate-950/80 border border-slate-800 p-2.5 text-xs font-mono">
                    <span className="text-amber-300 font-bold block">{exc.column_name}</span>
                    <span className="text-slate-400 text-[10px] block mt-0.5">{exc.reason}</span>
                  </div>
                ))}
              </div>
              <div className="text-[11px] text-emerald-400 font-medium">
                Cleaned dataset structure: <strong>{profile.dataset_structure?.input_features_count ?? (overview.cleaned_columns_count - 1)} input features</strong> + <strong>1 target column</strong> ('{profile.recommended_target || targetColumn}').
              </div>
            </div>
          )}

          {/* Automated Task Identification Box */}
          <div className="rounded-2xl border border-cyan-500/40 bg-gradient-to-br from-slate-900 via-cyan-950/20 to-slate-900 p-6">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <span className="rounded-full bg-cyan-500/20 px-3 py-0.5 text-xs font-bold text-cyan-300 border border-cyan-500/30">
                  Automated Task Detection: {profile.task_identification?.task_type}
                </span>
                <h3 className="text-lg font-black text-white mt-1.5">
                  {profile.task_identification?.subtype || profile.task_identification?.task_type}
                </h3>
                <p className="text-xs text-slate-300 mt-1 max-w-3xl leading-relaxed">
                  {profile.task_identification?.reason}
                </p>
              </div>

              {profile.recommended_target && (
                <div className="rounded-xl bg-slate-950 p-3 border border-slate-800 text-xs">
                  <span className="text-slate-400 block text-[10px]">Detected Target Column:</span>
                  <strong className="text-emerald-400 font-mono text-sm">{profile.recommended_target}</strong>
                </div>
              )}
            </div>

            {/* Mathematically sound class balance status */}
            {profile.class_balance_status && (
              <div className={`mt-4 rounded-xl p-3 text-xs flex items-center gap-2 border ${
                profile.class_balance_analysis?.is_balanced
                  ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                  : 'bg-amber-500/10 border-amber-500/30 text-amber-300'
              }`}>
                {profile.class_balance_analysis?.is_balanced ? (
                  <CheckCircle2 className="h-4 w-4 flex-shrink-0 text-emerald-400" />
                ) : (
                  <AlertTriangle className="h-4 w-4 flex-shrink-0 text-amber-400" />
                )}
                <span className="font-medium">{profile.class_balance_status}</span>
              </div>
            )}

            {profile.limitations?.length > 0 && (
              <div className="mt-4 rounded-xl bg-slate-950/70 p-3.5 border border-slate-800 text-xs text-slate-400 space-y-1">
                <span className="font-bold text-slate-300 block">Scientific Disclosures & Limitations:</span>
                {profile.limitations.map((lim, idx) => (
                  <div key={idx} className="flex items-start gap-1.5 text-[11px]">
                    <span className="text-cyan-400">&bull;</span>
                    <span>{lim}</span>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Dataset Domain Context, Real-World Impact & Attribute Dictionary */}
          {(() => {
            const detectedTarget = targetColumn || profile.recommended_target || profile.candidate_target_columns?.[0] || '';
            const detectedClasses = profile.target_distribution ? Object.keys(profile.target_distribution) : [];
            const dsInfo = getDatasetContext(overview.filename, detectedTarget, detectedClasses, overview, profile);

            return (
              <div className="rounded-2xl border border-indigo-500/30 bg-gradient-to-br from-slate-900 via-slate-900/90 to-slate-950 p-6 space-y-5">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-800 pb-3">
                  <div className="flex items-center gap-2">
                    <span className="rounded-full bg-cyan-500/20 px-3 py-1 text-xs font-bold uppercase tracking-wider text-cyan-300 border border-cyan-500/30 flex items-center gap-1.5">
                      <Database className="h-3.5 w-3.5" /> {dsInfo.domain}
                    </span>
                    <span className="rounded-full bg-indigo-500/20 px-2.5 py-1 text-xs font-mono text-indigo-300 border border-indigo-500/30">
                      {dsInfo.badge}
                    </span>
                  </div>
                  <div className="text-xs text-slate-400 font-mono">
                    Target Column: <strong className="text-emerald-400">{detectedTarget || 'Supervised Target'}</strong>
                  </div>
                </div>

                <div>
                  <h3 className="text-lg font-black text-white">{dsInfo.title}</h3>
                  <p className="text-xs text-slate-300 mt-1.5 leading-relaxed">{dsInfo.summary}</p>
                </div>

                {/* 3-Column Context Grid */}
                <div className="grid grid-cols-1 md:grid-cols-3 gap-3.5 text-xs">
                  {/* Origin */}
                  <div className="rounded-xl border border-slate-800 bg-slate-950 p-4 space-y-1.5">
                    <span className="text-[10px] font-bold uppercase tracking-wider text-cyan-400 font-mono block">
                      Data Collection Context & Origin
                    </span>
                    <p className="text-slate-300 leading-relaxed text-[11px]">{dsInfo.dataCollection}</p>
                  </div>

                  {/* Objective & Classes */}
                  <div className="rounded-xl border border-slate-800 bg-slate-950 p-4 space-y-1.5">
                    <span className="text-[10px] font-bold uppercase tracking-wider text-emerald-400 font-mono block">
                      Target Classification Objective
                    </span>
                    <p className="text-slate-300 leading-relaxed text-[11px]">{dsInfo.targetObjective}</p>
                    {dsInfo.classBreakdown?.length > 0 && (
                      <div className="pt-2">
                        <span className="text-[10px] text-slate-400 block mb-1">Class Distribution Breakdown:</span>
                        <div className="flex flex-wrap gap-1.5">
                          {dsInfo.classBreakdown.map((cb) => (
                            <span key={cb.className} className="rounded-md bg-emerald-950/60 border border-emerald-800/40 px-2 py-0.5 text-[10px] font-mono text-emerald-300">
                              {cb.className}: <strong>{cb.count}</strong> {cb.pct && `(${cb.pct})`}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Impact & Practical Guidelines */}
                  <div className="rounded-xl border border-slate-800 bg-slate-950 p-4 space-y-1.5">
                    <span className="text-[10px] font-bold uppercase tracking-wider text-indigo-400 font-mono block">
                      Real-World Impact & Actionable Guidance
                    </span>
                    <p className="text-slate-300 leading-relaxed text-[11px]">{dsInfo.practicalImpact}</p>
                    <div className="pt-2 text-[10px] text-indigo-300 border-t border-slate-800/80 font-mono">
                      <strong>Decision Rule:</strong> {dsInfo.decisionGuidelines}
                    </div>
                  </div>
                </div>

                {/* Feature Attribute Dictionary & Real-World Units Table */}
                {dsInfo.featureDictionary?.length > 0 && (
                  <div className="rounded-xl border border-slate-800 bg-slate-950 p-4 space-y-3">
                    <div className="flex justify-between items-center border-b border-slate-800 pb-2">
                      <h4 className="text-xs font-bold uppercase tracking-wider text-cyan-400 flex items-center gap-1.5">
                        <Sliders className="h-3.5 w-3.5" /> Feature Attribute Dictionary & Measurement Units
                      </h4>
                      <span className="text-[10px] text-slate-400 font-mono">
                        {dsInfo.featureDictionary.length} Documented Attributes
                      </span>
                    </div>

                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead>
                          <tr className="border-b border-slate-800 text-[10px] font-bold uppercase tracking-wider text-slate-400 font-mono">
                            <th className="py-2 px-3">Attribute Name & Label</th>
                            <th className="py-2 px-3">Physical Unit</th>
                            <th className="py-2 px-3">Data Type</th>
                            <th className="py-2 px-3">Observed Range</th>
                            <th className="py-2 px-3">Domain Significance & Quantum Mapping</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-800/60 font-mono">
                          {dsInfo.featureDictionary.map((feat) => (
                            <tr key={feat.name} className="hover:bg-slate-900/60 transition">
                              <td className="py-2.5 px-3">
                                <div className="font-bold text-white font-sans">{feat.label}</div>
                                <div className="text-[10px] text-slate-400 font-mono">{feat.name}</div>
                              </td>
                              <td className="py-2.5 px-3">
                                <span className="rounded bg-cyan-950/80 px-2 py-0.5 text-[10px] font-bold text-cyan-300 border border-cyan-800/40">
                                  {feat.unit}
                                </span>
                              </td>
                              <td className="py-2.5 px-3 text-indigo-300 text-[11px] font-sans">{feat.type}</td>
                              <td className="py-2.5 px-3 text-emerald-400 text-[11px]">{feat.range}</td>
                              <td className="py-2.5 px-3 text-slate-300 text-[11px] font-sans max-w-xs">{feat.description}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>
            );
          })()}

          {/* Descriptive Statistics Table */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
            <h3 className="text-sm font-bold uppercase tracking-wider text-slate-200 mb-3">
              Feature Descriptive Statistics & Outlier Counts
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-[11px] font-bold uppercase tracking-wider text-slate-400 font-mono">
                    <th className="py-2.5 px-3">Column</th>
                    <th className="py-2.5 px-3">Type</th>
                    <th className="py-2.5 px-3">Mean</th>
                    <th className="py-2.5 px-3">Std</th>
                    <th className="py-2.5 px-3">Min</th>
                    <th className="py-2.5 px-3">Median</th>
                    <th className="py-2.5 px-3">Max</th>
                    <th className="py-2.5 px-3">Missing</th>
                    <th className="py-2.5 px-3">Outliers</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 font-mono">
                  {Object.entries(profile.descriptive_statistics || {}).map(([col, s]) => (
                    <tr key={col} className="hover:bg-slate-850/50">
                      <td className="py-2.5 px-3 font-bold text-white font-sans">{col}</td>
                      <td className="py-2.5 px-3 text-cyan-400">{overview.data_types[col]}</td>
                      <td className="py-2.5 px-3 text-slate-300">{s.mean !== null ? s.mean : '--'}</td>
                      <td className="py-2.5 px-3 text-slate-300">{s.std !== null ? s.std : '--'}</td>
                      <td className="py-2.5 px-3 text-slate-300">{s.min !== null ? s.min : '--'}</td>
                      <td className="py-2.5 px-3 text-emerald-400 font-bold">{s.median !== null ? s.median : '--'}</td>
                      <td className="py-2.5 px-3 text-slate-300">{s.max !== null ? s.max : '--'}</td>
                      <td className="py-2.5 px-3 text-amber-400">{s.missing_count}</td>
                      <td className="py-2.5 px-3 text-rose-400">{s.outlier_count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* First 10 Records Preview */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
            <h3 className="text-sm font-bold uppercase tracking-wider text-slate-200 mb-3">
              Dataset Ingestion Preview (First 10 Records)
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs font-mono">
                <thead>
                  <tr className="border-b border-slate-800 text-[11px] font-bold uppercase text-slate-400">
                    {overview.column_names.map((c) => (
                      <th key={c} className="py-2 px-3">{c}</th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {overview.preview_rows.map((row, idx) => (
                    <tr key={idx} className="hover:bg-slate-850/50">
                      {overview.column_names.map((c) => (
                        <td key={c} className="py-2 px-3 text-slate-300">{String(row[c] ?? '--')}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="flex justify-between items-center pt-2">
            <button
              onClick={() => setCurrentStep(1)}
              className="flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-900 px-4 py-2.5 text-xs font-bold text-slate-300 hover:text-white"
            >
              <ArrowLeft className="h-4 w-4" /> Re-upload Dataset
            </button>
            <button
              onClick={() => setCurrentStep(3)}
              className="flex items-center gap-2 rounded-xl bg-cyan-500 px-6 py-2.5 text-xs font-bold text-slate-950 shadow-lg shadow-cyan-500/25 hover:bg-cyan-400 transition"
            >
              Proceed to Quantum Configuration <ArrowRight className="h-4 w-4" />
            </button>
          </div>
        </div>
      )}

      {/* ========================================================= */}
      {/* STEP 3: QUANTUM PREPROCESSING CONFIGURATION               */}
      {/* ========================================================= */}
      {currentStep === 3 && profile && (() => {
        const excludedCols = overview?.excluded_columns?.map((e) => e.column_name) || [];
        const candidateFeatures = overview?.column_names?.filter((c) => c !== targetColumn && !excludedCols.includes(c)) || [];
        const activeCount = selectedFeatures.length > 0
          ? selectedFeatures.filter((f) => candidateFeatures.includes(f)).length
          : candidateFeatures.length;

        return (
          <div className="space-y-6">
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 space-y-5">
              <div>
                <span className="text-[10px] font-bold uppercase tracking-wider text-cyan-400 font-mono">
                  Hardware & Simulator Preprocessing Safeguards
                </span>
                <h3 className="text-lg font-black text-white mt-1">Configure Target, Feature Selection & Qubit Allocation</h3>
                <p className="text-xs text-slate-300 mt-1">
                  Because quantum state simulation scales as $2^N$ complex amplitudes, the preprocessor uses ANOVA/PCA to automatically map your selected dataset features into a compact, high-fidelity qubit representation.
                </p>
              </div>

              <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3">
                {/* Target Column Selector */}
                <div className="rounded-xl bg-slate-950 p-4 border border-slate-800">
                  <label className="text-xs font-bold text-slate-200 block mb-1">Target Class Column</label>
                  <select
                    value={targetColumn}
                    onChange={(e) => handleTargetChange(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-900 p-2 text-xs font-bold text-cyan-400 focus:outline-none"
                  >
                    {profile.candidate_target_columns?.filter((c) => !excludedCols.includes(c)).map((c) => (
                      <option key={c} value={c}>{c}</option>
                    ))}
                    {overview.column_names.filter((c) => !excludedCols.includes(c) && !profile.candidate_target_columns?.includes(c)).map((c) => (
                      <option key={c} value={c}>{c} (User Selected)</option>
                    ))}
                  </select>
                  <span className="text-[10px] text-slate-500 mt-1 block">Column to classify (automatically excluded from features)</span>
                </div>

                {/* Max Qubits / Features */}
                <div className="rounded-xl bg-slate-950 p-4 border border-slate-800">
                  <label className="text-xs font-bold text-slate-200 block mb-1">
                    Qubit Count: <strong className="text-cyan-400">{maxFeatures} Qubits</strong>
                  </label>
                  <input
                    type="range"
                    min={2}
                    max={8}
                    step={1}
                    value={maxFeatures}
                    onChange={(e) => setMaxFeatures(parseInt(e.target.value))}
                    className="w-full accent-cyan-400 mt-2 cursor-pointer"
                  />
                  <div className="flex justify-between text-[10px] text-slate-500 font-mono mt-1">
                    <span>2 Qubits (Fast)</span>
                    <span>4 Qubits (Optimal)</span>
                    <span>8 Qubits (Deep)</span>
                  </div>
                </div>

                {/* Feature Selection Method */}
                <div className="rounded-xl bg-slate-950 p-4 border border-slate-800">
                  <label className="text-xs font-bold text-slate-200 block mb-1">Dimensionality Reduction</label>
                  <select
                    value={featureSelectionMethod}
                    onChange={(e) => setFeatureSelectionMethod(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-900 p-2 text-xs font-semibold text-white focus:outline-none"
                  >
                    <option value="f_classif">ANOVA F-Value (Supervised Selection)</option>
                    <option value="mutual_info">Mutual Information Criterion</option>
                    <option value="pca">Principal Component Analysis (PCA)</option>
                  </select>
                  <span className="text-[10px] text-slate-500 mt-1 block">Algorithm to compress features to qubits</span>
                </div>

                {/* Train / Test Split Ratio */}
                <div className="rounded-xl bg-slate-950 p-4 border border-slate-800">
                  <label className="text-xs font-bold text-slate-200 block mb-1">
                    Train/Test Split: <strong className="text-indigo-400">{(100 - testSize * 100).toFixed(0)}:{ (testSize * 100).toFixed(0) }</strong>
                  </label>
                  <input
                    type="range"
                    min={0.10}
                    max={0.40}
                    step={0.05}
                    value={testSize}
                    onChange={(e) => setTestSize(parseFloat(e.target.value))}
                    className="w-full accent-indigo-400 mt-2 cursor-pointer"
                  />
                  <div className="flex justify-between text-[10px] text-slate-500 font-mono mt-1">
                    <span>90:10</span>
                    <span>80:20 (Standard)</span>
                    <span>60:40</span>
                  </div>
                </div>

                {/* Feature Scaling Method */}
                <div className="rounded-xl bg-slate-950 p-4 border border-slate-800">
                  <label className="text-xs font-bold text-slate-200 block mb-1">Feature Scaler</label>
                  <select
                    value={scaleMethod}
                    onChange={(e) => setScaleMethod(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-900 p-2 text-xs font-semibold text-white focus:outline-none"
                  >
                    <option value="standard">StandardScaler (Zero-mean, Unit-variance)</option>
                    <option value="minmax">MinMaxScaler ([-1, 1] range)</option>
                  </select>
                  <span className="text-[10px] text-slate-500 mt-1 block">Fitted strictly on training data</span>
                </div>

                {/* Sample Subsampling Guard */}
                <div className="rounded-xl bg-slate-950 p-4 border border-slate-800">
                  <label className="text-xs font-bold text-slate-200 block mb-1">
                    Experimental Sampling Tier: <strong className="text-cyan-400">{sampleSize === 'full' ? 'Full Dataset' : `${sampleSize} records`}</strong>
                  </label>
                  <select
                    value={sampleSize}
                    onChange={(e) => setSampleSize(e.target.value === 'full' ? 'full' : parseInt(e.target.value))}
                    className="w-full rounded-lg border border-slate-700 bg-slate-900 p-2 text-xs font-semibold text-white focus:outline-none"
                  >
                    <option value="200">Quick Preview: 200 records (160 train / 40 test)</option>
                    <option value="500">Standard Experiment: 500 records (400 train / 100 test)</option>
                    <option value="1000">Extended Experiment: 1,000 records (800 train / 200 test)</option>
                    <option value="full">Full Dataset: All {overview?.total_rows?.toLocaleString() || '--'} records</option>
                  </select>
                  <span className="text-[10px] text-slate-500 mt-1 block">Stratified split applied identically across all evaluated models</span>
                </div>
              </div>

              {/* Explicit Feature Selection Checklist */}
              <div className="rounded-xl border border-slate-800 bg-slate-950 p-4 space-y-3">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-800 pb-2">
                  <div>
                    <h4 className="text-xs font-bold uppercase tracking-wider text-cyan-400 flex items-center gap-1.5">
                      <Sliders className="h-3.5 w-3.5" /> Feature Selection & Inclusion Checklist
                    </h4>
                    <p className="text-[11px] text-slate-400 mt-0.5">
                      Target column <span className="font-mono text-emerald-400 font-bold">{targetColumn}</span> is automatically excluded.
                      {selectedFeatures.length === 0
                        ? ` Currently considering all ${candidateFeatures.length} candidate features.`
                        : ` Explicitly selected ${selectedFeatures.length} of ${candidateFeatures.length} features.`}
                    </p>
                  </div>
                  <div className="flex gap-2 text-xs">
                    <button
                      type="button"
                      onClick={selectAllFeatures}
                      className="px-2.5 py-1 rounded bg-slate-900 hover:bg-slate-800 text-cyan-300 border border-slate-700 text-[11px] font-medium"
                    >
                      Select All ({candidateFeatures.length})
                    </button>
                    <button
                      type="button"
                      onClick={clearAllFeatures}
                      className="px-2.5 py-1 rounded bg-slate-900 hover:bg-slate-800 text-slate-300 border border-slate-700 text-[11px] font-medium"
                    >
                      Auto-Select All
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-2 pt-1">
                  {candidateFeatures.map((feat) => {
                    const isSelected = selectedFeatures.length === 0 || selectedFeatures.includes(feat);
                    const colType = overview?.data_types?.[feat] || 'numerical';
                    return (
                      <button
                        key={feat}
                        type="button"
                        onClick={() => toggleFeature(feat)}
                        className={`flex items-center justify-between p-2 rounded-lg border text-left transition text-xs ${
                          isSelected
                            ? 'border-cyan-500/50 bg-cyan-950/40 text-white'
                            : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700'
                        }`}
                      >
                        <div className="truncate pr-1">
                          <span className="font-mono font-medium block truncate text-[11px]">{feat}</span>
                          <span className="text-[9px] text-slate-500">{colType}</span>
                        </div>
                        <div
                          className={`h-4 w-4 rounded flex items-center justify-center flex-shrink-0 text-[10px] ${
                            isSelected ? 'bg-cyan-500 text-slate-950 font-bold' : 'border border-slate-700 bg-slate-900'
                          }`}
                        >
                          {isSelected && <Check className="h-3 w-3" />}
                        </div>
                      </button>
                    );
                  })}
                </div>

                {activeCount > maxFeatures && (
                  <div className="rounded-lg bg-indigo-500/10 border border-indigo-500/30 p-2.5 text-[11px] text-indigo-300 flex items-center gap-2">
                    <Info className="h-4 w-4 flex-shrink-0 text-indigo-400" />
                    <span>
                      <strong>Dimensionality reduction notice:</strong> {activeCount} candidate features selected, which exceeds the configured qubit count ({maxFeatures}). {featureSelectionMethod.toUpperCase()} will automatically extract the top {maxFeatures} optimal features for quantum circuit encoding.
                    </span>
                  </div>
                )}
              </div>

              {/* Live Resource & Preprocessing Shape Indicator Card */}
              <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4 space-y-2">
                <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 font-mono block">
                  Quantum Resource & Preprocessing Summary
                </span>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                  <div className="rounded-lg bg-slate-900 p-2.5 border border-slate-800">
                    <span className="text-[10px] text-slate-500 block">Original Dataset Shape</span>
                    <strong className="text-white font-mono">{overview.total_rows} rows &times; {overview.total_columns} cols</strong>
                  </div>
                  <div className="rounded-lg bg-slate-900 p-2.5 border border-slate-800">
                    <span className="text-[10px] text-slate-500 block">Qubit Hilbert Space</span>
                    <strong className="text-cyan-400 font-mono">{maxFeatures} Qubits (2^{maxFeatures} = {2**maxFeatures} dims)</strong>
                  </div>
                  <div className="rounded-lg bg-slate-900 p-2.5 border border-slate-800">
                    <span className="text-[10px] text-slate-500 block">Estimated Train / Test</span>
                    <strong className="text-indigo-400 font-mono">
                      ~{Math.round((sampleSize === 'full' ? (overview?.total_rows || 2200) : parseInt(sampleSize)) * (1 - testSize))} train / ~{Math.round((sampleSize === 'full' ? (overview?.total_rows || 2200) : parseInt(sampleSize)) * testSize)} test
                    </strong>
                  </div>
                  <div className="rounded-lg bg-slate-900 p-2.5 border border-slate-800">
                    <span className="text-[10px] text-slate-500 block">Feature Scaling</span>
                    <strong className="text-emerald-400 font-mono">{scaleMethod === 'standard' ? 'StandardScaler' : 'MinMaxScaler'}</strong>
                  </div>
                </div>

                {profile.class_imbalance_warning && (
                  <div className="rounded-lg bg-amber-500/10 border border-amber-500/30 p-2.5 text-[11px] text-amber-300 flex items-center gap-2 mt-2">
                    <AlertTriangle className="h-4 w-4 flex-shrink-0" />
                    <span>{profile.class_imbalance_warning}</span>
                  </div>
                )}
              </div>

              <div className="flex justify-between items-center pt-4 border-t border-slate-800">
                <button
                  onClick={() => setCurrentStep(2)}
                  className="flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-900 px-4 py-2.5 text-xs font-bold text-slate-300 hover:text-white"
                >
                  <ArrowLeft className="h-4 w-4" /> Back to Profile
                </button>
                <button
                  onClick={handleConfigure}
                  disabled={loading}
                  className="flex items-center gap-2 rounded-xl bg-cyan-500 px-6 py-2.5 text-xs font-bold text-slate-950 shadow-lg shadow-cyan-500/25 hover:bg-cyan-400 transition"
                >
                  {loading ? <RefreshCw className="h-4 w-4 animate-spin" /> : <CheckCircle2 className="h-4 w-4" />}
                  Apply Configuration & Preprocess
                </button>
              </div>
            </div>
          </div>
        );
      })()}

      {/* ========================================================= */}
      {/* STEP 4: MODEL TRAINING & 5-MODEL BENCHMARK                 */}
      {/* ========================================================= */}
      {currentStep === 4 && configInfo && (
        <div className="space-y-6">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 space-y-5">
            <div>
              <span className="text-[10px] font-bold uppercase tracking-wider text-cyan-400 font-mono">
                Training Preprocessed Configuration
              </span>
              <h3 className="text-lg font-black text-white mt-1">Execute Multi-Model Research Benchmark</h3>
              <p className="text-xs text-slate-300 mt-1 leading-relaxed">
                In accordance with quantum research standards, clicking Train evaluates <strong>Classical KNN</strong> alongside all quantum feature maps (<strong>Z, ZZ, Pauli, Hybrid, Paper-aligned Hybrid</strong>) and our proposed <strong>Adaptive Hybrid QKNN (AH-QKNN)</strong> concurrently on identical stratified splits.
              </p>
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              {/* K Parameter */}
              <div className="rounded-xl bg-slate-950 p-4 border border-slate-800">
                <label className="text-xs font-bold text-slate-200 block mb-1">K Value (Nearest Neighbors)</label>
                <select
                  value={k}
                  onChange={(e) => setK(parseInt(e.target.value))}
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 p-2 text-xs font-bold text-cyan-400 focus:outline-none"
                >
                  <option value="1">k = 1</option>
                  <option value="3">k = 3 (Standard)</option>
                  <option value="5">k = 5</option>
                  <option value="7">k = 7</option>
                </select>
                <span className="text-[10px] text-slate-500 mt-1 block">Neighborhood cardinality in Hilbert space</span>
              </div>

              {/* Feature Map */}
              <div className="rounded-xl bg-slate-950 p-4 border border-slate-800">
                <label className="text-xs font-bold text-slate-200 block mb-1">Primary Feature Map Focus</label>
                <select
                  value={featureMap}
                  onChange={(e) => setFeatureMap(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 p-2 text-xs font-bold text-white focus:outline-none"
                >
                  <option value="adaptive">Adaptive Hybrid QKNN (LOOCV Auto-Map &amp; Bandwidth)</option>
                  <option value="hybrid">Hybrid Feature Map (Z + ZZ + Pauli)</option>
                  <option value="pauli">Pauli Feature Map (RX, RY, RZ)</option>
                  <option value="zz">ZZ Feature Map (CNOT Entanglement)</option>
                  <option value="z">Z Feature Map (Product State)</option>
                  <option value="angle">Simple Angle Encoding</option>
                </select>
                <span className="text-[10px] text-slate-500 mt-1 block">Ansatz highlighted for circuit schematic deep-dive</span>
              </div>

              {/* Weighted Voting Toggle */}
              <div className="rounded-xl bg-slate-950 p-4 border border-slate-800">
                <label className="text-xs font-bold text-slate-200 block mb-1">Voting Weighting</label>
                <div className="flex items-center gap-3 mt-2">
                  <input
                    type="checkbox"
                    id="weighted-voting"
                    checked={weightedVoting}
                    onChange={(e) => setWeightedVoting(e.target.checked)}
                    className="h-4 w-4 accent-cyan-400 cursor-pointer"
                  />
                  <label htmlFor="weighted-voting" className="text-xs font-semibold text-slate-300 cursor-pointer">
                    Fidelity-Weighted Voting (w &prop; F)
                  </label>
                </div>
                <span className="text-[10px] text-slate-500 mt-1.5 block">Weights votes by exact quantum state overlap</span>
              </div>
            </div>

            {/* Evaluated Feature Maps Architecture Breakdown */}
            <div className="rounded-xl border border-slate-800 bg-slate-950 p-4 space-y-3">
              <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 font-mono block">
                Concurrent 5-Model Benchmark Overview
              </span>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5 text-xs">
                <div className="rounded-lg bg-slate-900 p-3 border border-slate-800">
                  <div className="font-bold text-cyan-300 text-xs">Z Feature Map</div>
                  <div className="text-[10px] text-slate-400 font-mono mt-0.5">Hadamard + RZ(x)</div>
                  <p className="text-[10px] text-slate-400 mt-1">Product state encoding with zero entanglement between qubits.</p>
                </div>
                <div className="rounded-lg bg-slate-900 p-3 border border-slate-800">
                  <div className="font-bold text-indigo-300 text-xs">ZZ Feature Map</div>
                  <div className="text-[10px] text-slate-400 font-mono mt-0.5">CNOT Ladder + RZ(x_j x_k)</div>
                  <p className="text-[10px] text-slate-400 mt-1">Pairwise qubit entanglement capturing 2nd-order feature correlations.</p>
                </div>
                <div className="rounded-lg bg-slate-900 p-3 border border-slate-800">
                  <div className="font-bold text-amber-300 text-xs">Pauli Feature Map</div>
                  <div className="text-[10px] text-slate-400 font-mono mt-0.5">RX + RY + RZ + CNOT</div>
                  <p className="text-[10px] text-slate-400 mt-1">Full 3-axis Bloch sphere rotation with entangling gates.</p>
                </div>
                <div className="rounded-lg bg-slate-900 p-3 border border-cyan-500/30 bg-cyan-950/20">
                  <div className="font-bold text-emerald-300 text-xs flex items-center gap-1">
                    <Sparkles className="h-3 w-3" /> Hybrid Feature Map
                  </div>
                  <div className="text-[10px] text-cyan-400 font-mono mt-0.5">Z + ZZ + Pauli Synthesized</div>
                  <p className="text-[10px] text-slate-300 mt-1">Maximizes Hilbert state expressivity by combining all three ansatzes.</p>
                </div>
              </div>
            </div>

            <div className="flex justify-between items-center pt-4 border-t border-slate-800">
              <button
                onClick={() => setCurrentStep(3)}
                className="flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-900 px-4 py-2.5 text-xs font-bold text-slate-300 hover:text-white"
              >
                <ArrowLeft className="h-4 w-4" /> Re-configure
              </button>
              <button
                onClick={handleTrain}
                disabled={loading}
                className="flex items-center gap-2 rounded-xl bg-gradient-to-r from-emerald-500 to-cyan-500 px-8 py-3 text-xs font-black text-slate-950 shadow-xl shadow-cyan-500/25 hover:from-emerald-400 hover:to-cyan-400 transition"
              >
                {loading ? (
                  <>
                    <RefreshCw className="h-4 w-4 animate-spin" />
                    <span>Simulating Quantum States &amp; Optimizing AH-QKNN...</span>
                  </>
                ) : (
                  <>
                    <Cpu className="h-4 w-4" />
                    <span>Train Classical KNN, Quantum Maps &amp; AH-QKNN</span>
                  </>
                )}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ========================================================= */}
      {/* STEP 5: RESULTS & SIDE-BY-SIDE COMPARISON                 */}
      {/* ========================================================= */}
      {currentStep === 5 && results && (() => {
        const dsContext = getDatasetContext(
          overview?.filename,
          results.target_column,
          results.classes,
          overview,
          profile
        );
        const accuracyDelta = (results.performance_comparison?.accuracy_delta ?? 0) * 100;
        const higherModel = results.performance_comparison?.higher_accuracy_model || 'Evaluated';

        return (
          <div className="space-y-6">
            {/* Domain Context & Dataset Overview Card */}
            <div className="rounded-2xl border border-cyan-500/30 bg-gradient-to-br from-slate-900 via-indigo-950/30 to-slate-900 p-6 shadow-xl space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-800 pb-3">
                <div className="flex items-center gap-2">
                  <span className="rounded-full bg-cyan-500/20 px-3 py-1 text-[10px] font-bold uppercase tracking-wider text-cyan-300 border border-cyan-500/30">
                    {dsContext.domain}
                  </span>
                  <span className="rounded-full bg-indigo-500/20 px-2.5 py-1 text-[10px] font-mono text-indigo-300 border border-indigo-500/30">
                    {dsContext.badge}
                  </span>
                </div>
                <div className="text-xs text-slate-400 font-mono">
                  File: <strong className="text-white">{overview?.filename || datasetId}</strong> &bull; {overview?.total_rows} Rows &bull; {overview?.total_columns} Features
                </div>
              </div>

              <div>
                <h3 className="text-lg font-black text-white flex items-center gap-2">
                  <Database className="h-5 w-5 text-cyan-400" />
                  {dsContext.title}
                </h3>
                <p className="text-xs text-slate-300 mt-1 leading-relaxed">
                  {dsContext.summary}
                </p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-3 pt-1">
                {/* Collection Origin */}
                <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3.5 space-y-1">
                  <span className="text-[10px] font-bold uppercase tracking-wider text-cyan-400 font-mono block">
                    Data Collection Origin
                  </span>
                  <p className="text-xs text-slate-300 leading-relaxed text-[11px]">
                    {dsContext.dataCollection}
                  </p>
                </div>

                {/* Target Objective & Classes */}
                <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3.5 space-y-1">
                  <span className="text-[10px] font-bold uppercase tracking-wider text-emerald-400 font-mono block">
                    Target Objective & Meaning
                  </span>
                  <p className="text-xs text-slate-300 leading-relaxed text-[11px]">
                    {dsContext.targetObjective}
                  </p>
                  {dsContext.classBreakdown?.length > 0 && (
                    <div className="flex flex-wrap gap-1.5 pt-1.5">
                      {dsContext.classBreakdown.map((cb) => (
                        <span key={cb.className} className="rounded-md bg-emerald-950/60 border border-emerald-800/40 px-2 py-0.5 text-[10px] font-mono text-emerald-300">
                          {cb.className}: <strong>{cb.count}</strong> {cb.pct && `(${cb.pct})`}
                        </span>
                      ))}
                    </div>
                  )}
                </div>

                {/* Real-World Impact & Decision Support */}
                <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3.5 space-y-1">
                  <span className="text-[10px] font-bold uppercase tracking-wider text-indigo-400 font-mono block">
                    Real-World Impact & Decisions
                  </span>
                  <p className="text-xs text-slate-300 leading-relaxed text-[11px]">
                    {dsContext.practicalImpact}
                  </p>
                  <div className="text-[10px] text-indigo-300 pt-1 font-mono border-t border-slate-800/60">
                    Rule: {dsContext.decisionGuidelines}
                  </div>
                </div>
              </div>

              {/* Selected Quantum Features & Physical Units Grid */}
              <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3.5 space-y-2">
                <span className="text-[10px] font-bold uppercase tracking-wider text-cyan-400 font-mono block">
                  Quantum Hilbert Space Features & Real-World Units ({results.qubits_used} Qubits Allocated)
                </span>
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
                  {results.selected_features?.map((fName, idx) => {
                    const featInfo = dsContext.featureDictionary?.find((fd) => fd.name === fName) || {
                      label: fName,
                      unit: 'Standardized Unit [AU]',
                      type: 'Continuous',
                      description: 'Feature normalized and mapped to Pauli rotation angle.'
                    };
                    return (
                      <div key={fName} className="rounded-lg bg-slate-900 border border-slate-800 p-2.5 text-xs space-y-1">
                        <div className="flex justify-between items-start">
                          <strong className="text-white font-sans text-[11px] truncate block max-w-[120px]">{featInfo.label}</strong>
                          <span className="rounded bg-cyan-950 px-1.5 py-0.5 text-[9px] font-mono font-bold text-cyan-300 border border-cyan-800/40">
                            {featInfo.unit}
                          </span>
                        </div>
                        <div className="text-[10px] text-indigo-400 font-mono">
                          Wire q[{idx}] &bull; &theta; = 2&middot;arctan(x)
                        </div>
                        <div className="text-[10px] text-slate-400 leading-tight font-sans line-clamp-2">
                          {featInfo.description}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Top Score Comparison Cards */}
            <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
              {/* Quantum KNN Card */}
              <div className="rounded-2xl border-2 border-emerald-500/50 bg-gradient-to-br from-slate-900 via-emerald-950/30 to-slate-900 p-6 shadow-2xl">
                <div className="flex justify-between items-center border-b border-emerald-500/20 pb-3">
                  <span className="rounded-full bg-emerald-500/20 px-3 py-0.5 text-xs font-bold text-emerald-300 border border-emerald-500/30 flex items-center gap-1.5">
                    <Cpu className="h-3.5 w-3.5" /> Quantum KNN (PennyLane)
                  </span>
                  <span className="text-xs font-mono text-emerald-400 font-bold">
                    {results.qubits_used} Qubits &bull; {results.feature_map === 'adaptive' ? `Adaptive (${(results.quantum_knn?.feature_map || 'hybrid').toUpperCase()}, k=${results.quantum_knn?.k})` : `${results.feature_map.toUpperCase()} Map`}
                  </span>
                </div>
                <div className="mt-4 grid grid-cols-2 gap-4">
                  <div>
                    <span className="text-xs text-slate-400 block">Test Accuracy</span>
                    <h3 className="text-3xl font-black text-emerald-400 mt-1">
                      {(results.quantum_knn.accuracy * 100).toFixed(1)}%
                    </h3>
                  </div>
                  <div>
                    <span className="text-xs text-slate-400 block">Macro F1-Score</span>
                    <h3 className="text-3xl font-black text-white mt-1">
                      {(results.quantum_knn.f1_macro * 100).toFixed(1)}%
                    </h3>
                  </div>
                </div>
                <div className="mt-4 grid grid-cols-3 gap-2 text-[11px] font-mono text-slate-300 border-t border-emerald-500/20 pt-3">
                  <div>Precision: {(results.quantum_knn.precision_macro * 100).toFixed(1)}%</div>
                  <div>Recall: {(results.quantum_knn.recall_macro * 100).toFixed(1)}%</div>
                  <div>Inference: {results.quantum_knn.inference_time_sec}s</div>
                </div>
              </div>

              {/* Classical KNN Card */}
              <div className="rounded-2xl border-2 border-indigo-500/40 bg-gradient-to-br from-slate-900 via-indigo-950/30 to-slate-900 p-6 shadow-2xl">
                <div className="flex justify-between items-center border-b border-indigo-500/20 pb-3">
                  <span className="rounded-full bg-indigo-500/20 px-3 py-0.5 text-xs font-bold text-indigo-300 border border-indigo-500/30 flex items-center gap-1.5">
                    <BarChart2 className="h-3.5 w-3.5" /> Classical KNN (Scikit-Learn)
                  </span>
                  <span className="text-xs font-mono text-indigo-400 font-bold">
                    Euclidean Metric &bull; k={results.k}
                  </span>
                </div>
                <div className="mt-4 grid grid-cols-2 gap-4">
                  <div>
                    <span className="text-xs text-slate-400 block">Test Accuracy</span>
                    <h3 className="text-3xl font-black text-indigo-400 mt-1">
                      {(results.classical_knn.accuracy * 100).toFixed(1)}%
                    </h3>
                  </div>
                  <div>
                    <span className="text-xs text-slate-400 block">Macro F1-Score</span>
                    <h3 className="text-3xl font-black text-white mt-1">
                      {(results.classical_knn.f1_macro * 100).toFixed(1)}%
                    </h3>
                  </div>
                </div>
                <div className="mt-4 grid grid-cols-3 gap-2 text-[11px] font-mono text-slate-300 border-t border-indigo-500/20 pt-3">
                  <div>Precision: {(results.classical_knn.precision_macro * 100).toFixed(1)}%</div>
                  <div>Recall: {(results.classical_knn.recall_macro * 100).toFixed(1)}%</div>
                  <div>Inference: {results.classical_knn.inference_time_sec}s</div>
                </div>
              </div>
            </div>

            {/* 5-Model Research Benchmark Matrix Table */}
            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-800 pb-3">
                <div className="flex items-center gap-2">
                  <GitCompare className="h-4 w-4 text-cyan-400" />
                  <h3 className="text-sm font-bold uppercase tracking-wider text-white">
                    Quantum vs. Classical Research Benchmark Matrix
                  </h3>
                </div>
                <div className="flex items-center gap-2 text-xs">
                  {results.best_model && (
                    <span className="rounded-full bg-amber-500/10 border border-amber-500/30 px-2.5 py-1 text-amber-300 font-bold flex items-center gap-1">
                      <Trophy className="h-3.5 w-3.5" /> Best: {results.best_model}
                    </span>
                  )}
                  {results.best_quantum_map && (
                    <span className="rounded-full bg-cyan-500/10 border border-cyan-500/30 px-2.5 py-1 text-cyan-300 font-mono flex items-center gap-1">
                      <Sparkles className="h-3.5 w-3.5" /> Optimal Q-Map: {results.best_quantum_map.toUpperCase()}
                    </span>
                  )}
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-[11px] font-bold uppercase text-slate-400 font-mono">
                      <th className="py-2.5 px-3">Model Architecture</th>
                      <th className="py-2.5 px-3">Paradigm</th>
                      <th className="py-2.5 px-3">Test Accuracy</th>
                      <th className="py-2.5 px-3">Macro Precision</th>
                      <th className="py-2.5 px-3">Macro Recall</th>
                      <th className="py-2.5 px-3">Macro F1</th>
                      <th className="py-2.5 px-3">Latency</th>
                      <th className="py-2.5 px-3">Benchmark Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60 font-mono">
                    {(results.comparison_table || []).map((m, idx) => {
                      const modelKey = m.model_key || (m.paradigm === 'Classical' || !m.is_quantum ? 'classical' : (m.model_name || m.display_name || '').toLowerCase().split(' ')[0]);
                      const isSelected = selectedDetailModel === modelKey;
                      const accuracyVal = Number(m.accuracy) || 0;
                      const precisionVal = Number(m.precision_macro ?? m.precision) || 0;
                      const recallVal = Number(m.recall_macro ?? m.recall) || 0;
                      const f1Val = Number(m.f1_macro ?? m.f1_score) || 0;
                      const latencyVal = m.latency_sec ?? m.inference_time_sec ?? m.total_time_sec ?? '--';
                      const isQuantum = m.paradigm === 'Quantum' || m.is_quantum;

                      return (
                        <tr
                          key={idx}
                          onClick={() => setSelectedDetailModel(modelKey)}
                          className={`transition cursor-pointer ${
                            isSelected
                              ? 'bg-cyan-950/40 border-l-2 border-cyan-400'
                              : 'hover:bg-slate-850/50'
                          }`}
                        >
                          <td className="py-2.5 px-3 font-sans font-bold text-white flex items-center gap-1.5">
                            {isQuantum ? <Cpu className="h-3.5 w-3.5 text-cyan-400" /> : <BarChart2 className="h-3.5 w-3.5 text-indigo-400" />}
                            <span>{m.display_name || m.model_name}</span>
                          </td>
                          <td className="py-2.5 px-3">
                            <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${isQuantum ? 'bg-cyan-950/80 text-cyan-300 border border-cyan-800/40' : 'bg-indigo-950/80 text-indigo-300 border border-indigo-800/40'}`}>
                              {m.paradigm || (isQuantum ? 'Quantum' : 'Classical')}
                            </span>
                          </td>
                          <td className="py-2.5 px-3 font-bold text-emerald-400">{(accuracyVal * 100).toFixed(2)}%</td>
                          <td className="py-2.5 px-3 text-slate-300">{(precisionVal * 100).toFixed(2)}%</td>
                          <td className="py-2.5 px-3 text-slate-300">{(recallVal * 100).toFixed(2)}%</td>
                          <td className="py-2.5 px-3 font-bold text-white">{(f1Val * 100).toFixed(2)}%</td>
                          <td className="py-2.5 px-3 text-slate-400">{latencyVal}s</td>
                          <td className="py-2.5 px-3 font-sans">
                            {m.is_best_model ? (
                              <span className="rounded bg-amber-500/20 px-2 py-0.5 text-[10px] font-bold text-amber-300 border border-amber-500/40 inline-flex items-center gap-1">
                                <Trophy className="h-3 w-3" /> Leading Model
                              </span>
                            ) : m.is_best_quantum ? (
                              <span className="rounded bg-cyan-500/20 px-2 py-0.5 text-[10px] font-bold text-cyan-300 border border-cyan-500/40 inline-flex items-center gap-1">
                                <Sparkles className="h-3 w-3" /> Optimal Feature Map
                              </span>
                            ) : (
                              <span className="text-slate-500 text-[10px]">Evaluated</span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Hybrid Feature Map Research Investigation Card */}
            {results.hybrid_analysis && (() => {
              const deltaZ = Number(results.hybrid_analysis?.delta_accuracy_vs_z ?? results.hybrid_analysis?.delta_vs_z_accuracy ?? 0);
              const deltaF1Z = Number(results.hybrid_analysis?.delta_f1_vs_z ?? 0);
              const deltaZZ = Number(results.hybrid_analysis?.delta_accuracy_vs_zz ?? results.hybrid_analysis?.delta_vs_zz_accuracy ?? 0);
              const deltaF1ZZ = Number(results.hybrid_analysis?.delta_f1_vs_zz ?? 0);
              const deltaPauli = Number(results.hybrid_analysis?.delta_accuracy_vs_pauli ?? results.hybrid_analysis?.delta_vs_pauli_accuracy ?? 0);
              const deltaF1Pauli = Number(results.hybrid_analysis?.delta_f1_vs_pauli ?? 0);
              const deltaClassical = Number(results.hybrid_analysis?.delta_accuracy_vs_classical ?? results.hybrid_analysis?.delta_vs_classical_accuracy ?? 0);
              const deltaF1Classical = Number(results.hybrid_analysis?.delta_f1_vs_classical ?? 0);
              const insightText = results.hybrid_analysis?.recommendation || results.hybrid_analysis?.insight || 'Hybrid feature map synthesized product rotations and entanglers.';

              return (
                <div className="rounded-2xl border border-indigo-500/30 bg-gradient-to-r from-slate-900 via-indigo-950/20 to-slate-900 p-6 space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-800 pb-3">
                    <div>
                      <span className="text-[10px] font-bold uppercase tracking-wider text-cyan-400 font-mono">
                        Research Investigation Focus
                      </span>
                      <h3 className="text-sm font-bold text-white mt-0.5 flex items-center gap-2">
                        <Sparkles className="h-4 w-4 text-cyan-400" />
                        Hybrid Feature Map vs. Individual Quantum Feature Maps
                      </h3>
                    </div>
                    <span className="text-xs text-indigo-300 font-mono">
                      Synthesizes Z (Product), ZZ (CNOT Entanglement) &amp; Pauli (3-Axis)
                    </span>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                    <div className="rounded-xl border border-slate-800 bg-slate-950 p-3 space-y-1">
                      <span className="text-[10px] text-slate-400 font-mono block">&Delta; vs. Z Feature Map</span>
                      <strong className={`text-sm font-bold ${deltaZ >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                        {deltaZ >= 0 ? '+' : ''}
                        {(deltaZ * 100).toFixed(2)}%
                      </strong>
                      <div className="text-[10px] text-slate-500 font-mono">F1: {(deltaF1Z * 100).toFixed(1)}%</div>
                    </div>

                    <div className="rounded-xl border border-slate-800 bg-slate-950 p-3 space-y-1">
                      <span className="text-[10px] text-slate-400 font-mono block">&Delta; vs. ZZ Feature Map</span>
                      <strong className={`text-sm font-bold ${deltaZZ >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                        {deltaZZ >= 0 ? '+' : ''}
                        {(deltaZZ * 100).toFixed(2)}%
                      </strong>
                      <div className="text-[10px] text-slate-500 font-mono">F1: {(deltaF1ZZ * 100).toFixed(1)}%</div>
                    </div>

                    <div className="rounded-xl border border-slate-800 bg-slate-950 p-3 space-y-1">
                      <span className="text-[10px] text-slate-400 font-mono block">&Delta; vs. Pauli Feature Map</span>
                      <strong className={`text-sm font-bold ${deltaPauli >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                        {deltaPauli >= 0 ? '+' : ''}
                        {(deltaPauli * 100).toFixed(2)}%
                      </strong>
                      <div className="text-[10px] text-slate-500 font-mono">F1: {(deltaF1Pauli * 100).toFixed(1)}%</div>
                    </div>

                    <div className="rounded-xl border border-slate-800 bg-slate-950 p-3 space-y-1">
                      <span className="text-[10px] text-slate-400 font-mono block">&Delta; vs. Classical KNN</span>
                      <strong className={`text-sm font-bold ${deltaClassical >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                        {deltaClassical >= 0 ? '+' : ''}
                        {(deltaClassical * 100).toFixed(2)}%
                      </strong>
                      <div className="text-[10px] text-slate-500 font-mono">F1: {(deltaF1Classical * 100).toFixed(1)}%</div>
                    </div>
                  </div>

                  <div className="rounded-xl bg-slate-950/80 p-3.5 border border-slate-800 text-xs text-slate-300 leading-relaxed">
                    <strong className="text-cyan-300">Empirical Research Insight: </strong>
                    {insightText}
                  </div>
                </div>
              );
            })()}

            {/* Performance Comparison Bar Chart */}
            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
              <h3 className="text-sm font-bold uppercase tracking-wider text-slate-200 mb-3">
                Multi-Model Empirical Accuracy &amp; Macro F1-Score Benchmark
              </h3>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={(results.comparison_table || [
                      { display_name: 'Classical KNN', accuracy: results.classical_knn.accuracy, f1_macro: results.classical_knn.f1_macro },
                      { display_name: 'Quantum KNN', accuracy: results.quantum_knn.accuracy, f1_macro: results.quantum_knn.f1_macro },
                    ]).map((m) => ({
                      name: (m.display_name || m.model_name || 'Model')
                        .replace('Adaptive Hybrid QKNN (AH-QKNN)', 'AH-QKNN')
                        .replace('Paper-aligned Hybrid Feature Map QKNN', 'Paper Hybrid')
                        .replace(' Feature Map', '')
                        .replace(' QKNN', '')
                        .replace(' (Scikit-Learn)', ''),
                      Accuracy: +((Number(m.accuracy) || 0) * 100).toFixed(1),
                      'Macro F1': +((Number(m.f1_macro ?? m.f1_score) || 0) * 100).toFixed(1),
                    }))}
                  >
                    <XAxis dataKey="name" stroke="#94A3B8" fontSize={11} />
                    <YAxis domain={[0, 100]} stroke="#94A3B8" fontSize={11} unit="%" />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#020617', borderColor: '#1E293B', borderRadius: '0.75rem' }}
                      formatter={(val) => [`${Number(val).toFixed(1)}%`, '']}
                    />
                    <Legend />
                    <Bar dataKey="Accuracy" fill="#10B981" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Macro F1" fill="#6366F1" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Interactive Model Deep-Dive & Circuit Inspection Tabs */}
            {(() => {
              const activeModelKey = (selectedDetailModel || 'adaptive').toLowerCase();
              let activeModelData = null;
              if (activeModelKey === 'classical' || activeModelKey.includes('classical')) {
                activeModelData = results.classical_knn;
              } else if (results.all_quantum_models?.[activeModelKey]) {
                activeModelData = results.all_quantum_models[activeModelKey];
              } else if (results.all_quantum_models?.['adaptive']) {
                activeModelData = results.all_quantum_models['adaptive'];
              } else if (results.all_quantum_models?.['hybrid']) {
                activeModelData = results.all_quantum_models['hybrid'];
              } else {
                activeModelData = results.quantum_knn;
              }

              return (
                <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-800 pb-3">
                    <div>
                      <h3 className="text-sm font-bold uppercase tracking-wider text-slate-200 flex items-center gap-2">
                        <Cpu className="h-4 w-4 text-cyan-400" />
                        Model Deep-Dive: Confusion Matrix &amp; Circuit Telemetry
                      </h3>
                      <p className="text-xs text-slate-400 mt-0.5">
                        Select a model below to inspect its confusion matrix error distribution and quantum circuit schematic.
                      </p>
                    </div>
                    <div className="flex flex-wrap gap-1.5 text-xs">
                      {[
                        { id: 'adaptive', label: 'Adaptive QKNN' },
                        { id: 'hybrid', label: 'Hybrid QKNN' },
                        { id: 'pauli', label: 'Pauli QKNN' },
                        { id: 'zz', label: 'ZZ QKNN' },
                        { id: 'z', label: 'Z QKNN' },
                        { id: 'classical', label: 'Classical KNN' },
                      ].map((tab) => (
                        <button
                          key={tab.id}
                          type="button"
                          onClick={() => setSelectedDetailModel(tab.id)}
                          className={`px-3 py-1.5 rounded-lg font-bold text-xs transition ${
                            selectedDetailModel === tab.id
                              ? 'bg-cyan-500 text-slate-950 shadow-md shadow-cyan-500/25'
                              : 'bg-slate-950 text-slate-400 hover:text-white border border-slate-800'
                          }`}
                        >
                          {tab.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  {activeModelData && (
                    <div className="space-y-4">
                      {/* Metric Ribbon */}
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                        <div className="rounded-xl border border-slate-800 bg-slate-950 p-3">
                          <span className="text-[10px] text-slate-400 block font-mono">Test Accuracy</span>
                          <strong className="text-base font-bold text-emerald-400">
                            {((Number(activeModelData.accuracy) || 0) * 100).toFixed(1)}%
                          </strong>
                        </div>
                        <div className="rounded-xl border border-slate-800 bg-slate-950 p-3">
                          <span className="text-[10px] text-slate-400 block font-mono">Macro F1-Score</span>
                          <strong className="text-base font-bold text-white">
                            {((Number(activeModelData.f1_macro ?? activeModelData.f1_score) || 0) * 100).toFixed(1)}%
                          </strong>
                        </div>
                        <div className="rounded-xl border border-slate-800 bg-slate-950 p-3">
                          <span className="text-[10px] text-slate-400 block font-mono">Precision / Recall</span>
                          <strong className="text-xs font-bold text-indigo-300 font-mono">
                            {((Number(activeModelData.precision_macro ?? activeModelData.precision) || 0) * 100).toFixed(1)}% / {((Number(activeModelData.recall_macro ?? activeModelData.recall) || 0) * 100).toFixed(1)}%
                          </strong>
                        </div>
                        <div className="rounded-xl border border-slate-800 bg-slate-950 p-3">
                          <span className="text-[10px] text-slate-400 block font-mono">Inference Time</span>
                          <strong className="text-xs font-bold text-amber-300 font-mono">
                            {activeModelData.inference_time_sec ?? activeModelData.prediction_time_sec ?? '--'}s
                          </strong>
                        </div>
                      </div>

                      {/* Confusion Matrix Display */}
                      {activeModelData.confusion_matrix && (
                        <div className="rounded-xl border border-slate-800 bg-slate-950 p-4">
                          {renderConfusionMatrix(activeModelData.confusion_matrix, results.classes)}
                        </div>
                      )}

                      {/* Quantum Circuit Architecture Telemetry */}
                      {activeModelKey !== 'classical' && (activeModelData.circuit_summary?.ascii_diagram || results.circuit_summary?.ascii_diagram) && (
                        <div className="rounded-xl border border-slate-800 bg-slate-950 p-4 space-y-2">
                          <div className="flex justify-between items-center border-b border-slate-800/80 pb-2">
                            <span className="text-[11px] font-bold text-cyan-400 font-mono flex items-center gap-1.5">
                              <Cpu className="h-3.5 w-3.5" /> PennyLane Circuit Schematic ({activeModelData.circuit_summary?.n_wires || results.qubits_used} Qubits &bull; {activeModelKey.toUpperCase()} Feature Map)
                            </span>
                            <span className="text-[10px] text-slate-400 font-mono">
                              {activeModelData.circuit_summary?.total_gates || results.circuit_summary?.total_gates} Total Gates &bull; {activeModelData.circuit_summary?.cnot_gates ?? results.circuit_summary?.cnot_gates ?? 0} CNOT Entanglers
                            </span>
                          </div>
                          <div className="overflow-x-auto rounded-lg bg-slate-900/90 p-3 border border-slate-800/80">
                            <pre className="font-mono text-xs text-cyan-300 leading-relaxed whitespace-pre">
                              {activeModelData.circuit_summary?.ascii_diagram || results.circuit_summary?.ascii_diagram}
                            </pre>
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              );
            })()}

            {/* Descriptive Evaluation: plain-English explanation of the dataset and the analysis */}
            {(() => {
              const evalCfg = results.evaluation_configuration || {};
              const adaptiveCfg = evalCfg.adaptive_selected_config || {};
              const isAdaptive = results.feature_map === 'adaptive';
              const qAcc = (results.quantum_knn?.accuracy ?? 0) * 100;
              const cAcc = (results.classical_knn?.accuracy ?? 0) * 100;
              const qF1 = (results.quantum_knn?.f1_macro ?? 0) * 100;
              const cF1 = (results.classical_knn?.f1_macro ?? 0) * 100;
              const trainRows = configInfo?.train_samples;
              const testRows = configInfo?.test_samples;
              const qCorrect = testRows ? Math.round((qAcc / 100) * testRows) : null;
              const cCorrect = testRows ? Math.round((cAcc / 100) * testRows) : null;
              const diff = qAcc - cAcc;
              const usedFeatures = results.selected_features || configInfo?.selected_feature_names || [];
              const origFeatureCount = configInfo?.original_feature_count ?? Math.max((overview?.total_columns || 1) - 1, usedFeatures.length);
              const encodedCols = configInfo?.categorical_features_encoded || [];
              const missing = overview?.missing_value_count ?? 0;
              const duplicates = overview?.duplicate_record_count ?? 0;
              const excluded = overview?.excluded_columns || [];
              const imbalance = configInfo?.imbalance_info || evalCfg.imbalance_info;
              const usedRows = configInfo?.total_samples;
              const sampled = usedRows && overview?.total_rows && usedRows < overview.total_rows;
              const testPct = Math.round((evalCfg.test_size ?? testSize) * 100);
              const scaleText = (configInfo?.scale_method || scaleMethod) === 'minmax'
                ? 'Min-Max scaling (every column squeezed into the same range, -1 to 1)'
                : 'Standard scaling (every column shifted to an average of 0 and a spread of 1)';
              const voteText = { uniform: 'every neighbour gets an equal vote', fidelity: 'neighbours with higher fidelity get a bigger vote', inverse_distance: 'closer neighbours get a bigger vote' };
              const selectionText = {
                f_classif: 'the ANOVA F-test, which scores how well each feature on its own separates the classes',
                mutual_info: 'mutual information, which scores how much each feature tells us about the class',
                pca: 'PCA, which combines the original features into a smaller number of new summary features',
              }[featureSelectionMethod] || 'a feature-scoring method';
              const mapText = {
                z: 'Z map: each feature rotates its own qubit; the qubits do not interact',
                zz: 'ZZ map: features rotate the qubits, then neighbouring qubits interact (entanglement), so pairs of features are combined',
                pauli: 'Pauli map: each feature rotates its qubit around the X, Y and Z axes, then neighbouring qubits are linked',
                hybrid: 'Hybrid map: the Z, ZZ and Pauli steps applied one after another',
                paper_hybrid: 'Paper Hybrid map: the exact Z → ZZ → Pauli chain from the reference IEEE paper',
              };
              const chosenMap = (isAdaptive ? adaptiveCfg.feature_map : results.feature_map) || 'hybrid';
              const qK = isAdaptive ? (adaptiveCfg.k ?? results.quantum_knn?.k) : (results.quantum_knn?.k ?? results.k);
              const Step = ({ n, title, children }) => (
                <div className="flex gap-3">
                  <div className="flex-shrink-0 h-6 w-6 rounded-full bg-emerald-500/20 border border-emerald-500/40 text-emerald-300 text-[11px] font-bold flex items-center justify-center">{n}</div>
                  <div className="space-y-1">
                    <p className="font-bold text-white">{title}</p>
                    <div className="text-slate-300">{children}</div>
                  </div>
                </div>
              );

              return (
                <div className="rounded-2xl border border-emerald-500/30 bg-gradient-to-r from-slate-900 via-slate-900/90 to-slate-900 p-6 space-y-5">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-800 pb-3">
                    <h4 className="text-xs font-bold uppercase tracking-wider text-emerald-400 flex items-center gap-2">
                      <CheckCircle2 className="h-4 w-4" /> Descriptive Evaluation: How this Dataset was Analyzed (in simple words)
                    </h4>
                    <span className={`text-[11px] font-bold px-2.5 py-0.5 rounded-full ${accuracyDelta >= 0 ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30' : 'bg-amber-500/20 text-amber-300 border border-amber-500/30'}`}>
                      {higherModel.includes('Tie')
                        ? higherModel
                        : `${higherModel} Leads (${accuracyDelta >= 0 ? `+${accuracyDelta.toFixed(1)}%` : `${accuracyDelta.toFixed(1)}%`})`}
                    </span>
                  </div>

                  {/* Part 1: The dataset */}
                  <div className="space-y-2 text-xs leading-relaxed">
                    <p className="text-[11px] font-bold uppercase tracking-wider text-cyan-400">1. About this dataset</p>
                    <p className="text-slate-300">
                      The file <strong className="text-white">{overview?.filename || datasetId}</strong> comes from the area of{' '}
                      <strong className="text-white">{dsContext.domain}</strong>. Each row is one example, and the goal is to predict the column{' '}
                      <strong className="text-cyan-300">{results.target_column}</strong>, which has{' '}
                      <strong className="text-white">{results.classes.length} possible answers (classes)</strong>.
                    </p>
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                      {[
                        ['Total rows', overview?.total_rows ?? '--'],
                        ['Rows used', usedRows ?? '--'],
                        ['Input columns', origFeatureCount],
                        ['Classes', results.classes.length],
                        ['Missing values', missing],
                        ['Duplicate rows', duplicates],
                        ['Rows to learn from', trainRows ?? '--'],
                        ['Rows held back to test', testRows ?? '--'],
                      ].map(([label, value]) => (
                        <div key={label} className="rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2">
                          <p className="text-[10px] uppercase tracking-wider text-slate-500">{label}</p>
                          <p className="text-sm font-bold text-white font-mono">{value}</p>
                        </div>
                      ))}
                    </div>
                    {dsContext.classBreakdown?.length > 0 && (
                      <p className="text-slate-300">
                        <strong className="text-white">How many rows each class has:</strong>{' '}
                        {dsContext.classBreakdown.map((c) => `${c.className} = ${c.count}${c.pct ? ` (${c.pct})` : ''}`).join(', ')}.{' '}
                        {imbalance?.is_imbalanced
                          ? `The classes are not balanced (the largest class "${imbalance.majority_class}" has about ${Number(imbalance.imbalance_ratio).toFixed(1)}× more rows than the smallest "${imbalance.minority_class}"), so accuracy alone can look better than it really is; that is why the F1-score is also shown.`
                          : 'The classes are reasonably balanced, so accuracy is a fair way to judge the models.'}
                      </p>
                    )}
                    <p className="text-slate-300">
                      <strong className="text-white">Columns used for prediction:</strong>{' '}
                      {usedFeatures.length > 0 ? usedFeatures.join(', ') : '--'}
                      {usedFeatures.length < origFeatureCount ? ` (${usedFeatures.length} of the ${origFeatureCount} input columns).` : '.'}
                      {excluded.length > 0 && ` The column(s) ${excluded.join(', ')} were left out because they were empty or unusable.`}
                      {sampled && ` To keep the quantum simulation fast, a sample of ${usedRows} rows out of ${overview.total_rows} was used, keeping the same class proportions.`}
                    </p>
                  </div>

                  {/* Part 2: Step-by-step method */}
                  <div className="space-y-3 text-xs leading-relaxed">
                    <p className="text-[11px] font-bold uppercase tracking-wider text-cyan-400">2. How the analysis was done, step by step</p>
                    <Step n={1} title="Cleaning the data">
                      {encodedCols.length > 0
                        ? `Text columns (${encodedCols.join(', ')}) were turned into numbers, because both models can only work with numbers. `
                        : 'All input columns were already numbers. '}
                      {missing > 0 ? `The ${missing} missing values were filled in (numbers with a typical value from the training rows, text with the most common value). ` : 'There were no missing values to fix. '}
                      Then every column was put on the same scale using {scaleText}. This stops a column with big numbers (like income) from drowning out a column with small numbers (like pH).
                      The scaling was learned from the training rows only, so the test rows stayed completely unseen.
                    </Step>
                    <Step n={2} title="Choosing the most useful columns">
                      The quantum circuit uses one qubit per column, and simulating many qubits is slow. So the{' '}
                      <strong className="text-white">{usedFeatures.length} most useful columns</strong> were picked using {selectionText}.
                      These {usedFeatures.length} columns become <strong className="text-white">{results.qubits_used} qubits</strong>.
                    </Step>
                    <Step n={3} title="Splitting into learning and testing rows">
                      The data was split into <strong className="text-white">{trainRows ?? '--'} rows for learning</strong> and{' '}
                      <strong className="text-white">{testRows ?? '--'} rows for testing</strong> ({testPct}% held back). The split keeps the same
                      class proportions in both parts (stratified). The test rows are never shown to the models while they learn; they are only used
                      at the end to check how well each model works on new data.
                    </Step>
                    <Step n={4} title="Classical KNN (the normal model)">
                      KNN means “K-Nearest Neighbours”. To predict a test row, it finds the{' '}
                      <strong className="text-white">{results.k} most similar rows</strong> in the learning data using normal straight-line
                      (Euclidean) distance, and those neighbours vote on the answer. This is the standard model from scikit-learn, used as the baseline.
                    </Step>
                    <Step n={5} title="Quantum KNN (the quantum model)">
                      It works the same way, but similarity is measured differently. Each row's values are turned into rotation angles{' '}
                      (<code className="text-cyan-300 bg-slate-950 px-1 rounded font-mono">θ = 2·arctan(x)</code>) and fed into a quantum circuit
                      (simulated with PennyLane), which turns the row into a <strong className="text-white">quantum state</strong>. Two rows are
                      “close” if their quantum states overlap a lot. This overlap is called <strong className="text-white">fidelity</strong>: 1 means
                      identical, 0 means completely different. The <strong className="text-white">{qK} rows</strong> with the highest fidelity then vote.
                      <br />
                      Circuit used: <strong className="text-cyan-300">{mapText[chosenMap] || chosenMap.toUpperCase()}</strong>.
                      {isAdaptive && (
                        <> Because <strong className="text-white">Adaptive</strong> mode was selected, the system tried several circuits
                        (Z, ZZ, Pauli, Hybrid), several values of K and several rotation strengths, testing each with 3-fold cross-validation on the
                        <strong className="text-white"> learning rows only</strong>, and kept the best one: circuit{' '}
                        <strong className="text-white">{(adaptiveCfg.feature_map || '--').toUpperCase()}</strong>, K ={' '}
                        <strong className="text-white">{adaptiveCfg.k ?? '--'}</strong>, rotation strength{' '}
                        <strong className="text-white">{adaptiveCfg.gamma ?? '--'}</strong>
                        {adaptiveCfg.weighting_scheme ? <>, and voting where <strong className="text-white">{voteText[adaptiveCfg.weighting_scheme] || adaptiveCfg.weighting_scheme}</strong></> : null}.</>
                      )}
                    </Step>
                    <Step n={6} title="Scoring both models">
                      Both models predicted the same {testRows ?? '--'} test rows. <strong className="text-white">Accuracy</strong> is the percentage
                      they got right. <strong className="text-white">F1-score</strong> also checks that every class is predicted well, not only the
                      biggest one.
                    </Step>
                  </div>

                  {/* Part 3: Results in plain words */}
                  <div className="space-y-2 text-xs leading-relaxed">
                    <p className="text-[11px] font-bold uppercase tracking-wider text-cyan-400">3. What the results mean</p>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                      <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/5 px-3 py-2">
                        <p className="text-[10px] uppercase tracking-wider text-emerald-400">Quantum KNN</p>
                        <p className="text-white"><strong className="text-lg font-mono">{qAcc.toFixed(1)}%</strong> accuracy · F1 {qF1.toFixed(1)}%</p>
                        {qCorrect !== null && <p className="text-slate-400">≈ {qCorrect} of {testRows} test rows correct</p>}
                      </div>
                      <div className="rounded-lg border border-indigo-500/30 bg-indigo-500/5 px-3 py-2">
                        <p className="text-[10px] uppercase tracking-wider text-indigo-400">Classical KNN</p>
                        <p className="text-white"><strong className="text-lg font-mono">{cAcc.toFixed(1)}%</strong> accuracy · F1 {cF1.toFixed(1)}%</p>
                        {cCorrect !== null && <p className="text-slate-400">≈ {cCorrect} of {testRows} test rows correct</p>}
                      </div>
                    </div>
                    <p className="text-slate-300">
                      {Math.abs(diff) < 0.05
                        ? 'Both models scored the same on this dataset: measuring similarity with quantum states worked just as well as normal distance.'
                        : diff > 0
                        ? `Quantum KNN scored ${diff.toFixed(1)} percentage points higher than classical KNN on this dataset. For this data, comparing rows through quantum-state overlap found better neighbours than straight-line distance.`
                        : `Classical KNN scored ${Math.abs(diff).toFixed(1)} percentage points higher on this dataset. For this data, normal straight-line distance found better neighbours than quantum-state overlap.`}
                      {testRows && testRows < 100 && ` Keep in mind the test set is small (${testRows} rows), so one row changes accuracy by about ${(100 / testRows).toFixed(1)} percentage points; small differences can be due to which rows ended up in the test set.`}
                    </p>
                    <p className="text-slate-400">
                      Note: the quantum circuits run on a simulator (PennyLane <code className="font-mono">default.qubit</code>), which computes the
                      exact quantum states on a normal computer. Results can differ from dataset to dataset; neither model is guaranteed to win every time.
                    </p>
                  </div>
                </div>
              );
            })()}

            <div className="flex justify-between items-center pt-2">
              <button
                onClick={() => setCurrentStep(4)}
                className="flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-900 px-4 py-2.5 text-xs font-bold text-slate-300 hover:text-white"
              >
                <ArrowLeft className="h-4 w-4" /> Change Training Hyperparameters
              </button>
              <div className="flex gap-3">
                <button
                  onClick={() => setCurrentStep(6)}
                  className="flex items-center gap-2 rounded-xl bg-cyan-500 px-5 py-2.5 text-xs font-bold text-slate-950 shadow-lg shadow-cyan-500/25 hover:bg-cyan-400 transition"
                >
                  Go to Live Prediction <ArrowRight className="h-4 w-4" />
                </button>
                <button
                  onClick={() => setCurrentStep(7)}
                  className="flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-xs font-bold text-white shadow-lg shadow-indigo-600/25 hover:bg-indigo-500 transition"
                >
                  <Download className="h-4 w-4" /> Download PDF Report
                </button>
              </div>
            </div>
          </div>
        );
      })()}

      {/* ========================================================= */}
      {/* STEP 6: LIVE PREDICTION (MANUAL & BATCH CSV)              */}
      {/* ========================================================= */}
      {currentStep === 6 && configInfo && (
        <div className="space-y-6">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 space-y-5">
            <div>
              <span className="text-[10px] font-bold uppercase tracking-wider text-cyan-400 font-mono">
                Real-Time Inference Interface
              </span>
              <h3 className="text-lg font-black text-white mt-1">Classify New Custom Instances</h3>
              <p className="text-xs text-slate-300 mt-1">
                Enter values for the selected feature columns ({configInfo.selected_feature_names.join(', ')}). The system scales them and computes quantum state overlap fidelities against training samples without retraining.
              </p>
            </div>

            {/* Inference Architecture Selector Pill Bar */}
            <div className="rounded-xl border border-slate-800 bg-slate-950 p-4 space-y-2">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-1">
                <span className="text-xs font-bold text-slate-200">Select Inference Model Architecture</span>
                <span className="text-[10px] text-cyan-400 font-mono">Instant live inference &bull; Statevectors cached in session</span>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-6 gap-2 pt-1">
                {[
                  { id: 'adaptive', label: 'Adaptive QKNN', badge: 'CV-Optimized', icon: Sparkles },
                  { id: 'hybrid', label: 'Hybrid QKNN', badge: 'Z+ZZ+Pauli', icon: Sparkles },
                  { id: 'pauli', label: 'Pauli QKNN', badge: '3-Axis Rot', icon: Cpu },
                  { id: 'zz', label: 'ZZ QKNN', badge: 'Entangled', icon: Cpu },
                  { id: 'z', label: 'Z QKNN', badge: 'Product State', icon: Cpu },
                  { id: 'classical', label: 'Classical KNN', badge: 'Euclidean', icon: BarChart2 },
                ].map((m) => {
                  const Icon = m.icon;
                  const isSelected = selectedPredictionModel === m.id;
                  return (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => setSelectedPredictionModel(m.id)}
                      className={`flex flex-col items-center justify-center p-2.5 rounded-lg border text-xs font-bold transition cursor-pointer ${
                        isSelected
                          ? 'border-cyan-400 bg-cyan-950/60 text-cyan-300 shadow-md shadow-cyan-500/20'
                          : 'border-slate-800 bg-slate-900/80 text-slate-400 hover:text-slate-200 hover:bg-slate-850'
                      }`}
                    >
                      <div className="flex items-center gap-1.5">
                        <Icon className="h-3.5 w-3.5" />
                        <span>{m.label}</span>
                      </div>
                      <span className="text-[9px] font-mono text-slate-500 mt-0.5">{m.badge}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Input Feature Fields */}
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {configInfo.selected_feature_names.map((feat) => {
                const stats = profile?.descriptive_statistics?.[feat] || { min: 0, max: 10, median: 5 };
                const defaultVal = typeof stats.median === 'number' ? stats.median : (typeof stats.mean === 'number' ? stats.mean : 0);
                const currentVal = manualFeatures[feat] !== undefined && manualFeatures[feat] !== null ? manualFeatures[feat] : defaultVal;
                const minVal = typeof stats.min === 'number' ? stats.min : 0;
                const maxVal = typeof stats.max === 'number' ? stats.max : (minVal + 10);
                const stepVal = (maxVal - minVal) / 100 || 0.1;

                return (
                  <div key={feat} className="rounded-xl bg-slate-950 p-3.5 border border-slate-800">
                    <div className="flex justify-between items-center text-xs mb-2">
                      <span className="font-bold text-slate-200 capitalize">{feat.replace(/_/g, ' ')}</span>
                      <input
                        type="number"
                        step="0.1"
                        value={currentVal}
                        onChange={(e) =>
                          setManualFeatures({ ...manualFeatures, [feat]: parseFloat(e.target.value) || 0 })
                        }
                        className="w-16 rounded-md bg-slate-900 border border-slate-700 px-1.5 py-0.5 text-right font-mono text-xs font-bold text-cyan-400 focus:outline-none"
                      />
                    </div>
                    <input
                      type="range"
                      min={minVal}
                      max={maxVal}
                      step={stepVal}
                      value={currentVal}
                      onChange={(e) =>
                        setManualFeatures({ ...manualFeatures, [feat]: parseFloat(e.target.value) || 0 })
                      }
                      className="w-full accent-cyan-400 cursor-pointer"
                    />
                  </div>
                );
              })}
            </div>

            <div className="flex justify-center pt-2">
              <button
                onClick={() => handlePredict(selectedPredictionModel)}
                disabled={loading}
                className="flex items-center gap-2 rounded-xl bg-gradient-to-r from-emerald-500 to-cyan-500 px-8 py-3 text-xs font-black text-slate-950 shadow-xl shadow-cyan-500/25 hover:from-emerald-400 hover:to-cyan-400 transition"
              >
                {loading ? <RefreshCw className="h-4 w-4 animate-spin" /> : <PlayCircle className="h-4 w-4" />}
                Run Live Prediction with {selectedPredictionModel.toUpperCase()}
              </button>
            </div>

            {/* Prediction Output */}
            {prediction && (
              <div className="rounded-2xl border border-cyan-500/40 bg-gradient-to-br from-slate-900 via-cyan-950/20 to-slate-900 p-6 space-y-4">
                <div className="flex justify-between items-center border-b border-slate-800 pb-3">
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Predicted Class</span>
                      <span className="rounded bg-cyan-950 px-2 py-0.5 text-[9px] font-mono font-bold text-cyan-300 border border-cyan-800/40 uppercase">
                        Model: {prediction.model_type || selectedPredictionModel}
                      </span>
                    </div>
                    <h3 className="text-2xl font-black text-emerald-400 mt-0.5 capitalize">
                      {prediction.predicted_class || prediction.quantum_predicted_class}
                    </h3>
                  </div>
                  <div className="text-right">
                    <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 block">
                      {prediction.score_label || 'Weighted Voting Score'}
                    </span>
                    <span className="text-base font-mono font-bold text-cyan-400 block">
                      {((prediction.weighted_voting_score ?? prediction.confidence) * 100).toFixed(1)}% Agreement
                    </span>
                    <span className={`text-[11px] font-semibold ${prediction.agreement ? 'text-emerald-400' : 'text-amber-400'}`}>
                      {prediction.agreement ? '✓ Quantum & Classical Agree' : `Classical: ${prediction.classical_predicted_class}`}
                    </span>
                  </div>
                </div>

                <p className="text-xs text-slate-300 font-medium">
                  {prediction.explanation}
                </p>

                {/* Nearest Neighbors Table */}
                {prediction.nearest_neighbors?.length > 0 && (
                  <div className="overflow-x-auto pt-2">
                    <table className="w-full text-left text-xs">
                      <thead>
                        <tr className="border-b border-slate-800 text-[11px] font-bold uppercase text-slate-400 font-mono">
                          <th className="py-2 px-3">Rank</th>
                          <th className="py-2 px-3">Train Index</th>
                          <th className="py-2 px-3">Class</th>
                          <th className="py-2 px-3">State Fidelity (F)</th>
                          <th className="py-2 px-3">Distance (1 - F / Euclidean)</th>
                          <th className="py-2 px-3">Voting Influence</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60 font-mono">
                        {prediction.nearest_neighbors.map((n) => (
                          <tr key={n.rank} className="hover:bg-slate-850/50">
                            <td className="py-2.5 px-3 font-bold text-cyan-400">#{n.rank}</td>
                            <td className="py-2.5 px-3 text-slate-300">Index {n.train_index}</td>
                            <td className="py-2.5 px-3 text-white font-sans font-bold capitalize">{n.class_label}</td>
                            <td className="py-2.5 px-3 font-bold text-emerald-400">
                              {n.fidelity !== null && n.fidelity !== undefined ? `${(n.fidelity * 100).toFixed(2)}%` : '-- (Euclidean)'}
                            </td>
                            <td className="py-2.5 px-3 text-amber-400">{n.quantum_distance ?? '--'}</td>
                            <td className="py-2.5 px-3 text-indigo-300">
                              {n.voting_weight ? `${(n.voting_weight * 100).toFixed(1)}%` : '--'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {/* ========================================================= */}
      {/* STEP 7: PRE-DOWNLOAD DATASET ANALYSIS & RESEARCH REPORT   */}
      {/* ========================================================= */}
      {currentStep === 7 && datasetId && (
        <div className="space-y-6">
          {/* Header Card */}
          <div className="rounded-2xl border border-cyan-500/30 bg-gradient-to-r from-slate-900 via-indigo-950/40 to-slate-900 p-6 shadow-xl">
            <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
              <div>
                <span className="inline-flex items-center gap-1.5 rounded-full bg-cyan-500/20 px-3 py-1 text-[10px] font-bold uppercase tracking-wider text-cyan-300 border border-cyan-500/30">
                  <FileText className="h-3.5 w-3.5" /> Executive Research Dossier
                </span>
                <h3 className="text-xl font-black text-white mt-2 flex items-center gap-2">
                  Dataset Analysis Summary & Benchmark Report
                </h3>
                <p className="text-xs text-slate-300 mt-1">
                  Complete technical profile and quantum empirical benchmark results for <strong className="text-cyan-400 font-mono">{overview?.filename || datasetId}</strong>.
                </p>
              </div>

              {/* Direct Download Action Button */}
              <div className="flex flex-col items-end gap-1.5 flex-shrink-0">
                <button
                  onClick={handleDownloadReport}
                  disabled={downloadingReport}
                  className="inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-indigo-600 px-6 py-3.5 text-xs font-black text-white shadow-xl shadow-cyan-500/25 hover:from-cyan-400 hover:to-indigo-500 transition cursor-pointer disabled:opacity-60"
                >
                  {downloadingReport ? (
                    <>
                      <RefreshCw className="h-4 w-4 animate-spin" />
                      <span>Generating PDF...</span>
                    </>
                  ) : (
                    <>
                      <Download className="h-4 w-4" />
                      <span>Download Official PDF Report</span>
                    </>
                  )}
                </button>
                <a
                  href={api.getReportDownloadUrl(datasetId)}
                  download={`quantum_knn_research_report_${datasetId}.pdf`}
                  className="text-[11px] text-cyan-400/90 hover:text-cyan-300 underline font-mono inline-flex items-center gap-1 transition"
                >
                  <Download className="h-3 w-3" /> Direct Mirror Link
                </a>
              </div>
            </div>
          </div>

          {/* Section 1: Ingested Dataset Properties & Statistical Profiling */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-4">
            <div className="flex items-center gap-2 text-sm font-bold text-white border-b border-slate-800 pb-3">
              <Database className="h-4 w-4 text-cyan-400" />
              <span>1. Dataset Architecture & Quality Health</span>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
              <div className="rounded-xl border border-slate-800 bg-slate-950 p-4">
                <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 font-mono">Dataset Name</span>
                <div className="text-sm font-black text-white mt-1 truncate">{overview?.filename || datasetId}</div>
                <div className="text-[11px] text-cyan-400 font-mono mt-0.5">{overview?.memory_usage_mb ?? '--'} MB In-Memory</div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-950 p-4">
                <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 font-mono">Dimensions</span>
                <div className="text-sm font-black text-white mt-1">{overview?.total_rows ?? '--'} Rows</div>
                <div className="text-[11px] text-slate-400 font-mono mt-0.5">{overview?.total_columns ?? '--'} Total Features</div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-950 p-4">
                <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 font-mono">Data Quality</span>
                <div className="text-sm font-black text-emerald-400 mt-1">
                  {overview?.missing_value_count === 0 ? '✓ Zero Missing' : `${overview?.missing_value_count} Missing`}
                </div>
                <div className="text-[11px] text-slate-400 font-mono mt-0.5">{overview?.duplicate_record_count ?? 0} Duplicates Handled</div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-950 p-4">
                <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 font-mono">Target Task</span>
                <div className="text-sm font-black text-cyan-300 mt-1 capitalize">
                  {profile?.task_identification?.subtype || profile?.task_identification?.task_type || 'Supervised Classification'}
                </div>
                <div className="text-[11px] text-indigo-300 font-mono mt-0.5">Target: {configInfo?.target_column || profile?.recommended_target}</div>
              </div>
            </div>

            {/* Target Class Distribution */}
            {profile?.target_distribution && (
              <div className="rounded-xl border border-slate-800/80 bg-slate-950/60 p-4">
                <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 font-mono block mb-2">
                  Target Class Balance & Frequency
                </span>
                <div className="flex flex-wrap gap-2">
                  {Object.entries(profile.target_distribution).map(([cls, cnt]) => (
                    <span key={cls} className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-500/10 border border-indigo-500/30 px-3 py-1.5 text-xs text-indigo-300 font-medium">
                      <strong className="text-white capitalize">{cls}:</strong> {cnt} samples ({((cnt / (overview?.total_rows || 1)) * 100).toFixed(1)}%)
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Section 2: Mathematical Preprocessing & Quantum Qubit Mapping */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-4">
            <div className="flex items-center gap-2 text-sm font-bold text-white border-b border-slate-800 pb-3">
              <Sliders className="h-4 w-4 text-cyan-400" />
              <span>2. Mathematical Preprocessing & Qubit Dimension Mapping</span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div className="rounded-xl border border-slate-800 bg-slate-950 p-4 space-y-1">
                <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 font-mono">Train / Test Split</span>
                <div className="text-sm font-bold text-white">
                  {configInfo?.train_samples ?? '--'} Train / {configInfo?.test_samples ?? '--'} Test
                </div>
                <p className="text-[11px] text-slate-400">Stratified split with zero data leakage (scalers fit only on training data).</p>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-950 p-4 space-y-1">
                <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 font-mono">Feature Selection & Qubits</span>
                <div className="text-sm font-bold text-cyan-300">
                  {configInfo?.qubit_count ?? '--'} Qubits ({configInfo?.selected_feature_count} features selected)
                </div>
                <div className="text-[11px] text-slate-400 truncate">
                  Features: {configInfo?.selected_feature_names?.join(', ') || 'Auto-selected'}
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-950 p-4 space-y-1">
                <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400 font-mono">Quantum Rotation Mapping</span>
                <div className="text-sm font-bold text-indigo-300 font-mono">θ = 2 · arctan(x) ∈ [-π, π]</div>
                <p className="text-[11px] text-slate-400">Maps normalized feature values directly to Pauli rotation gate angles.</p>
              </div>
            </div>
          </div>

          {/* Section 3: Empirical Model Performance Comparison */}
          {results && (
            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-800 pb-3">
                <div className="flex items-center gap-2 text-sm font-bold text-white">
                  <GitCompare className="h-4 w-4 text-cyan-400" />
                  <span>3. Empirical Benchmark: Multi-Model Comparative Evaluation</span>
                </div>
                <div className="flex items-center gap-2 text-xs">
                  {results.best_model && (
                    <span className="text-xs font-bold text-amber-400 bg-amber-500/10 border border-amber-500/20 px-3 py-1 rounded-full">
                      Leading: {results.best_model}
                    </span>
                  )}
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-[11px] font-bold uppercase text-slate-400 font-mono">
                      <th className="py-2.5 px-3">Model Architecture</th>
                      <th className="py-2.5 px-3">Paradigm</th>
                      <th className="py-2.5 px-3">Test Accuracy</th>
                      <th className="py-2.5 px-3">Macro Precision</th>
                      <th className="py-2.5 px-3">Macro Recall</th>
                      <th className="py-2.5 px-3">Macro F1</th>
                      <th className="py-2.5 px-3">Latency</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60 font-mono">
                    {(results.comparison_table || []).map((m, idx) => {
                      const isQuantum = m.paradigm === 'Quantum' || m.is_quantum;
                      const accuracyVal = Number(m.accuracy) || 0;
                      const precisionVal = Number(m.precision_macro ?? m.precision) || 0;
                      const recallVal = Number(m.recall_macro ?? m.recall) || 0;
                      const f1Val = Number(m.f1_macro ?? m.f1_score) || 0;
                      const latencyVal = m.latency_sec ?? m.inference_time_sec ?? m.total_time_sec ?? '--';

                      return (
                        <tr key={idx} className="hover:bg-slate-850/50">
                          <td className="py-2.5 px-3 font-sans font-bold text-white flex items-center gap-1.5">
                            {isQuantum ? <Cpu className="h-3.5 w-3.5 text-cyan-400" /> : <BarChart2 className="h-3.5 w-3.5 text-indigo-400" />}
                            <span>{m.display_name || m.model_name}</span>
                          </td>
                          <td className="py-2.5 px-3">
                            <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${isQuantum ? 'bg-cyan-950/80 text-cyan-300 border border-cyan-800/40' : 'bg-indigo-950/80 text-indigo-300 border border-indigo-800/40'}`}>
                              {m.paradigm || (isQuantum ? 'Quantum' : 'Classical')}
                            </span>
                          </td>
                          <td className="py-2.5 px-3 font-bold text-emerald-400">{(accuracyVal * 100).toFixed(2)}%</td>
                          <td className="py-2.5 px-3 text-slate-300">{(precisionVal * 100).toFixed(2)}%</td>
                          <td className="py-2.5 px-3 text-slate-300">{(recallVal * 100).toFixed(2)}%</td>
                          <td className="py-2.5 px-3 font-bold text-white">{(f1Val * 100).toFixed(2)}%</td>
                          <td className="py-2.5 px-3 text-slate-400 font-mono">{latencyVal}s</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {/* Quantum Circuit Architecture Telemetry */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2">
                <div className="rounded-xl border border-slate-800 bg-slate-950 p-3">
                  <span className="text-[10px] font-bold uppercase text-slate-400 block font-mono">Feature Map</span>
                  <span className="text-xs font-black text-cyan-300 capitalize mt-1 block">
                    {results.circuit_summary?.feature_map || 'Hybrid Map'}
                  </span>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-950 p-3">
                  <span className="text-[10px] font-bold uppercase text-slate-400 block font-mono">Total Quantum Gates</span>
                  <span className="text-xs font-black text-white mt-1 block">
                    {results.circuit_summary?.total_gates ?? '--'} Gates
                  </span>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-950 p-3">
                  <span className="text-[10px] font-bold uppercase text-slate-400 block font-mono">CNOT Entanglement</span>
                  <span className="text-xs font-black text-indigo-300 mt-1 block">
                    {results.circuit_summary?.cnot_gates ?? 0} 2-Qubit Entanglers
                  </span>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-950 p-3">
                  <span className="text-[10px] font-bold uppercase text-slate-400 block font-mono">Quantum Simulator</span>
                  <span className="text-xs font-black text-emerald-400 mt-1 block">default.qubit Active</span>
                </div>
              </div>
            </div>
          )}

          {/* Section 4: Academic Takeaways for Guide / Viva Presentation */}
          <div className="rounded-2xl border border-indigo-500/30 bg-gradient-to-r from-slate-900 via-indigo-950/20 to-slate-900 p-6 space-y-3">
            <h4 className="text-xs font-bold uppercase tracking-wider text-cyan-300 flex items-center gap-2">
              <CheckCircle2 className="h-4 w-4 text-cyan-400" /> Key Research Findings to Present to Your Project Guide
            </h4>
            <ul className="space-y-2 text-xs text-slate-300 leading-relaxed list-disc list-inside">
              <li>
                <strong>Quantum Feature Encoding:</strong> Tabular features were successfully mapped into multi-qubit superposition and entangled states using parameterized Pauli rotations and CNOT ladder entanglement.
              </li>
              <li>
                <strong>Fidelity-Based Distance Metric:</strong> Nearest neighbors were selected using genuine quantum state overlap fidelity <span className="font-mono text-cyan-300">F = |⟨ψ|ϕ⟩|²</span>, replacing traditional Euclidean distance.
              </li>
              <li>
                <strong>Empirical Performance:</strong> Quantum KNN achieved <strong>{results ? (results.quantum_knn.accuracy * 100).toFixed(1) + '%' : '--'}</strong> accuracy compared to <strong>{results ? (results.classical_knn.accuracy * 100).toFixed(1) + '%' : '--'}</strong> by Classical KNN on an identical stratified test partition.
              </li>
              <li>
                <strong>Hardware Reality Disclosure:</strong> The simulation was executed on PennyLane's <code>default.qubit</code> statevector simulator. Physical QPU deployment on NISQ hardware would compute state overlap directly via quantum swap tests without classical matrix simulation overhead.
              </li>
            </ul>
          </div>

          {/* Bottom Callout & Download Button */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/80 p-8 text-center space-y-4">
            <Download className="h-10 w-10 text-cyan-400 mx-auto animate-bounce" />
            <h3 className="text-lg font-black text-white">Ready to Export Official Research Report?</h3>
            <p className="text-xs text-slate-300 max-w-lg mx-auto leading-relaxed">
              Click below to download the complete PDF report generated by ReportLab, incorporating all of the above tables, descriptive distributions, and quantum circuit diagrams for your viva documentation.
            </p>

            <div className="pt-2 flex flex-col items-center gap-2">
              <button
                onClick={handleDownloadReport}
                disabled={downloadingReport}
                className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-indigo-600 px-8 py-3.5 text-xs font-black text-white shadow-xl shadow-cyan-500/25 hover:from-cyan-400 hover:to-indigo-500 transition cursor-pointer disabled:opacity-60"
              >
                {downloadingReport ? (
                  <>
                    <RefreshCw className="h-4 w-4 animate-spin" />
                    <span>Generating & Downloading Report...</span>
                  </>
                ) : (
                  <>
                    <Download className="h-4 w-4" />
                    <span>Download Official PDF Research Report</span>
                  </>
                )}
              </button>
              <a
                href={api.getReportDownloadUrl(datasetId)}
                download={`quantum_knn_research_report_${datasetId}.pdf`}
                className="text-[11px] text-cyan-400/90 hover:text-cyan-300 underline font-mono inline-flex items-center gap-1 transition"
              >
                <Download className="h-3 w-3" /> Direct Mirror Download Link
              </a>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
