import os
import pandas as pd
from backend.services.dataset_service import DatasetService
from backend.preprocessing.data_preprocessor import DataPreprocessor
from backend.services.training_service import TrainingService
from backend.reports.pdf_generator import ReportGenerator

def main():
    df = pd.read_csv('Crop_recommendation.csv')
    print('1. Loaded Crop_recommendation.csv with shape:', df.shape)

    overview = DatasetService.store_dataset('e2e_crop', df, 'Crop_recommendation.csv')
    print('2. Excluded columns:', [e['column_name'] for e in overview['excluded_columns']])
    assert len(overview['excluded_columns']) == 2

    profile = DatasetService.generate_profile('e2e_crop')
    print('3. Class balance status:', profile['class_balance_status'])
    assert profile['class_balance_status'] == 'Balanced Dataset: All 22 classes contain 100 samples each.'

    config = DataPreprocessor.configure_and_preprocess(
        dataset_id='e2e_crop',
        target_column='label',
        test_size=0.20,
        max_features=4,
        sample_size=200,
        random_state=42
    )
    print('4. Preprocessed shape:', config['processed_shape'], '| Tier:', config['sampling_info']['tier_name'])

    train_res = TrainingService.train_and_evaluate('e2e_crop', k=3, feature_map='hybrid')
    print('5. Trained 5 models. Best overall:', train_res['best_model'], '| Best quantum:', train_res['best_quantum_map'])
    for m in train_res['comparison_table']:
        print(f"   - {m['model_name']}: Accuracy = {m['accuracy']*100:.2f}%, F1 = {m['f1_score']*100:.2f}%")

    pred = TrainingService.predict_single('e2e_crop', {'Nitrogen': 80, 'phosphorus': 40, 'potassium': 40, 'temperature': 25, 'humidity': 80, 'ph': 6.5, 'rainfall': 200})
    print(f"6. Live Prediction: {pred['predicted_class']} | {pred['score_label']}: {pred['weighted_voting_score']*100:.1f}%")

    pdf_path = ReportGenerator.generate_pdf_report('e2e_crop')
    print(f"7. Generated PDF report: {pdf_path} (Size: {os.path.getsize(pdf_path)} bytes)")
    print('ALL 7 E2E STEPS SUCCEEDED PERFECTLY!')

if __name__ == '__main__':
    main()
