# Service-Life-Prediction---Sustainability-Analysis-for-Concrete-Bridges-
ML pipeline predicting concrete bridge service life from 500 physics-informed records. Compared Random Forest, XGBoost &amp; Gradient Boosting (best: R²=0.90, MAE=10.7yrs), used SHAP for interpretability, and integrated predictions into LCA/LCC for sustainability-optimized design decisions.
# 🌉 ML-Based Service Life Prediction & Sustainability Analysis for Concrete Bridges

A machine learning pipeline that predicts the service life of concrete bridges and integrates those predictions into Life-Cycle Assessment (LCA) and Life-Cycle Costing (LCC), enabling data-driven, sustainability-optimized bridge design decisions.

## Features 🧠

**Physics-Informed Dataset Generation**
- Synthesizes 500 realistic bridge records using a physics-informed formula
- Captures material composition, exposure conditions, and maintenance history

**Service Life Prediction**
- Trains and benchmarks Random Forest, XGBoost, and Gradient Boosting regressors
- Uses 5-fold cross-validation for robust model evaluation
- Best model achieves R² = 0.90 and MAE = 10.7 years on held-out test data

**Model Interpretability**
- Applies SHAP (SHapley Additive exPlanations) to explain predictions
- Identifies concrete cover depth and exposure class as top predictors of service life

**Sustainability Integration**
- Feeds ML predictions into a Life-Cycle Assessment (CO₂ impact) pipeline
- Computes Life-Cycle Costing (Net Present Value) for each design
- Runs sensitivity analysis and generates a Pareto-optimal design frontier

**Interactive Prediction Tool**
- CLI tool for real-time service-life and sustainability prediction on new bridge designs

## Tech Stack 💻

**Language:** Python

**Libraries Used:**
- **scikit-learn** – Random Forest & Gradient Boosting regression models
- **XGBoost** – Gradient-boosted regression model
- **SHAP** – Model interpretability and feature importance
- **Pandas / NumPy** – Data generation, processing, and analysis
- **SQLite** – Structured storage and querying of bridge records
- **Matplotlib** – Visualizations (feature importance, actual vs. predicted, sensitivity, Pareto frontier)

## Installation 🚀

Clone the repository:
```bash
git clone https://github.com/rohityadavsystem/bridge-ml-lca-lcc
```

Navigate to the project directory:
```bash
cd bridge-ml-lca-lcc
```

Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage 🖱️

Run the pipeline in order:

```bash
python 1_generate_database.py       # Generates synthetic bridge dataset (SQLite)
python 2_train_ml_model.py          # Trains & benchmarks ML models
python 3_lca_lcc_integration.py     # Runs LCA/LCC analysis on predictions
python 4_predict_new_bridge.py      # Interactive CLI for new bridge predictions
```

Results, charts, and reports are generated automatically:
- `model_report.txt` – Model performance summary
- `feature_importance.png`, `shap_summary.png` – Interpretability visuals
- `actual_vs_predicted.png` – Model accuracy visualization
- `lca_lcc_comparison.png`, `pareto_frontier.png`, `sensitivity_analysis.png` – Sustainability analysis
- `bridge_analysis_dashboard.html` – Interactive results dashboard
- `Bridge_ML_LCA_LCC_Report.docx` – Full written report

## Implementation Details 🛠️

- **Data Generation:** Built a physics-informed formula to simulate 500 bridge records with realistic material, exposure, and maintenance variables, stored in SQLite for querying.
- **Model Training:** Benchmarked three regressors (Random Forest, XGBoost, Gradient Boosting) using 5-fold cross-validation; selected the best-performing model by R² and MAE.
- **Interpretability:** Used SHAP to explain individual predictions and rank global feature importance.
- **Sustainability Pipeline:** Linked predicted service life to downstream LCA (embodied carbon) and LCC (NPV) calculations, enabling trade-off analysis between cost, durability, and environmental impact.
- **Optimization:** Generated a Pareto frontier to visualize optimal design trade-offs across competing objectives.

## Results 📊

| Model | R² Score | MAE (years) | RMSE (years) |
|-------|----------|-------------|----------------|
| Random Forest | 0.822 | 14.40 | 17.78 |
| XGBoost | 0.877 | 12.15 | 14.77 |
| **Gradient Boosting (Best)** | **0.896** | **10.72** | **13.61** |

**Top predictive features (by importance):**
1. Concrete cover depth (37.98%)
2. Exposure class (35.07%)
3. Water-cement ratio (12.03%)
4. Maintenance strategy (5.29%)
5. Freeze-thaw cycles per annum (1.65%)

## Future Scope 🔮

- Incorporate real-world bridge inspection datasets to validate the synthetic-data model
- Extend LCA/LCC integration to steel and composite bridge types
- Deploy the prediction tool as a web app instead of CLI
- Add automated report generation for engineering teams

## Contributing 🤝

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/Enhancement`)
3. Commit your changes (`git commit -m 'Add some enhancement'`)
4. Push to the branch (`git push origin feature/Enhancement`)
5. Open a Pull Request

## License 📝

This project is open source and available under the MIT License.

## Contact 📧

Rohit Yadav – [GitHub](https://github.com/rohityadavsystem)
