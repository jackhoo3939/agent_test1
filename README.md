# Salary Predictor

A machine learning web application that predicts employee salaries based on age, department, education level, and years of experience. Built with Flask and scikit-learn, featuring a modern, responsive UI.

## Features

- **Real-time Salary Predictions**: Get instant salary estimates based on employee attributes
- **Modern UI**: Clean, responsive interface with smooth animations
- **Machine Learning Model**: Random Forest Regressor trained on HR dataset
- **RESTful API**: Easy-to-use prediction endpoint
- **Interactive Form**: User-friendly input validation and error handling

## Demo

The application provides salary predictions for employees in Singapore across different departments:
- IT/IS
- Sales
- HR
- Finance
- Production

## Technologies Used

- **Backend**: Flask (Python 3.12)
- **Machine Learning**: scikit-learn, pandas, joblib
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla)
- **Model**: Random Forest Regressor
- **Data Processing**: pandas, numpy

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup Instructions

1. **Clone the repository**
```bash
git clone https://github.com/jackhoo3939/salary-predictor.git
cd salary-predictor
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Add your dataset**
   - Place your HR dataset CSV file in the `data/` directory
   - Name it `HRDataset_v14.csv` or update the path in `train_simple.py`
   - The dataset should include columns for calculating Age, Department, Education, and Years of Experience

4. **Train the model** (optional - pre-trained model included)
```bash
python train_simple.py
```

5. **Run the application**
```bash
python app.py
```

6. **Open in browser**
```
http://localhost:10000
```

## Usage

### Web Interface

1. Navigate to `http://localhost:10000` in your browser
2. Fill in the employee details:
   - **Age**: Employee's age (18-100)
   - **Department**: Select from IT, HR, Sales, Finance, Production
   - **Education Level**: Bachelor, Master, or PhD
   - **Years of Experience**: Total years of work experience
3. Click "Predict Salary" to get the estimated salary
4. Try different combinations to see how factors affect salary predictions

### API Endpoint

**POST** `/predict`

Request body:
```json
{
  "Age": 35,
  "Department": "IT",
  "Education": "Master",
  "YearsExperience": 10.0
}
```

Response:
```json
{
  "predicted_salary": 82568.68
}
```

Example using curl:
```bash
curl -X POST http://localhost:10000/predict \
  -H "Content-Type: application/json" \
  -d '{"Age": 35, "Department": "IT", "Education": "Master", "YearsExperience": 10.0}'
```

## Project Structure

```
salary-predictor/
├── app.py                      # Flask application
├── train_simple.py             # Model training script
├── predict.py                  # Standalone prediction script
├── requirements.txt            # Python dependencies
├── data/
│   └── HRDataset_v14.csv      # Training dataset
├── output/
│   └── salary_predictor.joblib # Trained model
├── templates/
│   └── index.html             # Web interface
└── README.md
```

## Model Details

### Training Data
- **Dataset**: HR Dataset with 311 samples (not included in repository)
- **Features**: Age, Department, Education, Years of Experience
- **Target**: Salary (in USD)
- **Note**: You need to provide your own HR dataset or download a compatible one from Kaggle

### Model Performance
- **Algorithm**: Random Forest Regressor
- **Mean Absolute Error (MAE)**: $10,896
- **R² Score**: 0.51
- **Parameters**: 200 estimators, max depth 10

### Feature Engineering
- **Age**: Calculated from date of birth
- **Years of Experience**: Calculated from hire date
- **Education**: Mapped from job position levels
- **Department**: Categorical encoding with one-hot encoding

## Development

### Retraining the Model

If you want to retrain the model with new data:

1. Update the dataset in `data/HRDataset_v14.csv`
2. Run the training script:
```bash
python train_simple.py
```
3. The new model will be saved to `output/salary_predictor.joblib`
4. Restart the Flask app to use the updated model

### Testing

Test the model with different inputs:
```bash
python test_model.py
```

## Screenshots

### Main Interface
The application features a modern, gradient-themed interface with:
- Custom SVG money illustration
- Smooth animations and transitions
- Responsive design for all devices
- Real-time form validation

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request


## License

This project is open source and available under the [MIT License](LICENSE).

## Acknowledgments

- HR Dataset from Kaggle
- Flask framework for web development
- scikit-learn for machine learning capabilities

## Contact

For questions or feedback, please open an issue on GitHub.

---

**Note**: This is a demonstration project for educational purposes. Salary predictions are estimates based on historical data and should not be used as the sole basis for employment decisions.
