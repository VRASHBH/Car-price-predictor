from flask import Flask, render_template, request
from flask_cors import CORS, cross_origin
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)
CORS(app)

model = pickle.load(open('C:/Users/soniv/Desktop/QuickrProject/car_price_predictor/LinearRegressionModel.pkl', 'rb'))
car = pd.read_csv('C:/Users/soniv/Desktop/QuickrProject/car_price_predictor/Cleaned_Car_data.csv')


@app.route('/', methods=['GET', 'POST'])
def index():
    companies = sorted(car['company'].unique())
    car_models = sorted(car['name'].unique())
    year = sorted(car['year'].unique(), reverse=True)
    fuel_type = car['fuel_type'].unique()

    companies.insert(0, 'Select Company')

    return render_template(
        'index.html',
        companies=companies,
        car_models=car_models,
        years=year,
        fuel_types=fuel_type
    )


@app.route('/predict', methods=['POST'])
@cross_origin()
def predict():

    company = request.form.get('company')
    car_model = request.form.get('car_models')
    year = request.form.get('year')
    fuel_type = request.form.get('fuel_type')
    driven = request.form.get('kilo_driven')

    if not company or not car_model or not year or not fuel_type or not driven:
        return "Please fill all fields properly"

    year = int(year)
    driven = int(driven)

    input_df = pd.DataFrame(
        [[car_model, company, year, driven, fuel_type]],
        columns=['name', 'company', 'year', 'kms_driven', 'fuel_type']
    )

    prediction = model.predict(input_df)

    return str(round(prediction[0], 2))

if __name__ == '__main__':
    app.run(debug=True)
