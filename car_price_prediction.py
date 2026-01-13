from flask import Flask, request, render_template
import pickle
import pandas as pd

# Initialize Flask app
app = Flask(__name__)

# Load trained model and model columns
model = pickle.load(open('car_price_model.pkl', 'rb'))
model_columns = pickle.load(open('model_columns.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get form data as strings
    data = request.form.to_dict()

    # Convert to DataFrame first to avoid PyCharm warnings
    input_df = pd.DataFrame([data])

    # Convert numeric columns safely
    input_df['year'] = input_df['year'].astype(int)
    input_df['kms_driven'] = input_df['kms_driven'].astype(int)

    # One-hot encode categorical variables
    input_df = pd.get_dummies(input_df)
    input_df = input_df.reindex(columns=model_columns, fill_value=0)

    # Make prediction
    prediction = model.predict(input_df)[0]

    return render_template('index.html', prediction=f"Predicted Price: ₹{round(prediction, 2)}")

if __name__ == '__main__':
    app.run(debug=True)
