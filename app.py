from flask import Flask, render_template, request
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)

# Chargement du modèle
try:
    model = joblib.load('sales_predictor.pkl')
    print("Modèle chargé avec succès")
except Exception as e:
    print(f"Erreur de chargement du modèle: {str(e)}")
    model = None

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None
    inputs = None
    
    if request.method == 'POST' and model is not None:
        try:
            # Récupération des valeurs du formulaire
            tv_budget = float(request.form['tv'])
            radio_budget = float(request.form['radio'])
            newspaper_budget = float(request.form['newspaper'])
            
            # Création du DataFrame d'entrée
            input_data = pd.DataFrame([[tv_budget, radio_budget, newspaper_budget]],
                                    columns=['TV', 'Radio', 'Newspaper'])
            
            # Prédiction
            prediction = round(model.predict(input_data)[0], 2)
            
            # Sauvegarde des inputs pour affichage
            inputs = {
                'tv': tv_budget,
                'radio': radio_budget,
                'newspaper': newspaper_budget
            }
            
        except Exception as e:
            print(f"Erreur de prédiction: {str(e)}")
            prediction = f"Erreur: {str(e)}"
    
    return render_template('index.html', 
                         prediction=prediction,
                         inputs=inputs)

if __name__ == '__main__':
    app.run(debug=True)