from fastapi import FastAPI
import pandas as pd
import pickle
from pydantic import BaseModel, Field
from fastapi.responses import JSONResponse
from typing import Annotated

app= FastAPI()

# import both the models
with open('machine.pkl', 'rb') as f:
    machine_model = pickle.load(f)

with open('label_encoder.pkl' , 'rb') as f:
   le = pickle.load(f)

class input(BaseModel):
    Type : Annotated[str, Field(..., description = "Enter the quality variant of the product (M -> Medium , L->Low , H->High)")]
    Air_temperature : Annotated[float, Field(..., description ="Enter the air temperature in Kelvin (273K - 373K)")]
    Process_temperature : Annotated[float, Field(..., description ="Enter the process temperature in Kelvin (273K - 373K)")]
    Rotational_speed : Annotated[int, Field(..., description ="Enter the rotational speed in rpm")]
    Torque :  Annotated[float, Field(..., description ="Enter the value of Torque (N)")]
    Tool_wear :  Annotated[int, Field(..., description ="Enter the time of tool wear in minutes")]

@app.post('/predict-failure')
def predict(data : input):
    user_input = {
        'Type' : data.Type,
        'Air temperature [K]' : data.Air_temperature,
        'Process temperature [K]': data.Process_temperature,
        'Rotational speed [rpm]' : data.Rotational_speed,
        'Torque [Nm]' : data.Torque,
        'Tool wear [min]' : data.Tool_wear
    }

    input_df = pd.DataFrame([user_input])
    input_df['Type'] = le.transform(input_df['Type'])
    prediction = machine_model.predict(input_df)
    
    return JSONResponse(status_code=200, content={"failure_prediction": int(prediction[0])})