import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
machine_data = pd.read_csv('ai4i2020.csv')

# no. of rows and columns
# print(machine_data.shape)
# (10000, 14)

machine_info = machine_data.info()
machine_describe = machine_data.describe()

# step2 : cleaning the data

# check the number of null values if any
machine_null = machine_data.isnull().sum()
# 0 null values 

# check the no. of object columns
machine_object = machine_data.select_dtypes(include= "object").columns

# now we will count unique values among them
# print(machine_data.select_dtypes(include= "object").nunique())

# here we will see that product id has 10000 unique values whereas type has only 3 so we will drop the productid column
machine_data = machine_data.drop('Product ID', axis =1)
machine_data = machine_data.drop('UDI', axis =1)

# now we will convert the type column ki values into integers 
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()

machine_data['Type'] = le.fit_transform(machine_data['Type'])

# check
# print(machine_data.select_dtypes(include= "object").columns)

# now we have to predict the machine failure check if 0 and 1 values are balanced
# print(machine_data['Machine failure'].value_counts())
# 0    9661  # 1  339

# we have to balance it alright
from imblearn.over_sampling import SMOTE

x_data = machine_data.drop(['Machine failure', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF'], axis=1)
y_data = machine_data['Machine failure']

x_data_train , x_data_test, y_data_train, y_data_test = train_test_split(x_data, y_data, test_size= 0.2, random_state=42)

smote = SMOTE()
x_data_train, y_data_train = smote.fit_resample(x_data_train, y_data_train)
# now both the 0 and 1 values are balanced
# now our dataset is cleaned

machine_model = RandomForestClassifier(random_state=42)

# train the model
machine_model.fit(x_data_train, y_data_train)

# now predict
y_data_predict = machine_model.predict(x_data_test)

from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_data_test, y_data_predict)
# print("Model trained with accuracy : ", accuracy)

from sklearn.metrics import classification_report

# print(classification_report(y_data_test, y_data_predict))
# print(confusion_matrix(y_data_test, y_data_predict))

import pickle
with open('machine.pkl', 'wb') as f:
    pickle.dump(machine_model, f)

with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

print("FILE SAVED") 