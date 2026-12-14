import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
ds = pd.read_csv("heart.csv")
ds_test = pd.read_csv("heart.csv")
#ds['Age'].plot(kind = 'hist' , bins = 20 , title = 'Age')
#cols = [ 'Age' , 'RestingBP' , 'Cholesterol' , 'MaxHR' , 'Oldpeak' , 'HeartDisease']
#sns.pairplot(ds[cols] , hue='HeartDisease')
#sns.displot(ds['Age'])
#plt.show()
x = ds.drop('HeartDisease',axis = 1)
y = ds['HeartDisease']
#print(x.head())
x_train,x_test , y_train ,y_test = train_test_split(x,y,test_size=0.3 , random_state=42 ,stratify=y)
textcol = ['Sex' , 'ChestPainType','RestingECG','ExerciseAngina','ST_Slope']
encoder =ColumnTransformer([('onehot',OneHotEncoder(sparse_output=False,handle_unknown='ignore'),textcol)],
                           remainder='passthrough', verbose_feature_names_out=False)
encoder.set_output(transform='pandas')
x_train = encoder.fit_transform(x_train)
x_test = encoder.fit_transform(x_test)
#print(x_train.shape)
median = x_train[x_train['Cholesterol'] > 0]["Cholesterol"].median()
x_train['Cholesterol'] = x_train['Cholesterol'].replace(0,median)
x_test['Cholesterol'] = x_test['Cholesterol'].replace(0,median)
#print(x_test['Cholesterol'].min())
#print(x_train['Cholesterol'].min())
forest = RandomForestClassifier(n_estimators= 100 ,random_state=42)
forest.fit(x_train,y_train)
forest_pred = forest.predict(x_test)
print("forest test :" , accuracy_score(y_test,forest_pred))





