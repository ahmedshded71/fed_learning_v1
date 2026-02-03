
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session


# Load the dataset
data = pd.read_csv("D:/Master/my paper/paper 3/dataset/brest_cancer/data.csv")


print("Missing values:\n", data.isna().sum())


print("Duplicated rows:", data.duplicated().sum())


print(data.info())


print(data.describe())


data.drop(['Unnamed: 32', "id"], axis=1, inplace=True) # drop id and empty column



# turn target variable into 1s and 0s
data.diagnosis =[1 if value == "M" else 0 for value in data.diagnosis]


# turn the target variable into categorical data
data['diagnosis'] = data['diagnosis'].astype('category',copy=False)
plot = data['diagnosis'].value_counts().plot(kind='bar', title="Class distributions \n(0: Benign | 1: Malignant)")
plt.show()



# save the preprocessed data to a new CSV file
data.to_csv("D:/Master/my paper/paper 3/dataset/brest_cancer/preprocessed_data.csv", index=False)









