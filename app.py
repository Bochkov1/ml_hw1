from pathlib import Path
import pickle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / 'model.pickle'
TRAIN_URL = 'https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv'


@st.cache_resource
def load_model():
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)
@st.cache_data
def load_train():
    return pd.read_csv(TRAIN_URL)


def prepare(df, medians):
    df = df.copy()
    for i in ['mileage', 'engine', 'max_power']:
        df[i] = pd.to_numeric(df[i].astype(str).str.extract(r'(\d+\.?\d*)')[0], errors='coerce')
    s = df['torque'].astype(str).str.lower().str.replace(',', '').str.replace(r'\+/-\s*\d+', '', regex=True)
    t = pd.to_numeric(s.str.extract(r'(\d+\.?\d*)')[0])
    df['max_torque_rpm'] = pd.to_numeric(s.str.extract(r'(\d+\.?\d*)\D*$')[0])
    df['max_torque_rpm'] = df['max_torque_rpm'].where(df['max_torque_rpm'] < 10000)
    df['torque'] = np.where(s.str.contains('kgm', na=False) & (t < 100), t * 9.8, t)
    df[col] = df[col].fillna(medians)
    df['engine'] = df['engine'].astype(int)
    df['seats'] = df['seats'].astype(int)
    X = df.drop(columns='selling_price', errors='ignore')
    X['brand'] = X['name'].str.split().str[0]
    X['model'] = X['name'].str.split().str[:2].str.join(' ')
    X['hp_per_l'] = X['max_power'] / X['engine'] * 1000
    X['year2'] = (X['year'] - 2000) ** 2
    return X.drop(columns='name')


model = load_model()
col = ['mileage', 'engine', 'max_power', 'torque', 'max_torque_rpm', 'seats']
pipeline = model['pipeline']
medians = model['medians']

st.title('Предсказание цены')
st.header('EDA')
train = load_train()
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
axes[0].hist(np.log(train['selling_price']))
axes[0].set_title('log(selling_price)')
axes[1].scatter(train['year'], np.log(train['selling_price']))
axes[1].set_title('log(selling_price) от года')
st.pyplot(fig)

st.header('Предсказание')
uploaded = st.file_uploader('CSV', type='csv')
if uploaded is not None:
    data = pd.read_csv(uploaded)
    pred = np.exp(pipeline.predict(prepare(data, medians)))
    data.insert(0, 'predicted_price', pred.round(0))
    st.dataframe(data)

st.header('Веса')
w = pd.Series(pipeline.named_steps['ridge'].coef_, index=pipeline.named_steps['columntransformer'].get_feature_names_out())
top = w.reindex(w.abs().sort_values(ascending=False).index).head(20)
fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(top.index[::-1], top.values[::-1])
ax.set_xlabel('вес')
st.pyplot(fig)
