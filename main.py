import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from keras.optimizers import Adam
import streamlit as st
import pickle

model = load_model('imdb.h5', compile=False)


model.compile(
    optimizer=Adam(),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

tokenizer=Tokenizer(num_words=5000)




def predict(text):
  pred=model.predict(padded)
  return pred


# Load tokenizer
with open('tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)

st.title('IMDB Movie Review Sentiment Analysis')

user_input = st.text_area('Movie Review')

if st.button('Classify'):
    if user_input:
        seq = tokenizer.texts_to_sequences([user_input])
        padded = pad_sequences(seq, maxlen=200)
        prediction = model.predict(padded)

        sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'

        st.write(f'Sentiment: {sentiment}')
        st.write(f'Prediction Score: {prediction[0][0]}')
