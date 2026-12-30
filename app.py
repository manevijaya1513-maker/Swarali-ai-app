streamlit yfinance pandas numpy
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import plotly.graph_objects as go

# वेब-ॲपचे सेटिंग्ज
st.set_page_config(page_title="Nifty 50 ट्रेंड प्रेडिक्टर", layout="wide")

st.title("📈 Nifty 50 - पुढच्या दिवसाचा ट्रेंड प्रेडिक्टर (Random Forest)")
st.markdown("हा ॲप `yfinance` मधून Nifty 50 (`^NSEI`) चा डेटा घेतो आणि **Random Forest** वापरून उद्या मार्केट वर जाईल (UP) की खाली (DOWN) याचा अंदाज बांधतो.")

# साइडबार (Sidebar) सेटिंग्ज
st.sidebar.header("सेटिंग्ज")
period = st.sidebar.selectbox("ऐतिहासिक डेटाचा कालावधी निवडा", ["2y", "5y", "10y", "max"], index=1)
n_estimators = st.sidebar.slider("Random Forest Trees ची संख्या", 50, 500, 100, step=50)

# डेटा लोड करण्यासाठी फंक्शन (Caching वापरून)
@st.cache_data
def load_data(period):
    ticker = yf.Ticker("^NSEI")
    df = ticker.history(period=period)
    return df

# फीचर इंजिनिअरिंग (तांत्रिक निर्देशक तयार करणे)
def create_features(df):
    data = df.copy()
    # टार्गेट: उद्याचा क्लोजिंग प्राईस आजच्यापेक्षा जास्त असेल तर 1 (UP), नाहीतर 0 (DOWN)
    data['Tomorrow'] = data['Close'].shift(-1)
    data['Target'] = (data['Tomorrow'] > data['Close']).astype(int)
    
    # साधे फीचर्स (Moving Averages आणि Returns)
    data['Return'] = data['Close'].pct_change()
    data['MA_5'] = data['Close'].rolling(window=5).mean()
    data['MA_10'] = data['Close'].rolling(window=10).mean()
    data['MA_20'] = data['Close'].rolling(window=20).mean()
    data['Close_Ratio_5'] = data['Close'] / data['MA_5']
    data['Close_Ratio_20'] = data['Close'] / data['MA_20']
    data['Volatility_5'] = data['Return'].rolling(window=5).std()
    
    # उद्याच्या प्रेडिक्शनसाठी शेवटची ओळ वेगळी काढून ठेवणे (जिथे Tomorrow ची किंमत NaN असते)
    latest_data = data.iloc[[-1]].copy()
    
    # ट्रेनिंगसाठी NaN असलेल्या ओळी काढून टाकणे
    train_df = data.dropna().copy()
    return train_df, latest_data

with st.spinner("Nifty 50 चा डेटा लोड होत आहे..."):
    raw_df = load_data(period)

if raw_df.empty:
    st.error("डेटा लोड करण्यात अडचण आली. कृपया इंटरनेट कनेक्शन तपासा.")
else:
    train_df, latest_data = create_features(raw_df)
    
    features = ['Open', 'High', 'Low', 'Close', 'Volume', 'Return', 
                'Close_Ratio_5', 'Close_Ratio_20', 'Volatility_5']
    
    X = train_df[features]
    y = train_df['Target']
    
    # ट्रेन-टेस्ट स्प्लिट (शेवटचे २०% दिवस टेस्टिंगसाठी - टाईम सिरीज असल्यामुळे शफल न करता)
    split = int(len(train_df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    
    # मॉडेल ट्रेनिंग
    model = RandomForestClassifier(n_estimators=n_estimators, min_samples_split=20, random_state=42)
    model.fit(X_train, y_train)
    
    # अचूकता (Accuracy) तपासणे
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    
    # उद्याचा ट्रेंड ओळखणे
    latest_features = latest_data[features]
    next_day_pred = model.predict(latest_features)[0]
    next_day_proba = model.predict_proba(latest_features)[0]
    
    # मुख्य डॅशबोर्ड (Metrics)
    col1, col2, col3 = st.columns(3)
    
    last_close = raw_df['Close'].iloc[-1]
    last_date = raw_df.index[-1].strftime('%d %b %Y')
    
    col1.metric("शेवटचा क्लोजिंग प्राईस", f"₹ {last_close:,.2f}", f"तारीख: {last_date}")
    col2.metric("मॉडेलची अचूकता (Test Accuracy)", f"{acc*100:.2f}%")
    
    if next_day_pred == 1:
        col3.success(f"**अंदाज: वर जाईल (UP 📈)**\n\nसंभाव्यता: {next_day_proba[1]*100:.1f}%")
    else:
        col3.error(f"**अंदाज: खाली येईल (DOWN 📉)**\n\nसंभाव्यता: {next_day_proba[0]*100:.1f}%")
        
    st.markdown("---")
    
    # चार्ट (Plotly)
    st.subheader("Nifty 50 चा क्लोजिंग प्राईस आणि मूव्हिंग अ‍ॅव्हरेज चार्ट")
    fig = go.Figure()
    plot_df = raw_df.tail(200) # शेवटचे २०० दिवस दाखवा
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['Close'], mode='lines', name='Close Price', line=dict(color='blue')))
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['Close'].rolling(20).mean(), mode='lines', name='20-Day MA', line=dict(color='orange')))
    fig.update_layout(xaxis_title="तारीख", yaxis_title="किंमत (₹)", height=450)
    st.plotly_chart(fig, use_container_width=True)
    
    # अलीकडील डेटा पाहण्यासाठी
    with st.expander("शेवटच्या १० दिवसांचा डेटा पहा"):
        st.dataframe(raw_df.tail(10)[['Open', 'High', 'Low', 'Close', 'Volume']])

    st.info("⚠️ **टीप:** हा कोड केवळ शैक्षणिक आणि डेटा सायन्स शिकण्याच्या उद्देशाने तयार केला आहे. शेअर बाजारातील गुंतवणुकीसाठी फक्त या मॉडेलवर अवलंबून राहू नका.")
    
