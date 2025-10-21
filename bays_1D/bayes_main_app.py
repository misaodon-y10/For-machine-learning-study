import streamlit as st
from tabs import tab1_data_upload, tab2_bo, tab3_analysis, tab4_predict  # ← 追記
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams['font.family'] = 'Yu Gothic'  # Windows標準フォントの一例

# ✅ ページ設定
st.set_page_config(layout="wide")
st.title("実験計画支援アプリ")

# ✅ 一度だけセッションを初期化
if 'initialized' not in st.session_state:
    from logic.init_session import initialize_session
    initialize_session()
    st.session_state.initialized = True

# ✅ タブ構成
tab1, tab2, tab3, tab4 = st.tabs(["データの確認", "実験点の提案", "解析", "予測"])

with tab1:
    tab1_data_upload.render()

with tab2:
    tab2_bo.render()

with tab3:
    tab3_analysis.render()

with tab4:
    tab4_predict.render()  # ← ここを変更
