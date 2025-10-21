import streamlit as st
import numpy as np

def initialize_session():
    if 'uploaded_data' not in st.session_state:
        st.session_state.uploaded_data = None
    if 'X_data_bo' not in st.session_state:
        st.session_state.X_data_bo = np.array([])
    if 'Y_data_bo' not in st.session_state:
        st.session_state.Y_data_bo = np.array([])

    if 'X_sample_bo' not in st.session_state:
        st.session_state.X_sample_bo = np.empty((0, 1))  # ← 必要に応じて次元変更
    if 'Y_sample_bo' not in st.session_state:
        st.session_state.Y_sample_bo = np.array([])

    # ✅ ← ここだけに current_step_bo の初期化を集約
    if 'current_step_bo' not in st.session_state:
        if (
            'X_sample_bo' in st.session_state and
            st.session_state.X_sample_bo is not None and
            hasattr(st.session_state.X_sample_bo, "shape")
        ):
            st.session_state.current_step_bo = st.session_state.X_sample_bo.shape[0]
        else:
            st.session_state.current_step_bo = 0

    if 'feature_columns' not in st.session_state:
        st.session_state.feature_columns = []
    if 'target_column' not in st.session_state:
        st.session_state.target_column = None
    if 'x_min_bo' not in st.session_state:
        st.session_state.x_min_bo = -5.0
    if 'x_max_bo' not in st.session_state:
        st.session_state.x_max_bo = 5.0
    if 'start_bo_calculation' not in st.session_state:
        st.session_state.start_bo_calculation = False

    if 'bo_initialized' not in st.session_state:
        st.session_state.bo_initialized = False