import streamlit as st
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.gaussian_process import GaussianProcessRegressor
from helpers.utils import get_kernel
from sklearn.ensemble import RandomForestRegressor

def render():
    st.header("🔮 予測機能")

    # データがあるか確認
    if (
        "X_sample_bo" not in st.session_state or
        "Y_sample_bo" not in st.session_state or
        st.session_state.X_sample_bo is None or
        st.session_state.Y_sample_bo is None or
        len(st.session_state.X_sample_bo) < 2
    ):
        st.warning("学習用データが不足しています。タブ2で最適化を実行してください。")
        return

    X_train = st.session_state.X_sample_bo
    y_train = st.session_state.Y_sample_bo

    # 特徴量が1次元の場合のみ対応
    if X_train.shape[1] != 1:
        st.error("現在は1次元特徴量のみ対応しています。")
        return

    # モデル選択
    model_type = st.selectbox("予測モデルの種類", [
        "線形回帰", 
        "ガウス過程回帰",
        "ランダムフォレスト回帰"  # 👈 ここを追加
    ])

    # ユーザー入力
    x_input = st.number_input(
        f"{st.session_state.feature_columns} の値を入力してください",
        min_value=float(st.session_state.x_min_bo),
        max_value=float(st.session_state.x_max_bo),
        step=0.1,
        format="%.4f",
        key="predict_input_x"
    )
    x_pred = np.array([[x_input]])

    # 予測と表示
    if model_type == "線形回帰":
        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(x_pred)
        st.success(f"予測結果（線形回帰）: `{y_pred[0]:.4f}`")
        st.markdown(f"**決定係数 (R²):** `{model.score(X_train, y_train):.4f}`")

    elif model_type == "ガウス過程回帰":
        kernel = get_kernel("RBF", length_scale=1.0)
        gpr = GaussianProcessRegressor(kernel=kernel, alpha=1e-4, normalize_y=True)
        gpr.fit(X_train, y_train)
        y_mean, y_std = gpr.predict(x_pred, return_std=True)
        st.success(f"予測結果（GPR）: `{y_mean[0]:.4f}` ± `{1.96 * y_std[0]:.4f}`（95%信頼区間）")
        
    elif model_type == "ランダムフォレスト回帰":
        model = RandomForestRegressor(
            n_estimators=100,     # 決定木の数
            max_depth=None,       # 木の深さ（Noneで自動）
            random_state=42       # 再現性のため
        )
        model.fit(X_train, y_train.ravel())  # yが2次元なら .ravel() を推奨
        y_pred = model.predict(x_pred)
        
        st.success(f"予測結果（ランダムフォレスト）: `{y_pred[0]:.4f}`")
        st.markdown(f"**決定係数 (R²):** `{model.score(X_train, y_train):.4f}`")