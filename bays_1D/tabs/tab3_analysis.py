import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

def render():
    st.header("ベイズ最適化によって蓄積されたデータの分析")
    if (
        "X_sample_bo" not in st.session_state or
        "Y_sample_bo" not in st.session_state or
        st.session_state.X_sample_bo is None or
        st.session_state.Y_sample_bo is None or
        st.session_state.X_sample_bo.shape[0] == 0 or
        st.session_state.Y_sample_bo.shape[0] == 0
    ):
        st.warning("データが初期化されていないか、空です。タブ2で最適化を実行してからお試しください。")
        return

    # データが存在するか確認
    if st.session_state.get("X_sample_bo") is not None and st.session_state.get("Y_sample_bo") is not None:
        X = st.session_state.X_sample_bo
        y = st.session_state.Y_sample_bo

        if len(X) == 0 or len(y) == 0:
            st.warning("ベイズ最適化のデータが空です。実験点がまだ追加されていません。")
            return

        # 特徴量カラム名の展開処理（list or str に対応）
        feature_cols = st.session_state.feature_columns
        if isinstance(feature_cols, list):
            column_names = feature_cols + [st.session_state.target_column]
        else:
            column_names = [feature_cols, st.session_state.target_column]

        # DataFrame 形式に変換（修正済み）
        df_samples = pd.DataFrame(
            data=np.hstack([X, y.reshape(-1, 1)]),
            columns=column_names
        )

        st.subheader("🔍 データプレビューと統計量")
        st.dataframe(df_samples.round(2))
        st.write("**基本統計量**")
        st.write(df_samples.describe())

        # 特徴量の列名を1つ選ぶ（listのときは先頭）
        if isinstance(st.session_state.feature_columns, list):
            x_col = st.session_state.feature_columns[0]
        else:
            x_col = st.session_state.feature_columns

        # 散布図 + ヒストグラム を横並びに
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📈 散布図")
            fig_scatter, ax_scatter = plt.subplots()
            ax_scatter.scatter(df_samples[x_col], df_samples[st.session_state.target_column], alpha=0.7)
            ax_scatter.set_xlabel(x_col)
            ax_scatter.set_ylabel(st.session_state.target_column)
            ax_scatter.set_title("特徴量 vs 目的変数")
            st.pyplot(fig_scatter)

        with col2:
            st.subheader("📊 目的変数のヒストグラム")
            fig_hist, ax_hist = plt.subplots()
            ax_hist.hist(df_samples[st.session_state.target_column], bins=10, color='skyblue', edgecolor='black')
            ax_hist.set_xlabel(st.session_state.target_column)
            ax_hist.set_ylabel("出現頻度")
            st.pyplot(fig_hist)

        # 線形回帰 + 履歴 を横並びに
        col3, col4 = st.columns(2)

        with col3:
            st.subheader("🧠 回帰による傾向分析")

            model_choice = st.selectbox("モデルを選択", ["線形回帰", "ランダムフォレスト回帰"])

            if model_choice == "線形回帰":
                linreg = LinearRegression().fit(X, y)
                y_pred = linreg.predict(X)

                fig_lr, ax_lr = plt.subplots()
                ax_lr.scatter(X, y, label='実測値', alpha=0.7)
                ax_lr.plot(X, y_pred, color='red', label='線形回帰')
                ax_lr.set_xlabel(x_col)
                ax_lr.set_ylabel(st.session_state.target_column)
                ax_lr.set_title("線形回帰の結果")
                ax_lr.legend()
                st.pyplot(fig_lr)

                st.markdown(f"**決定係数 (R²):** `{linreg.score(X, y):.4f}`")

            elif model_choice == "ランダムフォレスト回帰":
                rf = RandomForestRegressor(n_estimators=100, random_state=42)
                rf.fit(X, y.ravel())

                X_sorted = np.sort(X, axis=0)
                y_rf_pred = rf.predict(X_sorted)

                fig_rf, ax_rf = plt.subplots()
                ax_rf.scatter(X, y, label='実測値', alpha=0.5)
                ax_rf.plot(X_sorted, y_rf_pred, color='orange', label='ランダムフォレスト')
                ax_rf.set_xlabel(x_col)
                ax_rf.set_ylabel(st.session_state.target_column)
                ax_rf.set_title("非線形傾向（ランダムフォレスト）")
                ax_rf.legend()
                st.pyplot(fig_rf)

                st.markdown(f"**決定係数 (R²):** `{rf.score(X, y):.4f}`")


        with col4:
            st.subheader("🧾 目的変数の変遷（最適化履歴）")
            fig_trace, ax_trace = plt.subplots()
            ax_trace.plot(range(len(y)), y, marker='o', linestyle='-', color='green')
            ax_trace.set_xlabel("ステップ")
            ax_trace.set_ylabel(st.session_state.target_column)
            ax_trace.set_title("最適化ステップごとの目的変数の変化")
            st.pyplot(fig_trace)

        # 最良点は下にそのまま表示（別ブロック）
        st.subheader("🏆 最良点の情報")
        max_idx = np.argmax(y)
        st.write(f"**最大の目的変数値:** `{y[max_idx]:.4f}`")
        st.write(f"**そのときの特徴量:** `{X[max_idx]}`")

    else:
        st.warning("データが存在しません。タブ2で最適化を実行してから再度お試しください。")
