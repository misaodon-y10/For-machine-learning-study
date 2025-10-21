import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.gaussian_process import GaussianProcessRegressor  # ← これが必要！
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from helpers.utils import expected_improvement, propose_next_points, get_kernel
from logic.bayes_opt import train_and_evaluate_gp, cross_validate_gp
from logic.objective import objective_function_dummy

def render():
    
    # ✅ 成功メッセージの表示（フラグに応じて1回だけ）
    if st.session_state.get("new_point_sampled_bo", False):
        st.success("デモとして、新しい点を追加しました。")
        st.session_state.new_point_sampled_bo = False

    st.header("実験点の提案 (ベイズ最適化)")

    # サイドバーのBO設定はそのまま利用
    st.sidebar.header("最適化設定")
    
    # 特徴量と目的変数の選択（タブ1と同期）
    if st.session_state.uploaded_data is not None:
        all_columns = st.session_state.uploaded_data.columns.tolist()
        
        # ✅ タブ1でのY/X選択が未設定の場合、警告を出して処理中断
        if not st.session_state.get("target_column") or not st.session_state.get("feature_columns"):
            st.sidebar.warning("タブ1で目的変数と特徴量を選択してください。")
            return
        #st.session_state.target_column = st.sidebar.selectbox(
        #    "目的変数 (Y) の列を選択", 
        #    all_columns, 
        #    index=all_columns.index(st.session_state.target_column) if st.session_state.target_column in all_columns else 0,
        #    key="bo_target_col"
        #)
        
        #feature_candidates = [col for col in all_columns if col != st.session_state.target_column]
        #st.session_state.feature_columns = st.sidebar.selectbox(
        #    "特徴量 (X) の列を選択", 
        #    feature_candidates,
        #    index=feature_candidates.index(st.session_state.feature_columns) if st.session_state.feature_columns in feature_candidates else (0 if feature_candidates else -1),
        #    key="bo_feature_col"
        #)
        
        if st.session_state.feature_columns and st.session_state.target_column:
            # Xの範囲を読み込んだデータから自動設定（または手動入力）
            st.session_state.x_min_bo = st.sidebar.number_input(
                f"探索範囲の下限 ({st.session_state.feature_columns})", 
                value=st.session_state.x_min_bo, 
                step=0.1,
                key="bo_xmin"
            )
            st.session_state.x_max_bo = st.sidebar.number_input(
                f"探索範囲の上限 ({st.session_state.feature_columns})", 
                value=st.session_state.x_max_bo, 
                step=0.1,
                key="bo_xmax"
            )
            # データタイプをfloatに強制変換して保存
            st.session_state.X_data_bo = st.session_state.uploaded_data[[st.session_state.feature_columns]].values.astype(float)
            st.session_state.Y_data_bo = st.session_state.uploaded_data[st.session_state.target_column].values.astype(float)
        else:
            st.sidebar.warning("目的変数と特徴量をサイドバーで選択してください。")
            st.session_state.x_min_bo = st.sidebar.number_input("探索範囲の下限", value=-5.0, step=0.1, key="bo_xmin_default")
            st.session_state.x_max_bo = st.sidebar.number_input("探索範囲の上限", value=5.0, step=0.1, key="bo_xmax_default")


    # サイドバー：ユーザー入力（session_stateに自動保存）
    st.sidebar.slider("最適化ステップ数", 1, 20, 5, key="optimization_steps_bo")

    # 必要に応じて値を参照（明示的に代入したい場合）
    optimization_steps_bo = st.session_state.optimization_steps_bo

    kernel_options_bo = ["RBF", "Constant + RBF", "White + RBF", "Matern", "ExpSineSquared", "RationalQuadratic"]
    selected_kernel_bo = st.sidebar.selectbox("ガウス過程カーネル", kernel_options_bo, key="selected_kernel_bo")

    length_scale_bo = 1.0
    nu_bo = 1.5
    periodicity_bo = 1.0

    if selected_kernel_bo in ["RBF", "Constant + RBF", "White + RBF", "RationalQuadratic"]:
        length_scale_bo = st.sidebar.number_input("length_scale", value=1.0, min_value=0.01, format="%.2f", key="ls_bo")
    elif selected_kernel_bo == "Matern":
        length_scale_bo = st.sidebar.number_input("length_scale", value=1.0, min_value=0.01, format="%.2f", key="ls_matern_bo")
        nu_bo = st.sidebar.selectbox("nu (Matern)", [0.5, 1.5, 2.5], key="nu_bo")
    elif selected_kernel_bo == "ExpSineSquared":
        length_scale_bo = st.sidebar.number_input("length_scale", value=1.0, min_value=0.01, format="%.2f", key="ls_ess_bo")
        periodicity_bo = st.sidebar.number_input("periodicity", value=1.0, min_value=0.01, format="%.2f", key="per_bo")

    # チェックボックス：セッションステートに保存される
    st.checkbox("実験点の提案を実行", key="start_bo_calculation")

    if st.button("\U0001f501 最適化をリセット"):
        st.session_state.bo_initialized = False
        st.session_state.current_step_bo = 0
        st.session_state.X_sample_bo = None
        st.session_state.Y_sample_bo = None
        st.rerun()

    if st.session_state.start_bo_calculation:
        if st.session_state.uploaded_data is not None and st.session_state.feature_columns and st.session_state.target_column:
            if not st.session_state.bo_initialized and st.session_state.X_sample_bo is None:
                st.session_state.X_sample_bo = st.session_state.X_data_bo.copy()
                st.session_state.Y_sample_bo = st.session_state.Y_data_bo.copy()
                st.session_state.bo_initialized = True
                st.rerun()

            st.info("データからロードされた観測点を使用してベイズ最適化を実行しています。")
            
            # プロット用のX座標 (探索範囲)
            X_plot_bo = np.linspace(st.session_state.x_min_bo, st.session_state.x_max_bo, 500).reshape(-1, 1)

            # ガウス過程回帰モデルの構築と学習
            kernel_bo = get_kernel(selected_kernel_bo, length_scale_bo, nu_bo, periodicity_bo)
            gpr_bo = GaussianProcessRegressor(kernel=kernel_bo, alpha=1e-4, normalize_y=True)

            if len(st.session_state.X_sample_bo) > 1: # 少なくとも2点以上ないとGPRが学習できない
                try:
                    gpr_bo.fit(st.session_state.X_sample_bo, st.session_state.Y_sample_bo)
                    mu_s_bo, sigma_s_bo = gpr_bo.predict(X_plot_bo, return_std=True)
                    mu_s_bo = mu_s_bo.flatten()
                    sigma_s_bo = sigma_s_bo.flatten()

                    st.subheader("予測結果の評価 (Y-Yプロット)")

                    # トレーニングデータでの予測
                    Y_pred_train = gpr_bo.predict(st.session_state.X_sample_bo).flatten()
                    
                    # クロスバリデーション
                    kf = KFold(n_splits=5, shuffle=True, random_state=42) # 5分割クロスバリデーション
                    Y_pred_cv = np.zeros_like(st.session_state.Y_sample_bo)
                    
                    for i, (train_index, test_index) in enumerate(kf.split(st.session_state.X_sample_bo)):
                        X_train, X_test = st.session_state.X_sample_bo[train_index], st.session_state.X_sample_bo[test_index]
                        Y_train, Y_test = st.session_state.Y_sample_bo[train_index], st.session_state.Y_sample_bo[test_index]
                        gpr_cv = GaussianProcessRegressor(kernel=kernel_bo, alpha=1e-6, normalize_y=True)
                        gpr_cv.fit(X_train, Y_train)
                        Y_pred_cv[test_index] = gpr_cv.predict(X_test).flatten()

                    col1, col2 = st.columns(2)

                    with col1:
                        st.write("### トレーニングデータの予測結果")
                        fig_yy_train, ax_yy_train = plt.subplots(figsize=(6, 5))
                        ax_yy_train.scatter(st.session_state.Y_sample_bo, Y_pred_train, label='データポイント')
                        # 対角線
                        min_val = min(st.session_state.Y_sample_bo.min(), Y_pred_train.min())
                        max_val = max(st.session_state.Y_sample_bo.max(), Y_pred_train.max())
                        ax_yy_train.plot([min_val, max_val], [min_val, max_val], 'k--', label='対角線')
                        ax_yy_train.set_xlabel("実測値")
                        ax_yy_train.set_ylabel("推定値")
                        ax_yy_train.set_title("トレーニングデータのY-Yプロット")
                        ax_yy_train.legend()
                        st.pyplot(fig_yy_train)

                        st.markdown(f"**R^2 for training data:** `{r2_score(st.session_state.Y_sample_bo, Y_pred_train):.4f}`")
                        st.markdown(f"**RMSE for training data:** `{np.sqrt(mean_squared_error(st.session_state.Y_sample_bo, Y_pred_train)):.4f}`")
                        st.markdown(f"**MAE for training data:** `{mean_absolute_error(st.session_state.Y_sample_bo, Y_pred_train):.4f}`")

                    with col2:
                        st.write("### クロスバリデーションによる予測結果")
                        fig_yy_cv, ax_yy_cv = plt.subplots(figsize=(6, 5))
                        ax_yy_cv.scatter(st.session_state.Y_sample_bo, Y_pred_cv, label='データポイント')
                        # 対角線
                        min_val_cv = min(st.session_state.Y_sample_bo.min(), Y_pred_cv.min())
                        max_val_cv = max(st.session_state.Y_sample_bo.max(), Y_pred_cv.max())
                        ax_yy_cv.plot([min_val_cv, max_val_cv], [min_val_cv, max_val_cv], 'k--', label='対角線')
                        ax_yy_cv.set_xlabel("実測値")
                        ax_yy_cv.set_ylabel("クロスバリデーションにおける推定値")
                        ax_yy_cv.set_title("クロスバリデーションのY-Yプロット")
                        ax_yy_cv.legend()
                        st.pyplot(fig_yy_cv)

                        st.markdown(f"**R^2 in cross-validation:** `{r2_score(st.session_state.Y_sample_bo, Y_pred_cv):.4f}`")
                        st.markdown(f"**RMSE in cross-validation:** `{np.sqrt(mean_squared_error(st.session_state.Y_sample_bo, Y_pred_cv)):.4f}`")
                        st.markdown(f"**MAE in cross-validation:** `{mean_absolute_error(st.session_state.Y_sample_bo, Y_pred_cv):.4f}`")
                    
                    st.subheader("ベイズ最適化による次の提案点")
                    num_proposals = st.number_input("提案する点数", min_value=1, value=10, step=1)
                    
                    # EI値を事前に計算（ここを追加）
                    ei_values_bo = expected_improvement(
                        X_plot_bo,
                        st.session_state.X_sample_bo,
                        st.session_state.Y_sample_bo,
                        gpr_bo
                    )


                    # 次の実験点の提案 (複数点に対応)
                    next_points_bo, mu_next_bo, lower_bo, upper_bo = propose_next_points(
                        expected_improvement, X_plot_bo, st.session_state.X_sample_bo, st.session_state.Y_sample_bo, gpr_bo, num_proposals=num_proposals
                    )
                    
                    # 提案点をDataFrameとして表示
                    proposed_df = pd.DataFrame({
                        st.session_state.feature_columns: next_points_bo.flatten(),
                        'estimated_y': mu_next_bo.flatten(),
                        'lower_bound_95': lower_bo.flatten(),
                        'upper_bound_95': upper_bo.flatten()
                    })
                    # 🔄 横並びで表示
                    col_left, col_right = st.columns(2)

                    with col_left:
                        st.markdown("### 🔍 データプレビューと統計量")
                        try:
                            # 最新のX_sample_boとY_sample_boを使ってDataFrame化
                            feature_col = st.session_state.feature_columns
                            target_col = st.session_state.target_column

                            df_preview = pd.DataFrame(
                                data=np.hstack([st.session_state.X_sample_bo, st.session_state.Y_sample_bo.reshape(-1, 1)]),
                                columns=[feature_col, target_col]
                            )
                            st.dataframe(df_preview.round(2))

                        except Exception as e:
                            st.error(f"データプレビューの表示に失敗しました: {e}")

                    with col_right:
                        st.markdown("### 🧭 ベイズ最適化による次の提案点")
                        st.dataframe(proposed_df)

                    # デモ: 提案された点の追加シミュレーション（手動 + 自動）
                    st.markdown("---")
                    st.subheader("デモ: 提案された点の追加シミュレーション")

                    if st.session_state.current_step_bo < st.session_state.optimization_steps_bo:
                        st.write(f"現在のデモステップ: {st.session_state.current_step_bo} / {st.session_state.optimization_steps_bo}")

                        # 手動入力と提案点を並べて表示
                        col_manual, col_auto = st.columns(2)

                        with col_manual:
                            st.markdown("### 🔧 手動入力サンプリング")
                            manual_input = st.number_input(
                                f"{st.session_state.feature_columns} の入力値",
                                min_value=float(st.session_state.x_min_bo),
                                max_value=float(st.session_state.x_max_bo),
                                step=0.01,
                                format="%.4f",
                                key="manual_input_x_bo"
                            )

                            if st.button("この点をサンプリングして追加する（手動入力）"):
                                try:
                                    point_to_sample = np.array([[manual_input]])
                                    new_y = objective_function_dummy(point_to_sample).flatten()

                                    st.session_state.X_sample_bo = np.vstack([st.session_state.X_sample_bo, point_to_sample])
                                    st.session_state.Y_sample_bo = np.append(st.session_state.Y_sample_bo, new_y)
                                    st.session_state.current_step_bo += 1
                                    st.session_state.new_point_sampled_bo = True
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"手動入力のサンプリングでエラー: {e}")

                        with col_auto:
                            st.markdown("### ✨ 提案点からサンプリング")
                            best_suggested_point = next_points_bo[0]  # EI最大点
                            if st.button(f"最適な提案点 ({best_suggested_point.flatten()}) をサンプリング"):
                                try:
                                    new_y = objective_function_dummy(best_suggested_point.reshape(1, -1)).flatten()

                                    st.session_state.X_sample_bo = np.vstack([st.session_state.X_sample_bo, best_suggested_point.reshape(1, -1)])
                                    st.session_state.Y_sample_bo = np.append(st.session_state.Y_sample_bo, new_y)
                                    st.session_state.current_step_bo += 1
                                    st.session_state.new_point_sampled_bo = True
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"提案点サンプリングでエラー: {e}")
                    else:
                        st.info("デモ最適化ステップが完了しました。")
                        st.markdown(
                            f"**デモ最適化された最大値:** `{np.max(st.session_state.Y_sample_bo):.4f}`"
                        )
                        max_idx = np.argmax(st.session_state.Y_sample_bo)
                        best_x = st.session_state.X_sample_bo[max_idx]
                        st.markdown(f"**デモ最適化されたX値:** `{best_x}`")

                    st.markdown("---")
                    st.subheader("ガウス過程回帰と獲得関数プロット")
                    # プロット
                    fig_bo, (ax1_bo, ax2_bo) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

                    # ガウス過程回帰の結果
                    # ax1_bo.plot(X_plot_bo, objective_function_dummy(X_plot_bo), 'r:', label='目的関数 (デモ)') # 真の関数は通常不明
                    ax1_bo.plot(st.session_state.X_sample_bo, st.session_state.Y_sample_bo, 'rx', markersize=10, label='観測点')
                    ax1_bo.plot(X_plot_bo, mu_s_bo, 'b-', label='予測平均')
                    ax1_bo.fill_between(X_plot_bo.flatten(), mu_s_bo - 1.96 * sigma_s_bo, mu_s_bo + 1.96 * sigma_s_bo, alpha=0.2, color='b', label='95% 信頼区間')
                    ax1_bo.set_ylabel(st.session_state.target_column)
                    ax1_bo.legend(loc='upper right')
                    ax1_bo.set_title("ガウス過程回帰")

                    # 獲得関数
                    ax2_bo.plot(X_plot_bo, ei_values_bo, 'g-', label='Expected Improvement')
                    # 最もEIが高い点を表示
                    ax2_bo.axvline(next_points_bo[0], color='k', linestyle='--', label=f'次の候補点: {next_points_bo[0][0]:.2f}')
                    ax2_bo.set_xlabel(st.session_state.feature_columns)
                    ax2_bo.set_ylabel("EI")
                    ax2_bo.legend(loc='upper right')
                    ax2_bo.set_title("獲得関数")
                    st.pyplot(fig_bo)

                except Exception as e:
                    st.error(f"ガウス過程回帰の実行中にエラーが発生しました: {e}")
                    st.info("データが数値のみで構成されているか、または十分な観測点があるか確認してください。")
            elif len(st.session_state.X_sample_bo) <= 1:
                st.warning("ガウス過程回帰を学習するには、少なくとも2つ以上の観測点が必要です。")
                st.info("「データの確認」タブでExcelデータをアップロードし、十分にデータがあることを確認してください。")
            
            # ✅ 確認用（開発中のみ）
            #st.write("🧪 bo_initialized:", st.session_state.bo_initialized)
            #st.write("🧪 current_step_bo:", st.session_state.current_step_bo)
            #st.write("🧪 len(X_sample_bo):", None if st.session_state.X_sample_bo is None else len(st.session_state.X_sample_bo))
            #st.write("✅ run_sampling_bo:", st.session_state.get("run_sampling_bo", False))
            #st.write("📊 X_sample:", st.session_state.X_sample_bo)
            #st.write("📊 Y_sample:", st.session_state.Y_sample_bo)
            #st.write("🔍 X range:", st.session_state.X_sample_bo.min(), "〜", st.session_state.X_sample_bo.max())
            #st.write("🔍 Y range:", st.session_state.Y_sample_bo.min(), "〜", st.session_state.Y_sample_bo.max())

        else:
            st.info("「データの確認」タブでExcelデータをアップロードし、サイドバーで目的変数と特徴量を選択してください。")
    else:
        st.info("チェックボックスをオンにして実験点の提案を開始してください。")






