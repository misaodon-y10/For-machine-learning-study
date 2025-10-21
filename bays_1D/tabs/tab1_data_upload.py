import streamlit as st
import pandas as pd
import plotly.express as px

def render():
    st.header("データの確認")
    
    uploaded_file = st.file_uploader("Excelファイルをアップロードしてください", type=["xlsx", "xls"])
    
    if uploaded_file is not None:
        try:
            df = pd.read_excel(uploaded_file)
            st.session_state.uploaded_data = df
            st.success("ファイルを正常に読み込みました。")
            st.dataframe(df)

            # 特徴量と目的変数選択の初期化
            all_columns = df.columns.tolist()
            if 'Yield' in all_columns:
                default_target_idx = all_columns.index('Yield')
            else:
                default_target_idx = 0
            
            st.session_state.target_column = st.sidebar.selectbox(
                "目的変数 (Y) の列を選択", 
                all_columns, 
                index=default_target_idx,
                key="tab1_target_col"
            )

            # 特徴量 (X) の選択 (ここでは単一選択のまま)
            feature_candidates = [col for col in all_columns if col != st.session_state.target_column]
            if 'raw_material_1' in feature_candidates:
                default_feature_idx = feature_candidates.index('raw_material_1')
            elif feature_candidates:
                default_feature_idx = 0
            else:
                default_feature_idx = -1 # No features available

            if default_feature_idx != -1:
                st.session_state.feature_columns = st.sidebar.selectbox(
                    "特徴量 (X) の列を選択", 
                    feature_candidates,
                    index=default_feature_idx,
                    key="tab1_feature_col"
                )
            else:
                st.session_state.feature_columns = None
                st.sidebar.warning("特徴量として選択可能な列がありません。")

            # Xの範囲を読み込んだデータから自動設定
            if st.session_state.feature_columns:
                st.session_state.x_min_bo = float(st.session_state.uploaded_data[st.session_state.feature_columns].min())
                st.session_state.x_max_bo = float(st.session_state.uploaded_data[st.session_state.feature_columns].max())
            else:
                st.session_state.x_min_bo = -5.0
                st.session_state.x_max_bo = 5.0 # デフォルト値に戻す


            # プロット用のカラム選択 (散布図)
            if len(all_columns) >= 3:
                st.subheader("散布図の表示")
                # サイドバーの選択と競合しないようにキーを設定
                x_col_plot = st.selectbox("X軸の列を選択", all_columns, index=min(1, len(all_columns)-1), key="x_col_plot")
                y_col_plot = st.selectbox("Y軸の列を選択", all_columns, index=min(2, len(all_columns)-1), key="y_col_plot")
                z_col_plot = st.selectbox("Z軸の列を選択", all_columns, index=min(3, len(all_columns)-1), key="z_col_plot")
                color_col_plot = st.selectbox("色の列を選択", all_columns, index=min(0, len(all_columns)-1), key="color_col_plot")
                
                if x_col_plot and y_col_plot and z_col_plot and color_col_plot:
                    try:
                        fig = px.scatter_3d(df, x=x_col_plot, y=y_col_plot, z=z_col_plot, color=color_col_plot,
                                            labels={x_col_plot: x_col_plot, y_col_plot: y_col_plot, z_col_plot: z_col_plot, color_col_plot: color_col_plot})
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        st.error(f"散布図の作成中にエラーが発生しました: {e}")
                        st.info("選択された列に非数値データが含まれていないか確認してください。")
            else:
                st.info("散布図を表示するには3つ以上の列が必要です。")

            # データ読み込み完了時にBOのサンプルデータを初期化
            if st.session_state.feature_columns and st.session_state.target_column:
                st.session_state.X_data_bo = st.session_state.uploaded_data[[st.session_state.feature_columns]].values.astype(float)
                st.session_state.Y_data_bo = st.session_state.uploaded_data[st.session_state.target_column].values.astype(float)

                if not st.session_state.get("bo_initialized", False):
                    st.session_state.X_sample_bo = st.session_state.X_data_bo.copy()
                    st.session_state.Y_sample_bo = st.session_state.Y_data_bo.copy()
                    st.session_state.bo_initialized = True  # ← フラグを忘れずONに

                # ✅ サンプル数に基づいて current_step_bo を同期
                if st.session_state.X_sample_bo is not None:
                    st.session_state.current_step_bo = st.session_state.X_sample_bo.shape[0]
                else:
                    st.session_state.current_step_bo = 0
        except Exception as e:
            st.error(f"ファイルの読み込み中にエラーが発生しました: {e}")
            st.info("Excelファイルが破損していないか、または正しい形式か確認してください。")
    elif st.session_state.uploaded_data is not None:
        # ファイルがアップロード済みだが、再度アップロードはされていない場合
        st.dataframe(st.session_state.uploaded_data)
        # プロット用のカラム選択（キーを変えて表示）
        all_columns = st.session_state.uploaded_data.columns.tolist()
        if len(all_columns) >= 3:
            st.subheader("散布図の表示")
            x_col_plot = st.selectbox("X軸の列を選択", all_columns, index=min(1, len(all_columns)-1), key="x_col_plot_exist")
            y_col_plot = st.selectbox("Y軸の列を選択", all_columns, index=min(2, len(all_columns)-1), key="y_col_plot_exist")
            z_col_plot = st.selectbox("Z軸の列を選択", all_columns, index=min(3, len(all_columns)-1), key="z_col_plot_exist")
            color_col_plot = st.selectbox("色の列を選択", all_columns, index=min(0, len(all_columns)-1), key="color_col_plot_exist")
            
            if x_col_plot and y_col_plot and z_col_plot and color_col_plot:
                try:
                    fig = px.scatter_3d(st.session_state.uploaded_data, x=x_col_plot, y=y_col_plot, z=z_col_plot, color=color_col_plot,
                                        labels={x_col_plot: x_col_plot, y_col_plot: y_col_plot, z_col_plot: z_col_plot, color_col_plot: color_col_plot})
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.error(f"散布図の作成中にエラーが発生しました: {e}")
                    st.info("選択された列に非数値データが含まれていないか確認してください。")
        else:
            st.info("散布図を表示するには3つ以上の列が必要です。")
