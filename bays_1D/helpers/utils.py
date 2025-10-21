from sklearn.gaussian_process.kernels import *

# --- 1. ヘルパー関数の定義 ---
def get_kernel(kernel_type, length_scale=1.0, nu=1.5, periodicity=1.0):
    if kernel_type == "RBF":
        return RBF(length_scale=length_scale)
    elif kernel_type == "Constant + RBF":
        return ConstantKernel(1.0) * RBF(length_scale=length_scale)
    elif kernel_type == "White + RBF":
        return WhiteKernel(noise_level=1.0) + RBF(length_scale=length_scale)
    elif kernel_type == "Matern":
        return Matern(length_scale=length_scale, nu=nu)
    elif kernel_type == "ExpSineSquared":
        return ExpSineSquared(length_scale=length_scale, periodicity=periodicity)
    elif kernel_type == "RationalQuadratic":
        return RationalQuadratic(length_scale=length_scale)
    else:
        return RBF(length_scale=length_scale)

from scipy.stats import norm
import numpy as np

def expected_improvement(X, X_sample, Y_sample, gpr, xi=0.01):
    mu, sigma = gpr.predict(X, return_std=True)
    sigma = sigma.reshape(-1, 1)
    mu = mu.reshape(-1, 1)
    with np.errstate(divide='ignore'):
        imp = mu - np.max(Y_sample) - xi
        Z = imp / sigma
        ei = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
        ei[sigma == 0.0] = 0.0
    return ei

def propose_next_points(acquisition_func, X_plot, X_sample, Y_sample, gpr, num_proposals=1):
    acquisition_values = acquisition_func(X_plot, X_sample, Y_sample, gpr)
    
    # 獲得関数の値が高い順にソートし、上位N点を選択
    sorted_indices = np.argsort(acquisition_values.flatten())[::-1]
    
    # 既存のサンプル点と重ならないようにフィルタリング
    # ただし、厳密な重複回避は探索範囲が狭い場合に問題を起こす可能性があるので、
    # ここでは単純に上位N点を取得する。必要に応じて許容誤差範囲での重複排除ロジックを追加。
    
    # 既存のX_sampleに含まれる点を候補から除外 (厳密一致の場合)
    # これは計算コストが高い場合があるので、注意
    # existing_points_set = set(tuple(x) for x in X_sample.tolist())
    # unique_proposed_indices = []
    # for idx in sorted_indices:
    #     if tuple(X_plot[idx]) not in existing_points_set:
    #         unique_proposed_indices.append(idx)
    #     if len(unique_proposed_indices) == num_proposals:
    #         break
    # proposed_indices = np.array(unique_proposed_indices) if unique_proposed_indices else np.array([sorted_indices[0]]) # 見つからなければ最高点

    # シンプルに上位N点を選択
    proposed_indices = sorted_indices[:num_proposals]
    
    next_points = X_plot[proposed_indices]
    
    # 予測値と信頼区間も一緒に返す
    mu_next, sigma_next = gpr.predict(next_points, return_std=True)
    lower_bound = mu_next - 1.96 * sigma_next
    upper_bound = mu_next + 1.96 * sigma_next
    
    return next_points, mu_next, lower_bound, upper_bound
