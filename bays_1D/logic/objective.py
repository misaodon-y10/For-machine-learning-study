import numpy as np

def objective_function_dummy(x, noise_std=0.08, seed_noise=None):
    """
    ゲーム用：初期点は100未満、真の最大(≈6.37)の極狭領域だけ100。
    - GPが学習しやすい滑らかな形状
    - 6.5近傍はノイズ↑（人間の勘を撹乱）
    - 最適近傍はノイズ↓（到達時は安定して100）
    返り値：0〜100（クリップ）
    """
    x = np.array(x).reshape(-1, 1)[:, 0]
    rng = np.random.default_rng(seed_noise) if seed_noise is not None else np.random.default_rng()

    c = 6.37
    base   = 12.0 - 0.22*(x - c)**2 - 0.52*np.maximum(0, x - c)**2
    wiggle = 0.30*np.sin(7.0*x + 0.6) + 0.12*np.sin(11.0*x + 1.4)
    y = base + wiggle

    # 最適だけを持ち上げる超局所バンプ（ここを細くするほど“100ゾーン”は狭い）
    opt_bump = 1.35 * np.exp(-0.5*((x - c)/0.08)**2)
    y += opt_bump

    # ヘテロスケノイズ：6.5近傍↑、最適近傍↓
    bump65  = np.exp(-0.5*((x - 6.5)/0.18)**2)
    nearopt = np.exp(-0.5*((x - c)/0.09)**2)
    hetero  = 0.55 + 1.5*bump65 - 0.35*nearopt
    y_noisy = y + rng.normal(0.0, noise_std*np.clip(hetero, 0.2, None), size=x.shape)

    # スケーリング（最適だけ100に届く、周辺は95〜99で頭打ちしにくい）
    y_scaled = (y_noisy + 10) / 25 * 100
    return np.clip(y_scaled, 0, 100)
