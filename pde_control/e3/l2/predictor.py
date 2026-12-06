"""Free W1 candidate scores and the frozen-score interface shared by L3/L4."""
from __future__ import annotations

DEFINITIONS = {
    "path_distance": "1 minus argmin t on t=0,.1,...,1, K(t)=K_old+t*(K_LR-K_old). Exact ties use largest t. All path points must be finite.",
    "relative_increment": "(Jhat(K_LR)-Jhat_MA(K_LR))/(Jhat_MA(K_old)-Jhat_MA(K_LR)); denominator must be positive and exceed 1e-10 times max(abs(MA_old),abs(MA_LR)). Signed numerator retained.",
    "high_state_along_loss": "1 minus pooled kappa of largest state-norm quartile at t=0 under K_LR. Kappa=sum(r dot Jbar delta)/sum(||Jbar delta||^2) over resolved points. Stable state-index tie break. Resolution floor=1e-6*A_RMS*||Jbar||_F.",
}
