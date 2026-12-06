# Critical literature synthesis (2026-12-05)

Purpose: replace the five-reference Introduction with a genuine Related Work section, and make the positioning precise. All entries are real works; venue/identifier checked against public records on 2026-12-05. Preprints are labelled as such.

## 1. Foundations and the limits of marginal validity

Conformal prediction (CP) converts any black-box predictor into a finite-sample valid prediction set under exchangeability [Vovk et al. 2005; Lei et al. 2018]. The guarantee is *marginal*, which is exactly the gap this project studies: an interval can be correct on average and still fail locally after a volatility change. Two lines of work make the limit precise. Barber et al. [2023] replace exchangeability with weighted quantiles under non-exchangeable sequences (NexCP); Barber et al. [2021] prove that exact distribution-free *conditional* coverage is impossible in finite samples. Together they explain why we should not expect a universal local-coverage fix from a single threshold, and why a diagnostic of *where* calibration memory helps is a legitimate research question.

## 2. Time-series CP: refresh the calibration set or re-estimate the future score

Because exchangeability fails for dependent data, time-series CP splits into two main engineering routes. CF-RNN extends inductive CP to multi-horizon RNN forecasts under minimal exchangeability assumptions [Stankevičiūtė et al. 2021]. EnbPI wraps bootstrap ensembles and uses out-of-bag residual windows, giving approximately valid marginal coverage under strong mixing without refitting [Xu & Xie 2021]. SPCI goes further by treating the *future* nonconformity quantile as a quantile-regression target, obtaining asymptotic conditional coverage by exploiting residual dependence [Xu & Xie 2023]. A recent systematic review [Stocker et al. 2025] organises these into trajectory-exchangeability, refresh/ensemble, adaptive-coverage and reweighting families, and benchmarks them on mean shifts and GARCH(1,1) errors. Common to all three methods is that the calibration memory is either a sliding window or a learned function of residuals; none crosses the *forecaster's* context with the *calibrator's* memory parameter.

## 3. Online adaptive calibration: the target level as a learned state

ACI makes the miscoverage level an online state, $\alpha_{t+1}=\alpha_t+\gamma(1\{Y_t\notin C_t\}-\alpha)$, and guarantees long-run coverage for arbitrary sequences [Gibbs & Candès 2021]. Its step size controls adaptation speed, hence an effective memory of order $1/\gamma$. DtACI learns the step size itself and obtains small regret over arbitrary local windows [Gibbs & Candès 2024]; AgACI aggregates several $\gamma$ experts with a Bernstein online aggregation rule and analyses efficiency under exchangeable and autoregressive errors [Zaffran et al. 2022]. Conformal PID recasts the problem as PID control, combining quantile tracking, a coverage-error integrator and a learned scorecaster, with deterministic long-run coverage [Angelopoulos et al. 2023]. Decaying-step-size online CP simultaneously achieves long-run coverage and per-time accuracy in stable regimes [Angelopoulos et al. 2024]. The strongly adaptive route (SAOCP) imports strongly adaptive online learning to obtain lifetime-dependent regret bounds for online conformal prediction [Bhatnagar et al. 2023]. This literature is the direct methodological background for our adaptive-memory crossing: it gives *parameterised* memory (gain, lifetime) rather than only a window, but it treats the forecaster as fixed.

## 4. Neural forecaster calibration and the geometry of the score

Modern neural networks are systematically miscalibrated in the classification sense [Guo et al. 2017], which motivated conformalised quantile regression (CQR) as a way to obtain heteroscedastic, valid intervals around neural quantile predictors [Romano et al. 2019]. For time series, NCC learns a conformal controller with multi-view encoders and monotonicity constraints, reporting long-run coverage [Li & Rodríguez 2025]. AdaptNC jointly adapts nonconformity-score parameters and the threshold, using a replay buffer to stabilise coverage during transitions [Tumu et al. 2026]. Retrospective adjustment rewrites past predictions when new data arrive, speeding recalibration [Jun & Ohn 2026]. These works adapt *the score function* or *the threshold*; they do not ask whether the neural scale predictor's own current response interacts with the score memory, nor do they separate shock entry from recovery.

## 5. Volatility-specific correction: the closest neighbour

GARCH-type models remain the efficiency benchmark for heteroscedastic financial intervals (Engle 1982; Bollerslev 1986). VCPI applies a GARCH correction to time-series foundation-model scales and compares its intervals with ACI-style quantile tracking, but fixes predictor context 256 and calibration window 256 and analyses the first step after an upward jump; it does not study recovery, does not cross context with score-window length, and does not decompose the two pathways [Cho & Matteson 2026]. Our project therefore does not claim to replace VCPI; it isolates a different question that VCPI's fixed design cannot answer.

## 6. Gap and positioning (one paragraph for the report)

The existing literature supplies (i) valid marginal or long-run coverage under dependence, (ii) parameterised calibration memory, and (iii) neural-scale correction. What it does not supply is a *factorial* analysis in which the forecaster's current scale response and the calibrator's historical score memory are crossed on identical trajectories, with shock entry and recovery analysed separately, and with the calibrator's memory parameter varied for strong adaptive methods. This project fills that specific gap. Its contribution is a bounded mechanism diagnosis, not a new conformal algorithm or a coverage guarantee; the closest prior work [Cho & Matteson 2026] is explicitly cited and differentiated.

## Reference list (22 items)

1. Vovk, V., Gammerman, A., & Shafer, G. *Algorithmic Learning in a Random World*. Springer, 2005.
2. Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. Distribution-Free Predictive Inference for Regression. *JASA* 113(523):1094-1111, 2018.
3. Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. Conformal Prediction Beyond Exchangeability. *Annals of Statistics* 51(2):816-845, 2023.
4. Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. The Limits of Distribution-Free Conditional Predictive Inference. *Information and Inference* 10(2):455-482, 2021.
5. Stankevičiūtė, K., Alaa, A. M., & van der Schaar, M. Conformal Time-Series Forecasting. *NeurIPS* 34, 2021.
6. Xu, C., & Xie, Y. Conformal Prediction Interval for Dynamic Time-Series. *ICML*, PMLR 139:11559-11569, 2021.
7. Xu, C., & Xie, Y. Sequential Predictive Conformal Inference for Time Series. *ICML*, PMLR 202:38707-38727, 2023.
8. Stocker, T., Małgorzewicz, S., Fontana, M., & Ben Taieb, S. A Gentle Introduction to Conformal Time Series Forecasting. arXiv:2511.13608, 2025.
9. Gibbs, I., & Candès, E. J. Adaptive Conformal Inference Under Distribution Shift. *NeurIPS* 34:1660-1672, 2021.
10. Gibbs, I., & Candès, E. J. Conformal Inference for Online Prediction with Arbitrary Distribution Shifts. *JMLR* 25(162):1-36, 2024.
11. Zaffran, M., Féron, O., Goude, Y., Josse, J., & Dieuleveut, A. Adaptive Conformal Predictions for Time Series. *ICML*, PMLR 162:25034-25066, 2022.
12. Angelopoulos, A. N., Candès, E. J., & Tibshirani, R. J. Conformal PID Control for Time Series Prediction. *NeurIPS* 36:23047-23074, 2023.
13. Angelopoulos, A. N., Barber, R. F., & Bates, S. Online Conformal Prediction with Decaying Step Sizes. *ICML*, arXiv:2402.01139, 2024.
14. Bhatnagar, A., Wang, H., Xiong, C., & Bai, Y. Improved Online Conformal Prediction via Strongly Adaptive Online Learning. *ICML*, 2023.
15. Romano, Y., Patterson, E., & Candès, E. J. Conformalized Quantile Regression. *NeurIPS* 32:3543-3553, 2019.
16. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. On Calibration of Modern Neural Networks. *ICML*, PMLR 70:1321-1330, 2017.
17. Li, R., & Rodríguez, A. Neural Conformal Control for Time Series Forecasting. *AAAI* 39(17):18439-18447, 2025.
18. Jun, J., & Ohn, I. Online Conformal Inference with Retrospective Adjustment for Faster Adaptation to Distribution Shift. arXiv:2511.04275, 2026.
19. Tumu, R., Singh, A., & Mangharam, R. AdaptNC: Adaptive Nonconformity Scores for Conformal Prediction under Distribution Shift. arXiv:2602.01629, 2026.
20. Cho, J. B., & Matteson, D. S. Volatility-Corrected Prediction Intervals. arXiv:2610.31621, 2026.
21. Engle, R. F. Autoregressive Conditional Heteroskedasticity with Estimates of the Variance of United Kingdom Inflation. *Econometrica* 50(4):987-1007, 1982.
22. Bollerslev, T. Generalized Autoregressive Conditional Heteroskedasticity. *Journal of Econometrics* 31(3):307-327, 1986.
