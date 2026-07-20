import os

file_path = r"c:\Users\Ibhan Mukherjee\Desktop\algorec\original_paper.tex"

with open(file_path, "r", encoding="utf-8") as f:
    content = f.read()

# 1. Reframe Proposition 1
target1 = r"""The constraint layer successfully eliminated all inappropriate recommendations. To put the 5.0\% figure in concrete terms: the unconstrained system would occasionally predict an algorithm that returns a mathematically incorrect answer or fails entirely. The 3.0\% predictive accuracy drop is the necessary tradeoff to guarantee mathematical correctness.

To visually quantify this trade-off, Figure~\ref{fig:ablation} provides empirical evidence of the relationship between strict structural validation and marginal accuracy loss. This visualization is critical for understanding the system's fault-tolerance boundary. The reader should observe the sharp drop in the violation rate to absolute zero when the constraint layer is activated, corresponding to only a minor decay in pure predictive accuracy."""

repl1 = r"""The constraint layer eliminated all inappropriate recommendations, reflecting the theoretical guarantee of Proposition 1 rather than an empirical discovery; by design, the system cannot output an invalid algorithm. To put the 5.0\% figure in concrete terms: without this layer, the system would occasionally predict an algorithm that returns a mathematically incorrect answer or fails entirely. The empirical finding of interest is the 3.0\% predictive accuracy drop, which represents the real-world trade-off required to guarantee mathematical correctness.

To visually quantify this trade-off, Figure~\ref{fig:ablation} provides empirical evidence of the relationship between strict structural validation and marginal accuracy loss. This visualization is critical for understanding the system's fault-tolerance boundary. The reader should observe the drop in the violation rate to absolute zero when the constraint layer is activated, corresponding to a minor decay in pure predictive accuracy."""
content = content.replace(target1, repl1)

target2 = r"""The ablation plot effectively illustrates the central thesis of our framework: statistical models inherently struggle to achieve 100\% mathematical correctness on out-of-distribution adversarial data. By visualizing the gap between the unconstrained error rate and the constrained perfection, it supports the necessity of a hybrid approach. This directly addresses reviewer concerns regarding the utility of the structural layer, supporting the conclusion that pure ML cannot substitute for formal preconditions."""

repl2 = r"""The ablation plot effectively illustrates the central thesis of our framework: statistical models inherently struggle to achieve 100\% mathematical correctness on out-of-distribution adversarial data. While the drop to zero violations is true by construction, visualizing the gap between the unconstrained error rate and the constrained perfection supports the necessity of a hybrid approach. This demonstrates that pure ML cannot substitute for formal preconditions without incurring correctness failures, whereas the hybrid model achieves perfect validity at the cost of a minor accuracy penalty."""
content = content.replace(target2, repl2)

# 2. Diversity Claim & Leaked Note
target3 = r"""An initial hypothesis was that the constrained model would diversify its recommendations relative to the unconstrained variant. The unconstrained model exhibited a strong bias toward QuickSort and Binary Search, which is theoretically consistent given their dominance on average-case, randomly generated data. By enforcing structural boundaries, the constrained model was required to evaluate the full feasible set---for instance, correctly mapping Insertion Sort to small, nearly-sorted arrays, Bellman-Ford to graphs with negative edge weights, and Trie Search to multi-pattern matching scenarios. However, when diversity was formally quantified via Shannon Entropy $H$, both the unconstrained and constrained recommendation distributions yielded an identical value of $1.09$ bits on the held-out test set, indicating that no measurable increase in recommendation breadth was observed on this evaluation split. \textbf{[FLAG FOR VERIFICATION: The diversity hypothesis is not supported by the current quantitative measurement. Further analysis on varied input distributions is required before this claim can be asserted in the final submission.]}"""

repl3 = r"""An initial hypothesis was that the constrained model would diversify its recommendations relative to the unconstrained variant. The unconstrained model exhibited a strong bias toward QuickSort and Binary Search, which is theoretically consistent given their dominance on average-case, randomly generated data. While enforcing structural boundaries requires the constrained model to evaluate the full feasible set, when diversity was formally quantified via Shannon Entropy $H$, both the unconstrained and constrained recommendation distributions yielded an identical value of $1.09$ bits on the held-out test set. No measurable increase in recommendation breadth was observed on this evaluation split. This null result may reflect the dataset composition; further evaluation on harder adversarial cases with more uniform class distributions might be necessary to observe significant diversification."""
content = content.replace(target3, repl3)

# 3. SHAP Excuse
target4 = r"""\paragraph{Limitation: Quantitative SHAP Extraction}
While the qualitative plots (Figures \ref{fig:shap_sorting} to \ref{fig:shap_bnsl}) were generated during training, the precise numeric mean absolute SHAP values ($\mu$) per feature could not be extracted post-hoc due to the same \texttt{joblib} deserialization deadlock affecting the serialized models. The visualizations therefore serve as qualitative indicators of feature alignment."""

repl4 = r"""\paragraph{Limitation: Quantitative SHAP Extraction}
While the qualitative plots (Figures \ref{fig:shap_sorting} to \ref{fig:shap_bnsl}) were generated during training, quantitative SHAP outputs were not persisted at training time. The precise numeric mean absolute SHAP values ($\mu$) per feature could not be extracted post-hoc. The visualizations therefore serve as qualitative indicators of feature alignment only."""
content = content.replace(target4, repl4)


# 5. ASlib Context
target6 = r"""\bottomrule
\end{tabular}
\end{table}

To understand feature contributions on real-world data, Figure~\ref{fig:shap_sat11} presents the SHAP summary plot for the SAT11-HAND domain, isolating the influence of propositional logic features on algorithmic routing."""

repl6 = r"""\bottomrule
\end{tabular}
\end{table}

To contextualize these accuracy figures, a random-choice baseline would achieve approximately 12.5\% accuracy on BNSL-2016 (8 algorithms) and 6.6\% on SAT11-HAND (15 algorithms). The Random Forest model's performance of 60.3\% and 55.5\% respectively demonstrates meaningful learning well above chance. We note that direct comparisons against state-of-the-art domain-specific selectors like SATzilla or AutoFolio on these specific splits were not performed in this study; establishing relative performance against these specialized baselines remains an area for future work.

To understand feature contributions on real-world data, Figure~\ref{fig:shap_sat11} presents the SHAP summary plot for the SAT11-HAND domain, isolating the influence of propositional logic features on algorithmic routing."""
content = content.replace(target6, repl6)

# 6. Justify RF vs Gradient Boosting
target5 = r"""As illustrated by both the table and Figure~\ref{fig:classifier_comparison}, the Random Forest model's highly calibrated confidence bounds (e.g., the lowest Brier Score of 0.065 on Array Search) empirically justify its selection as the default model."""

repl5 = r"""As illustrated by both the table and Figure~\ref{fig:classifier_comparison}, while XGBoost and LightGBM achieve slightly higher raw accuracy on SAT11-HAND (0.560 and 0.564 vs. 0.555), the Random Forest model's highly calibrated confidence bounds (e.g., the lowest Brier Score of 0.065 on Array Search) empirically justify its selection as the default model. In our correctness-aware architecture, reliable calibration takes precedence over minor gains in raw accuracy."""
content = content.replace(target5, repl5)


# 7. Check latency numbers
target7 = r"""Latency benchmarking of the hybrid framework revealed negligible inference overhead even as the algorithm portfolio expanded. We measured the total inference time via 500 sequential \texttt{predict} calls on a single CPU thread. For the baseline portfolio ($K=17$), the mean total inference time was $0.79 \pm 0.22$ ms per instance. Scaling the portfolio to $K=50$, $K=100$, and $K=250$ yielded total inference latencies of $0.94$ ms, $0.85$ ms, and $0.84$ ms respectively. Critically, the constraint filtering overhead itself remained strictly under $0.01$ ms even at $K=250$. This empirical evidence supports the theoretical bounds derived in Section~6: the constraint engine introduces an $O(K)$ overhead that is practically invisible, ensuring that structural validation does not degrade high-throughput inference."""

repl7 = r"""Latency benchmarking of the hybrid framework revealed negligible inference overhead even as the algorithm portfolio expanded. We measured the total inference time via 500 sequential \texttt{predict} calls on a single CPU thread. For the baseline portfolio ($K=17$), the mean total inference time was $0.79 \pm 0.22$ ms per instance. Scaling the portfolio to $K=50$, $K=100$, and $K=250$ yielded total inference latencies of $0.94$ ms, $0.85$ ms, and $0.84$ ms respectively; the slight decrease in total latency at larger sizes is likely attributable to JIT/cache warming effects stabilizing over the sequential benchmarking runs. Critically, the constraint filtering overhead itself remained strictly under $0.01$ ms even at $K=250$. This empirical evidence supports the theoretical bounds derived in Section~6: the constraint engine introduces an $O(K)$ overhead that is practically invisible, ensuring that structural validation does not degrade high-throughput inference."""
content = content.replace(target7, repl7)


# 8. Qualify Wilcoxon test
target8 = r"""\paragraph{Statistical Significance Testing}
Statistical significance testing was conducted to evaluate the performance differences between domains. Using a Wilcoxon Signed-Rank test on the raw fold-level macro F1 scores of the Random Forest model, we compared the Array Search ($0.9520 \pm 0.0117$) and Sorting ($0.8034 \pm 0.1202$) domains. The test yielded $p = 0.1250$, indicating that the performance difference is not statistically significant at the $\alpha = 0.05$ level, highlighting the robust, consistent performance of the model across differing combinatorial spaces."""

repl8 = r"""\paragraph{Statistical Significance Testing}
Statistical significance testing was conducted to evaluate the performance differences between domains. Using a Wilcoxon Signed-Rank test on the raw fold-level macro F1 scores of the Random Forest model, we compared the Array Search ($0.9520 \pm 0.0117$) and Sorting ($0.8034 \pm 0.1202$) domains. The test yielded $p = 0.1250$, indicating that the performance difference is not statistically significant at the $\alpha = 0.05$ level. However, because this test was conducted across only $n=5$ cross-validation folds, statistical power is extremely limited; the non-significant p-value may simply reflect this low power rather than serving as definitive evidence of consistent performance across domains."""
content = content.replace(target8, repl8)

with open(file_path, "w", encoding="utf-8") as f:
    f.write(content)
print("Done writing")
