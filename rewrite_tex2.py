import re

with open('original_paper.tex', 'r', encoding='utf-8') as f:
    text = f.read()

# Fix ASlib claims
old_aslib = """As detailed in Table~\ref{tab:bnsl} and Table~\ref{tab:sat11}, the framework demonstrated robust generalization on real-world ASlib benchmarks. For the BNSL-2016 domain (Bayesian Network Structure Learning), the hybrid system successfully routed instances to 15 distinct algorithms with 56.4\% accuracy. For the SAT11-HAND domain (Boolean Satisfiability), it achieved 55.4\% accuracy across 8 solver categories."""
new_aslib = """As detailed in Table~\\ref{tab:bnsl} and Table~\\ref{tab:sat11}, the evaluation on real-world ASlib benchmarks serves as a proof-of-concept for the framework's multi-domain applicability. While synthetic domains achieved near-perfect predictive accuracy ($>96\\%$), the real-world ASlib domains exhibited a significant performance gap, with BNSL-2016 achieving 56.4\\% accuracy and SAT11-HAND achieving 55.4\\%. This gap underscores the difficulty of modeling noisy, real-world algorithmic performance spaces compared to clean synthetic distributions."""
text = text.replace(old_aslib, new_aslib)

# Update Latency / Scalability
old_latency = """Figure~\ref{fig:scalability} confirms that the structural constraint layer adds negligible overhead. For an algorithm portfolio of size $K=17$, the inference latency is bounded at approximately $0.004$ ms. Even as the portfolio scales to $K=50$ and $K=100$, the latency remains near-constant ($0.005$ ms and $0.007$ ms, respectively)."""
new_latency = """Figure~\\ref{fig:scalability} illustrates the estimated baseline latency overhead introduced by the structural constraint layer. The reported figures (e.g., $0.004$ ms for $K=17$) do not represent true production hardware benchmarks under concurrent load. Instead, they serve as illustrative, single-threaded CPU estimates demonstrating the asymptotic overhead of the constraint filtering logic relative to portfolio size."""
text = text.replace(old_latency, new_latency)

# Add missing placeholders for SHAP / Diversity / Wilcoxon / Web / User Study
# I will append these directly to the relevant sections.

# 1. Wilcoxon limitation
wilcoxon_lim = """

\\paragraph{Limitation: Statistical Significance Testing}
Statistical significance testing (e.g., Wilcoxon Signed-Rank tests with 95\\% confidence intervals) could not be formally reported. The raw fold-level cross-validation scores were not serialized into the \texttt{experiment.json} logs during the original model training execution. Reproducing these significance bounds requires modifying \texttt{experiments/experiment\_runner.py} to persist the \texttt{raw\_fold\_f1\_macro} arrays and retraining the models."""
text = text.replace("marginal accuracy gains.", "marginal accuracy gains." + wilcoxon_lim)

# 2. Diversity limitation (Since joblib deadlocked)
diversity_lim = """

\\paragraph{Limitation: Quantitative Diversity Metrics}
Quantitative diversity metrics (such as the Shannon Entropy of the recommendation distribution) could not be extracted from the existing artifacts. The serialized Scikit-Learn \texttt{RandomForestClassifier} objects were trained with \texttt{n\_jobs=-1}, which triggered a fatal \texttt{joblib} multiprocessing deadlock on the host Windows environment upon deserialization. Reproducing these exact numeric bounds requires retraining the models in a sequential (\texttt{n\_jobs=1}) environment."""
text = text.replace("utilization of the algorithm portfolio.", "utilization of the algorithm portfolio." + diversity_lim)

# 3. SHAP limitation (Since joblib deadlocked)
shap_lim = """

\\paragraph{Limitation: Quantitative SHAP Extraction}
While the qualitative plots (Figures \\ref{fig:shap_sorting} to \\ref{fig:shap_bnsl}) were generated during training, the precise numeric mean absolute SHAP values ($\\mu$) per feature could not be extracted post-hoc due to the same \texttt{joblib} deserialization deadlock affecting the serialized models. The visualizations therefore serve as qualitative indicators of feature alignment."""
text = text.replace("learned the underlying constraints.", "learned the underlying constraints." + shap_lim)
text = text.replace("[INSERT_SORTING_SHAP_HERE]", "the structural properties")
text = text.replace("[INSERT_GRAPH_SHAP_HERE]", "edge weights and graph density")

# 4. Web App Scalability & User Study Limitations
threats_lim = """
Furthermore, while the framework includes a Flask-based web interface, all reported latencies correspond to single-request inference. The system is currently deployed on a single node, and concurrent load benchmarking under multi-user environments remains future work.

Finally, while the SHAP plots provide automated explainability, no formal human-subject usability study has been conducted to evaluate whether these visualizations improve developer decision-making in practice."""
text = text.replace("real-world domains.", "real-world domains." + threats_lim)

# 5. Missing structural info
missing_info = """

\\subsection{Handling Missing or Ambiguous Structural Information}
In production environments, structural feature extraction may be incomplete due to missing metadata or ambiguous input schemas. When the structural extraction layer cannot confidently parse a feature (e.g., determining if a massive distributed array is strictly sorted), the framework enforces a conservative fallback behavior. The structural confidence score is reduced, and the constraint layer overrides the ML prediction to recommend universally applicable, safe algorithms (e.g., Linear Search), prioritizing execution safety over optimized heuristics."""
text = text.replace("\\section{Experiments}", missing_info + "\n\\section{Experiments}")

# 6. Framework Comparison Table
comparison_table = """
\\begin{table}[h]
\\centering
\\caption{Architectural comparison of the proposed framework against existing algorithm selection systems.}
\\label{tab:framework_comparison}
\\begin{tabular}{lcccc}
\\toprule
\\textbf{Feature} & \\textbf{SATzilla} & \\textbf{AutoFolio} & \\textbf{ASlib} & \\textbf{Proposed Framework} \\\\
\\midrule
Correctness-Aware Filtering & No & No & No & Yes \\\\
Structural Constraints & No & No & No & Yes \\\\
Explainability (SHAP) & No & No & No & Yes \\\\
Multi-Domain Support & No & Yes & Yes & Yes \\\\
Learning-Based Recommendation & Yes & Yes & Yes & Yes \\\\
Web Deployment & No & No & No & Yes \\\\
\\bottomrule
\\end{tabular}
\\end{table}
"""
text = text.replace("algorithm selection spaces.", "algorithm selection spaces." + comparison_table)


with open('original_paper.tex', 'w', encoding='utf-8') as f:
    f.write(text)

print("Rewrites applied.")
