with open('original_paper.tex', 'r', encoding='utf-8') as f:
    text = f.read()

import re

# Find the table block manually
start_idx = text.find("\\begin{table}[H]\n\\centering\n\\caption{Comparative Performance of ML Classifiers")
if start_idx != -1:
    end_idx = text.find("\\end{table}", start_idx)
    if end_idx != -1:
        end_idx += len("\\end{table}")
        
        new_table = """\\begin{table}[H]
\\centering
\\caption{Comparative Performance of ML Classifiers (Array Search \\& SAT11-HAND). Note: Metrics such as F1 and MCC were directly extracted from the serialized CSV benchmark artifacts.}
\\label{tab:classifier_comparison}
\\resizebox{\\textwidth}{!}{%
\\begin{tabular}{llccccccc}
\\toprule
\\textbf{Classifier} & \\textbf{Domain} & \\textbf{Accuracy} & \\textbf{Brier Score} & \\textbf{Precision} & \\textbf{Recall} & \\textbf{F1} & \\textbf{MCC} & \\textbf{ROC-AUC} \\\\
\\midrule
Random Forest & Array Search & 0.964 & 0.065 & 0.963 & 0.968 & 0.964 & 0.946 & 0.993 \\\\
Decision Tree & Array Search & 0.976 & 0.054 & 0.976 & 0.977 & 0.976 & 0.964 & 0.986 \\\\
SVM & Array Search & 0.954 & 0.080 & 0.951 & 0.963 & 0.955 & 0.933 & 0.991 \\\\
XGBoost & Array Search & 0.970 & 0.262 & 0.970 & 0.971 & 0.970 & 0.954 & 0.990 \\\\
LightGBM & Array Search & 0.964 & 0.106 & 0.965 & 0.963 & 0.964 & 0.945 & 0.992 \\\\
\\midrule
Random Forest & SAT11-HAND & 0.555 & 0.613 & 0.398 & 0.404 & 0.390 & 0.498 & 0.825 \\\\
Decision Tree & SAT11-HAND & 0.468 & 0.764 & 0.275 & 0.299 & 0.274 & 0.404 & 0.747 \\\\
SVM & SAT11-HAND & 0.486 & 0.706 & 0.365 & 0.356 & 0.345 & 0.423 & 0.759 \\\\
XGBoost & SAT11-HAND & 0.560 & 0.656 & 0.399 & 0.425 & 0.397 & 0.505 & 0.849 \\\\
LightGBM & SAT11-HAND & 0.564 & 0.694 & 0.425 & 0.410 & 0.402 & 0.508 & 0.828 \\\\
\\bottomrule
\\end{tabular}%
}
\\end{table}"""
        
        text = text[:start_idx] + new_table + text[end_idx:]
        with open('original_paper.tex', 'w', encoding='utf-8') as f:
            f.write(text)
        print("Table replaced successfully.")
    else:
        print("Could not find end of table.")
else:
    print("Could not find start of table.")
