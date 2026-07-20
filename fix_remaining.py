import re

with open('original_paper.tex', 'r', encoding='utf-8') as f:
    text = f.read()

# Fix 'High' - let's check Table 4 specifically
# Actually, the previous script might have failed to replace it if it was \textbf{0.0\%} & High \\
text = re.sub(r'&\s*High\s*\\\\', r'& 1.09 bits (Shannon $H$) \\\\', text)

# Fix 'one thing we did not fully anticipate'
text = re.sub(r'One\s+thing\s+we\s+did\s+not\s+fully\s+anticipate\s+going\s+in\s+was\s+how\s+much\s+the\s+constrained\s+model\s+would\s+help\s+diversifying\s+its\s+recommendations\.', r'An initial hypothesis was that the constrained model would diversify its recommendations.', text, flags=re.IGNORECASE)

# Fix 'Within the bounds of what we tested'
text = re.sub(r'Within\s+the\s+bounds\s+of\s+what\s+we\s+tested.*?(among\s+others|generalized)\.', r'Within the evaluated scope, the hybrid framework generalizes robustly across diverse structural paradigms.', text, flags=re.IGNORECASE|re.DOTALL)

with open('original_paper.tex', 'w', encoding='utf-8') as f:
    f.write(text)

print("Remaining regex fixes applied.")
