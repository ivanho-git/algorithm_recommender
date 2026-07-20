import re

with open('original_paper.tex', 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Remove the placeholder blocks
# The blocks look like:
# % ------------------------------------------------
# % [INSERT FIGURE X HERE:
# ...
# % ------------------------------------------------
# We can use a regex to match them
pattern = r'% ------------------------------------------------\n% \[INSERT FIGURE.*?% ------------------------------------------------\n*'
content = re.sub(pattern, '', content, flags=re.DOTALL)

# 2. Uncomment \includegraphics
content = re.sub(r'% \\includegraphics', r'\\includegraphics', content)
content = re.sub(r'% \\hfill', r'\\hfill', content)

with open('original_paper.tex', 'w', encoding='utf-8') as f:
    f.write(content)

print("Done uncommenting and removing placeholders.")
