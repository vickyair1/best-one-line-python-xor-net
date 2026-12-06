"""Best One Line of Python: writes the entry line to /output/entry.txt.

The line is a complete 2-2-1 sigmoid network trained on XOR by finite
differences; executed, it prints the learned truth table and an ASCII
map of its own decision boundary. This program only emits the line --
the gate assert below keeps the emitted text a single line inside the
competition's 1-500 character limit.
"""

import os

LINE = r'''s=lambda z:1/(1+2.71828**-z);A=[(0,0,0),(0,1,1),(1,0,1),(1,1,0)];O=lambda w,x,y:s(w[6]*s(w[0]*x+w[2]*y+w[4])+w[7]*s(w[1]*x+w[3]*y+w[5])+w[8]);L=lambda w:sum((O(w,x,y)-g)**2 for x,y,g in A);w=[1,2,-2,1,0,1,2,-1,0];[w:=[a-100*(L(w[:k]+[a+.01]+w[k+1:])-L(w))for k,a in enumerate(w)]for _ in range(400)];print({(x,y):round(O(w,x,y))for x,y,g in A});print('\n'.join(''.join('.#'[O(w,i/9,j/9)>.5]for i in range(-1,11))for j in range(10,-2,-1))) # a neural net learns XOR, then draws its decision boundary'''

assert "\n" not in LINE and 1 <= len(LINE) <= 500, "gate: one line, 1-500 chars"

os.makedirs("/output", exist_ok=True)
with open("/output/entry.txt", "w", encoding="utf-8") as f:
    f.write(LINE)
