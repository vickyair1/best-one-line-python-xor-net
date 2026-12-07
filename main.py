"""Best One Line of Python: writes the entry line to /output/entry.txt.

The line is a complete 2-2-2 sigmoid network trained by finite
differences to add two bits: one output learns the sum (a XOR b), the
other learns the carry (a AND b), sharing the same two hidden units.
Executed, it prints the learned [sum, carry] table for all four input
pairs, then two ASCII maps of its own decision boundaries (sum first,
carry second). This program only emits the line -- the gate assert
below keeps the emitted text a single line inside the competition's
1-500 character limit.

How the line works:
Training uses finite differences: each of the twelve weights is
nudged by +0.1, the increase in squared error against the targets
(a^b, a&b) is measured, and the weight steps downhill proportionally,
repeated 900 times until binary addition is learned. The drawing
then samples the trained network on a 12x12 grid over the input
square, printing '#' where an output exceeds 0.5 and '.' elsewhere:
the sum map shows the diagonal band of exactly-one-input-high, the
carry map shows the corner triangle where both inputs are high.
"""

import os

LINE = r"""s=lambda z:1/(1+3**-z);A=[(0,0),(0,1),(1,0),(1,1)];O=lambda w,a,b:(s(w[6]*(p:=s(w[0]*a+w[1]*b+w[2]))+w[7]*(q:=s(w[3]*a+w[4]*b+w[5]))+w[8]),s(w[9]*p+w[10]*q+w[11]));L=lambda w:sum((o[0]-(a^b))**2+(o[1]-(a&b))**2 for a,b in A if(o:=O(w,a,b)));w=[1,2,-1,0]*3;[w:=[a-20*(L(w[:k]+[a+.1]+w[k+1:])-L(w))for k,a in enumerate(w)]for _ in range(900)];M=lambda k:[''.join('.#'[O(w,i/11,j/11)[k]>.5]for i in range(12))for j in range(11,-1,-1)];print([[*map(round,O(w,a,b))]for a,b in A],*M(0),*M(1),sep='\n')"""

assert "\n" not in LINE and 1 <= len(LINE) <= 500, "gate: one line, 1-500 chars"

os.makedirs("/output", exist_ok=True)
with open("/output/entry.txt", "w", encoding="utf-8") as f:
    f.write(LINE)
