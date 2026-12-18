# Early candidate elimination

Use paired synthetic seeds 128–151, held apart from the selection study.
For each of five fixed trend families train all four candidates to floor(25% of their
usual steps). Rank by validation macro NRMSE only. Continue either the top one
or top two with the same Adam state. With two finalists select by final validation
macro NRMSE. Finish the other runs solely for the four-finalist control.
Count dense training MACs, including eliminated candidates. Exclude validation,
activation costs and time. Keep the same hidden widths, initialization and batch
streams. Report pos80 first, then all other distributions. Average the five
families within each paired seed before bootstrapping. Do not tune after seeing test errors.
