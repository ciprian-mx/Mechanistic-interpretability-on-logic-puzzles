For the Mechanistic Interpretability of the LLM on logical puzzles, multiple methods will be deployed to piece together all the information that we can generate so we can better understand the inner workings of the model:
- Linear probing
- Logit lens / tuned lens
- Analiza tiparelor de atenție
- Direct logit attribution
- Sparse autoencoders (SAE) și transcoders
- Attribution graphs (circuit tracing)
- Activation patching / causal tracing
- Ablation
- Activation steering
- Causal abstraction / DAS

More details [[Mechanistic Interpretability methods]]

Possible testing scenarios for Mechinistic Interpretability:
1. **Logit lens**: la ce strat apare răspunsul?
2. **Probing**: statusul fiecărui argument (crezut / necrezut) poate fi citit, și la ce strat, în funcție de adâncimea argumentului?
3. **Activation patching**: schimbi un singur atac și vezi ce componente transmit schimbarea.
4. **Sparse autoencoders (SAE) și transcoders**
5. **DAS / causal abstraction**: dovada formală că modelul urmează algoritmul.

Experiments area and rough design:
- Make the model small