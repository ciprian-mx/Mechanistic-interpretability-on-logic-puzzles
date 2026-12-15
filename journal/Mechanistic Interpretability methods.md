### 1. Metode de observare (corelație)

- **Linear probing.** Antrenezi un clasificator simplu pe activările unui strat ca să vezi dacă o informație poate fi citită de acolo. La tine: „argumentul X e crezut sau nu?” pe fiecare strat.
- **Logit lens / tuned lens.** Proiectezi starea internă a fiecărui strat direct în vocabular și vezi ce răspuns „ar da” modelul dacă s-ar opri acolo. Arată la ce strat apare răspunsul.
- **Analiza tiparelor de atenție.** Te uiți la ce tokeni se uită fiecare head. De exemplu, dacă un head merge de la un argument la atacatorul lui.
- **Direct logit attribution.** Măsori cât contribuie fiecare head sau MLP direct la logit-ul răspunsului final („yes” vs. „no”).
- **Sparse autoencoders (SAE) și transcoders.** Descompui activările în „features” interpretabile, una per concept. Sunt utile când informația e amestecată (superposition).
- **Attribution graphs (circuit tracing).** Construiesc un graf al feature-urilor care au dus la răspuns, pornind de la SAE sau transcoders. E direcția mai nouă, folosită pe modele mari.

### 2. Metode de intervenție (cauzalitate)

- **Activation patching / causal tracing.** Metoda despre care am vorbit.
- **Path patching.** Patching doar pe legătura dintre două componente, nu pe întreaga componentă. Așa găsești circuitul, nu doar locul unde e informația.
- **Ablation** (zero, mean sau resample). Elimini o componentă și vezi ce se strică. E mai simplă, dar mai grosolană decât patching-ul.
- **Attribution patching.** O aproximare a patching-ului prin gradient: e foarte rapidă, dar trebuie verificată cu patching real.
- **Căutare automată de circuite** (ACDC, edge pruning). Automatizează patching-ul pe toate conexiunile.
- **Activation steering.** Adaugi un vector în activări ca să împingi modelul spre un comportament. Dacă îl poți face să creadă un argument doar adăugând o direcție, ai dovedit că direcția aceea codifică „crezut”.
- **Causal abstraction / DAS** (distributed alignment search). Testezi formal dacă modelul implementează un algoritm dat. Aliniezi variabilele algoritmului (statusul fiecărui argument) cu subspații din model și verifici prin intervenții (interchange interventions) că se comportă la fel. E cea mai apropiată metodă de întrebarea ta „implementează modelul algoritmul?”.
### 3. Analiza ponderilor

- **Analiza directă a ponderilor.** Citești circuitul din ponderi, nu din activări. De exemplu, la grokking-ul pe adunare modulară s-au găsit frecvențele Fourier direct în matricile de embedding. Merge mai ales pe modele mici antrenate de la zero, cum ar fi partea ta cu grokking.