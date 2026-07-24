# CPU & Memory Optimization Lab

Benchmark comparant l'execution Python pure (boucles `for`) a la
vectorisation NumPy sur trois charges de travail numeriques representatives,
puis profilage avec `cProfile` pour identifier ou le temps est reellement
passe.

## Charges de travail testees

1. **Operation element par element** (`a*a + b`) sur un tableau de 500 000
   elements.
2. **Produit scalaire** de deux vecteurs de 1 000 000 elements.
3. **Multiplication matricielle** 60x60 (volontairement petite : une boucle
   triple en Python pur est en O(n^3) et devient vite trop lente).

Chaque charge est executee deux fois : une fois avec des boucles Python
classiques, une fois avec les operations vectorisees NumPy (qui s'appuient
sur des buffers memoire contigus et des routines C/BLAS compilees au lieu
d'interpreter du bytecode Python element par element).

## Resultats (exemple d'execution)

```
[Elementwise a*a+b, n=500 000]      speedup ~11x
[Dot product, n=1 000 000]          speedup ~67x  (jusqu'a 80x+ selon la machine/la taille)
[Matrix multiplication, 60x60]      speedup ~5x
```

Les gains varient selon la taille des donnees et la machine, mais le
produit scalaire et les operations element-par-element sur de grands
tableaux sont les cas ou l'ecart est le plus spectaculaire (jusqu'a 80x et
plus), ce qui illustre bien pourquoi NumPy est la base de tout calcul
numerique performant en Python (et, par extension, de la plupart des
frameworks de data science / machine learning).

## Profilage (`cProfile`)

Le script relance 200 fois la version vectorisee et affiche les 10
fonctions les plus couteuses en temps cumule, pour verifier que le temps
est bien concentre dans les appels NumPy et pas dans la boucle Python qui
les orchestre.

## Utilisation

```bash
pip install -r requirements.txt
python3 benchmark.py
```

## Stack technique

Python 3, [NumPy](https://numpy.org/), `cProfile` / `pstats` (bibliotheque
standard).
